from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self, Optional, Dict, List, Callable, TypedDict, Tuple
from functools import partial, lru_cache

import pandas as pd
import numpy as np
from gensim.models import KeyedVectors
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi

from core.text_processing import make_nlp, preprocess_text
from core.logger import Logger, PrefixedFormatter
from core.math import normalize_rows, normalize_vec, z_normalize

hybrid_retriever_logger = Logger("fl.Run").configure(
    logging_formatter=PrefixedFormatter("[hybrid-retriever]")
).get_logger()

class Similarity(TypedDict):
    doc_id: str
    s_emb: float
    s_tfidf: float
    s_bm25: float

@dataclass(frozen=True)
class RetrieveResult:
    similarities: pd.DataFrame

class RetrievalContext:
    def __init__(self, query_id: str, query_txt: str):
        self.query_id = query_id
        self.query_text = query_txt
        self.result : Optional[RetrieveResult] = None

    def set_result(self: Self, result: RetrieveResult):
        self.result = result


class HybridRetriever:
    def __init__(self: Self, kv: KeyedVectors, docs_df: pd.DataFrame, *, use_precomputed_doc_embed: bool = False, precomputed_doc_path: Optional[Path] = None) -> None:
        self.kv = kv
        self.vocab = kv.index_to_key
        self.doc_df = docs_df.copy()

        self.word2vec_tokenizer: Callable[[str], list[str]] = partial(preprocess_text, nlp=make_nlp(remove_stopwords=False))
        self.tfidf_tokenizer: Callable[[str], list[str]] = partial(preprocess_text, nlp=make_nlp(parse_numbers="remove", custom_stop_words=["new"]))

        self.doc_ids : List[str] = self.doc_df["doc_id"].tolist()

        doc_tokens: List[List[str]] = self.doc_df["doc_tfidf_tokens"].tolist()
        self._tfidf_vec = TfidfVectorizer(
            tokenizer=lambda x: x,  # identity: input already tokenized
            token_pattern=None,
            lowercase=False,
            min_df=int(1),
            max_df=1.0,
            dtype=np.float32,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False
        )
        self._tfidf_matrix = self._tfidf_vec.fit_transform(doc_tokens)  # (N_docs, |V|)
        self._bm25 = BM25Okapi(doc_tokens, k1=1.5, b=0.75)
        idf_values = self._tfidf_vec.idf_
        vocab = self._tfidf_vec.get_feature_names_out()
        self.__idf : dict[str, float] = dict(zip(vocab, idf_values))

        self.doc_embs : Optional[np.ndarray] = None
        if use_precomputed_doc_embed:
            if precomputed_doc_path is None:
                raise ValueError("Must provide precomputed_doc_path if using precomputed_doc_embed")
            hybrid_retriever_logger.info(f"using precomputed doc embeddings @{precomputed_doc_path.name}")
            self.doc_embs = np.load(precomputed_doc_path, allow_pickle=True)

        self.retrieve_context : Optional[RetrievalContext] = None

    @contextmanager
    def similarity(self: Self, query_id: str, query_txt: str) :
        if self.retrieve_context is not None:
            raise SystemError("cannot retrieve docs twice")

        if self.doc_embs is None:
            raise SystemError("precompute doc embeddings")

        doc_ids = self.doc_ids
        doc_ids_arr = self.doc_embs["doc_ids"]
        doc_embs_arr = self.doc_embs["embeddings"]  # (N, d)

        # Map doc_id -> row
        row_of = {doc_id: i for i, doc_id in enumerate(doc_ids_arr)}
        self.retrieve_context = RetrievalContext(
            query_id, query_txt
        )

        q_emb = self.compute_averaged_embeddings(query_txt)
        q_tokens = self.tfidf_tokenizer(text=query_txt)
        q_vec = self._tfidf_vec.transform([q_tokens])  # (1, V)

        # s_bm25: one call for all docs
        bm25_scores = self._bm25.get_scores(q_tokens).astype(np.float32)  # (N,)

        # s_tfidf: cosine(q, D) across all rows in one call
        tfidf_scores = (q_vec @ self._tfidf_matrix.T).toarray().ravel().astype(np.float32) # norm "l2" is already enabled

        # s_emb: cosine(q_emb, doc_embs) via matrix mult
        if q_emb is None:
            emb_scores = np.zeros(len(doc_ids), dtype=np.float32)
        else:
            # Align emb array order with self.doc_ids
            rows = np.fromiter((row_of[d] for d in doc_ids), dtype=int, count=len(doc_ids))
            E = doc_embs_arr[rows]  # (N, d)
            E = normalize_rows(E)
            qn = normalize_vec(q_emb.astype(np.float32))  # (d,)
            emb_scores = (E @ qn).astype(np.float32)  # (N,)

        results_df = pd.DataFrame(
            {
                "s_emb": emb_scores,
                "s_tfidf": tfidf_scores,
                "s_bm25": bm25_scores,
            },
            index=pd.Index(doc_ids, name="doc_id"),
        )

        # z-score + sigmoid normalization
        for col in ("s_emb", "s_tfidf", "s_bm25"):
            arr = results_df[col].to_numpy(np.float32)
            results_df[f"{col}_norm"] = z_normalize(arr)

        self.retrieve_context.set_result(RetrieveResult(similarities=results_df))
        try:
            yield self.retrieve_context
        finally:
            self.retrieve_context = None

    @contextmanager
    def retrieve(self: Self, query_sim_df: pd.DataFrame, *, candidate_counts: int = 100, weights: Tuple[float, float, float], methods: Tuple[bool, bool, bool]):
        candidate_documents = query_sim_df.nlargest(candidate_counts, "s_bm25")
        enabled_s_tfidf, enabled_s_bm25, enabled_s_emb = methods
        weight_s_tfidf, weight_s_bm25, weight_s_emb = weights
        candidate_documents["aggregated_score"] = (
                (candidate_documents["s_tfidf_norm"] * weight_s_tfidf * enabled_s_tfidf) +
                (candidate_documents["s_bm25_norm"] * weight_s_bm25 * enabled_s_bm25) +
                (candidate_documents["s_emb_norm"] * weight_s_emb * enabled_s_emb)
        )
        top_k = candidate_documents.nlargest(10, "aggregated_score")
        yield top_k

    def get_doc(self: Self, doc_id: str) -> str:
        return str(self.doc_df.loc[self.doc_df['doc_id'] == doc_id, 'doc'].iloc[0])

    def precompute_doc_embeddings(self: Self, out: Path) -> None:
        np.savez(out,
                 doc_ids=self.doc_df["doc_id"].to_numpy(),
                 embeddings=np.stack(self.doc_df["doc"].apply(self.compute_averaged_embeddings)))

    def compute_averaged_embeddings(self: Self, query_or_document: str) -> Optional[np.ndarray]:
        tokenized = self.word2vec_tokenizer(text=query_or_document)
        tokenized_filter = list(filter(lambda word: word in self.vocab, tokenized))
        if len(tokenized_filter) == 0:
            return None

        vecs, weights = [], []
        for t in tokenized_filter:
            v = self.kv[t]  # numpy array (vector_size,)
            w = float(self.__idf.get(t, 1.0))
            vecs.append(v)
            weights.append(w)

        if not vecs:
            return None

        V = np.vstack(vecs).astype(np.float32)  # shape: (n, d)
        W = np.asarray(weights, dtype=np.float32)  # shape: (n,)

        denom = float(W.sum())
        if denom == 0.0:
            return None
        emb = (V * W[:, None]).sum(axis=0) / denom  # shape: (d,)
        return emb
