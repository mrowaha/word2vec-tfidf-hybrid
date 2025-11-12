import argparse
from itertools import product
from pathlib import Path
from typing import Optional, Tuple, List

from hybrid_retriever import HybridRetriever, hybrid_retriever_logger

import numpy as np
import pandas as pd

from nfcorpus.dataset import extract_documents, load_dataset as load_nfcorpus_dataset
from core.args_util import existing_file, create_dir_if_not_existing, existing_dir
from core.word2vec import load_keyed_vectors

def _ap_at_k(top_k_docs: pd.DataFrame, relevant_docs: pd.DataFrame) -> float:
    hits = 0
    precisions = []
    relevant_docs_ids = relevant_docs['doc_id'].tolist()
    for i, doc_id in enumerate(top_k_docs.index, start=1):
        if doc_id in relevant_docs_ids:
            hits += 1
            precisions.append(hits / i)
    return float(np.mean(precisions)) if precisions else 0.0

def _recall_at_k(top_k_docs: pd.DataFrame, relevant_docs: pd.DataFrame,) -> float:
    """Recall@k: hits / total relevant."""
    if relevant_docs.empty:
        return 0.0
    relevant_docs_ids = relevant_docs['doc_id'].tolist()
    hits = sum(1 for doc_id in top_k_docs.index if doc_id in relevant_docs_ids)
    return hits / len(relevant_docs)

def _benchmark_for_method(
        nfcorpus_df: pd.DataFrame,
        queries_df: pd.DataFrame,
        sim_by_queries_df: pd.DataFrame,
        hybrid_retriever: HybridRetriever,
        weights: np.ndarray,
        method: Tuple[bool, bool, bool]
) -> list:
    results = []
    print(f"benchmarking with mode {method}...")
    for curr_weights in weights:
        print("▮", end="", flush=True)
        _curr_weights: Tuple[float, float, float] = tuple(curr_weights)
        no_of_queries_with_no_relevant = 0
        ap10_vals: List[float] = []
        recall10_vals: List[float] = []
        for i, query_id in enumerate(queries_df['query_id']):
            sim_df = sim_by_queries_df.loc[query_id]
            query = nfcorpus_df.loc[nfcorpus_df['query_id'] == query_id]
            relevant_docs_mask = query['relevance_binary'] == True
            relevant_docs = query[relevant_docs_mask]
            with hybrid_retriever.retrieve(sim_df, weights=_curr_weights, methods=method) as top_k_docs:
                ap_at_10 = _ap_at_k(top_k_docs, relevant_docs)
                recall_at_10 = _recall_at_k(top_k_docs, relevant_docs)
                if recall_at_10 == 0.0:
                    no_of_queries_with_no_relevant += 1

                ap10_vals.append(ap_at_10)
                recall10_vals.append(recall_at_10)

        map10 = float(np.mean(ap10_vals))
        r10 = float(np.mean(recall10_vals))
        pct_no_relevance = 100.0 * no_of_queries_with_no_relevant / len(queries_df)
        results.append({
            "alpha": _curr_weights[0], "beta": _curr_weights[1], "gamma": _curr_weights[2],
            "tfidf_enabled": method[0], "bm25_enabled": method[1], "word2vec_enabled": method[2],
            "MAP@10": map10,
            "Recall@10": r10,
            "%NoRel@10": pct_no_relevance,
            "Q": len(queries_df),
            "NoRel@10_Count": no_of_queries_with_no_relevant,
        })

    print()
    return results

def benchmark(
        nfcorpus_df: pd.DataFrame,
        queries_df: pd.DataFrame,
        sim_by_queries_df: pd.DataFrame,
        hybrid_retriever: HybridRetriever,
        *,
        cache_dir: Path,
        file_stem: str
) -> pd.DataFrame:
    alphas = np.arange(0.2, 0.6, 0.1)
    beta = np.arange(0.2, 0.6, 0.1)
    gamma = np.arange(0.2, 0.6, 0.1)
    A, B, G = np.meshgrid(alphas, beta, gamma, indexing='ij')
    # order of the triplet is [alpha, beta, gamma]
    weights = np.stack([A.ravel(), B.ravel(), G.ravel()], axis=-1)
    # order of the methods is [word2vec, tfidf, bm25]
    results_all_enabled = _benchmark_for_method(nfcorpus_df, queries_df, sim_by_queries_df, hybrid_retriever, weights, (True, True, True))
    results_all_enabled_df = pd.DataFrame(results_all_enabled).sort_values(
        by=["MAP@10", "Recall@10"], ascending=[False, False]
    ).reset_index(drop=True)
    results_all_enabled_df.to_csv(cache_dir / f"results_all_enabled_{file_stem}.csv")

    only_two_enabled_methods : List[Tuple[bool, bool, bool]] = [
        (True, True, False),
        (True, False, True),
        (False, True, True),
    ]
    results_two_enabled = []
    for method in only_two_enabled_methods:
        results_intermediate = _benchmark_for_method(nfcorpus_df, queries_df, sim_by_queries_df, hybrid_retriever, weights, method)
        results_two_enabled = results_two_enabled + results_intermediate

    results_two_enabled_df = pd.DataFrame(results_two_enabled).sort_values(
        by=["MAP@10", "Recall@10"], ascending=[False, False]
    ).reset_index(drop=True)
    results_two_enabled_df.to_csv(cache_dir / f"results_two_enabled_{file_stem}.csv")

    only_one_enabled_method = [
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ]
    results_one_enabled = []
    for method in only_one_enabled_method:
        results_intermediate = _benchmark_for_method(nfcorpus_df, queries_df, sim_by_queries_df, hybrid_retriever, np.array([[1.0, 1.0, 1.0]]), method)
        results_one_enabled = results_one_enabled + results_intermediate

    results_one_enabled_df = pd.DataFrame(results_one_enabled).sort_values(
        by=["MAP@10", "Recall@10"], ascending=[False, False]
    ).reset_index(drop=True)
    results_one_enabled_df.to_csv(cache_dir / f"results_one_enabled_{file_stem}.csv")


def get_doc_emb_cache_path(cache_dir: Path, kv_path: Path) -> Path:
    return cache_dir / f"doc_emb_{kv_path.stem}.npz"

def get_sim_cache_path(cache_dir: Path, kv_path: Path) -> Path:
    return cache_dir / f"sim_{kv_path.stem}.parquet"

def get_benchmark_cache_path(cache_dir: Path, kv_path: Path) -> Path:
    return cache_dir / f"benchmark_{kv_path.stem}.csv"

def main(args) -> None:
    docs_df = extract_documents(pd.read_csv(args.docs))
    kv = load_keyed_vectors(args.kv)

    match args.mode:
        case "precompute":
            hybrid_retriever = HybridRetriever(
                kv,
                docs_df
            )
            print("--- running in precompute mode ---")
            print("precomputing doc embeddings...")
            hybrid_retriever.precompute_doc_embeddings(get_doc_emb_cache_path(args.cache, args.kv))
        case "retrieve":
            queries_df = pd.read_csv(args.queries)

            hybrid_retriever_logger.info("running in retrieve mode")
            sim_cache_path = get_sim_cache_path(args.cache, args.kv)
            doc_cache_path = get_doc_emb_cache_path(args.cache, args.kv)

            sims_by_query_df: Optional[pd.DataFrame] = None
            if not sim_cache_path.exists():
                hybrid_retriever_logger.warn("no cached similarities found")
                use_precomputed_doc_embed = doc_cache_path.exists()
                hybrid_retriever = HybridRetriever(
                    kv,
                    docs_df,
                    use_precomputed_doc_embed=use_precomputed_doc_embed,
                    precomputed_doc_path=doc_cache_path if use_precomputed_doc_embed is True else None,
                )
                hybrid_retriever_logger.info(f"evaluating {len(queries_df)} queries against {len(hybrid_retriever.doc_embs["doc_ids"])} docs")
                all_similarities = []
                i, queries_count = 0, len(queries_df)
                for query_id, query_text in zip(queries_df['query_id'], queries_df['query']):
                    i+=1
                    print(f"query ({i}/{queries_count})")
                    with hybrid_retriever.similarity(query_id, query_text) as context:
                        assert context.result is not None
                        all_similarities.append(context.result.similarities)

                sims_by_query_df = pd.concat(all_similarities, keys=queries_df['query_id'], names=["query_id", "doc_id"])
                sims_by_query_df.to_parquet(sim_cache_path, compression="snappy")
                hybrid_retriever_logger.info(f"cached similarities per query @{sim_cache_path.name}")

            if sims_by_query_df is None:
                if not sim_cache_path.exists():
                    raise FileNotFoundError(sim_cache_path)
                hybrid_retriever_logger.info("loading cached similarities")
                sims_by_query_df = pd.read_parquet(sim_cache_path)
            nfcorpus_df = load_nfcorpus_dataset(args.nf)
            # save memory and only keep required columns
            nfcorpus_df = nfcorpus_df[['query_id', 'doc_id', 'relevance_binary']]
            benchmark(nfcorpus_df, queries_df, sims_by_query_df, HybridRetriever(kv, docs_df), cache_dir=args.cache, file_stem=args.kv.stem)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-docs", type=existing_file, required=True)
    parser.add_argument("-kv", type=existing_file, required=True)

    subparsers = parser.add_subparsers(dest="mode", required=True)

    precompute_parser = subparsers.add_parser("precompute")
    precompute_parser.add_argument("-cache", type=create_dir_if_not_existing)

    retrieve_parser = subparsers.add_parser("retrieve")
    retrieve_parser.add_argument("-queries", type=existing_file, required=True)
    retrieve_parser.add_argument("-cache", type=existing_dir)
    retrieve_parser.add_argument("-nf", type=existing_file)
    main(parser.parse_args())