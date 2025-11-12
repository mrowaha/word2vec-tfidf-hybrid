from typing import List, Dict, Hashable
from functools import partial
import ast

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import onem_news
from core.text_processing import make_nlp, preprocess_text

def extract_representative_words(df: pd.DataFrame) -> Dict[Hashable, List[str]]:
    def ensure_text_column() -> pd.Series:
        nonlocal df
        def _as_list(x):
            if isinstance(x, list):
                return x
            return ast.literal_eval(x)
        col = df["tokens_tfidf"].apply(_as_list)
        return col.apply(lambda toks: " ".join(t for t in toks if t))

    def make_vectorizer(min_df=1, max_df=0.95) -> TfidfVectorizer:
        return TfidfVectorizer(
            tokenizer=str.split,           # respect your pre-tokenized text
            token_pattern=None,            # IMPORTANT: disable regex token_pattern
            preprocessor=None,
            lowercase=False,
            min_df=min_df, max_df=max_df,
            ngram_range=(1, 1),
            dtype=np.float64,
        )

    def top_term_from_mean(X, feature_names: np.ndarray) -> str :
        row = np.asarray(X).ravel() if not hasattr(X, "A1") else X.A1
        if row.size == 0 or row.max() <= 0:
            return []
        idx = int(np.argmax(row))
        return feature_names[idx]

    _df = df.assign(text_tfidf=ensure_text_column())
    # Drop empty rows (if any)
    _df = _df[_df["text_tfidf"].str.strip().astype(bool)]

    vectorizer = make_vectorizer()
    if _df.empty:
        return {}

    X = vectorizer.fit_transform(_df["text_tfidf"].values)  # (N, V)
    feature_names = vectorizer.get_feature_names_out()

    reps: Dict[Hashable, str] = {}
    for cat, idx in _df.groupby("mapped_section").indices.items():
        rows = X[idx]               # subset rows
        if rows.shape[0] == 0:
            reps[cat] = []
            continue
        mean_vec = rows.mean(axis=0)         # 1 x V
        term = top_term_from_mean(mean_vec, feature_names)
        # Fallback if empty (e.g., pruning too aggressive)
        if not term and rows.shape[1] > 0:
            summed = rows.sum(axis=0)
            term = top_term_from_mean(summed, feature_names)
        reps[cat] = term  # top-k=1
    return reps

def main(args: onem_news.Args) -> None:
    if args.mode == "downsample":
        mode_args = args.downsample_args
        assert mode_args is not None
        df = onem_news.dataset.load_dataset(mode_args.dataset_in, add_year=True)
        if mode_args.report:
            with open(mode_args.report_out, "w") as f:
                f.write(onem_news.dataset.report_as_json(df))

        df_sampled = onem_news.downsample.downsample_dataset(df)
        df_sampled.to_csv(mode_args.downsample_out, index=False)
        print(f"Downsampled dataset saved to '{mode_args.downsample_out}', with {len(df_sampled)} records")
    elif args.mode == "preprocess":
        mode_args = args.preprocess_args
        assert mode_args is not None
        df_sampled = onem_news.dataset.load_dataset(mode_args.downsample_in)
        if mode_args.report:
            with open(mode_args.report_out, "w") as f:
                f.write(onem_news.dataset.report_as_json(df_sampled))

        if mode_args.text_clean:
            if "tokens_tfidf" in df_sampled.columns:
                df_sampled.drop("tokens_tfidf", axis="columns", inplace=True)
            if "tokens_word2vec" in df_sampled.columns:
                df_sampled.drop("tokens_word2vec", axis="columns", inplace=True)

            preprocess_text_tfidf_partial = partial(preprocess_text, nlp=make_nlp(parse_numbers="remove", custom_stop_words=["new"]))
            preprocess_text_word2vec_partial = partial(preprocess_text, nlp=make_nlp(remove_stopwords=False))
            df_sampled["tokens_tfidf"] = df_sampled["text"].apply(lambda text: preprocess_text_tfidf_partial(text=text))
            df_sampled["tokens_word2vec"] = df_sampled["text"].apply(lambda text: preprocess_text_word2vec_partial(text=text))
            df_sampled.to_csv(mode_args.downsample_in, index=False)
            print(f"Updated dataset in '{mode_args.downsample_in}' with text preprocessing applied")
    else:
        mode_args  = args.corpora_args
        assert mode_args is not None
        df_sampled = onem_news.dataset.load_dataset(mode_args.dataset_in)

        decade1_mask = (df_sampled["year"] >= 2005) & (df_sampled["year"] < 2015)
        df_decade1 = df_sampled[decade1_mask]
        df_decade2 = df_sampled[~decade1_mask]

        if mode_args.report:
            with open(mode_args.report_out_dir / f"{mode_args.dataset_out_prefix}_decade1.json", "w") as f:
                f.write(onem_news.dataset.report_as_json(df_decade1))
            with open(mode_args.report_out_dir / f"{mode_args.dataset_out_prefix}_decade2.json", "w") as f:
                f.write(onem_news.dataset.report_as_json(df_decade2))

        df_decade1.to_csv(mode_args.datasets_dir / f"{mode_args.dataset_out_prefix}_decade1.csv", index=False)
        df_decade1["tokens_word2vec"].apply(lambda toks: " ".join(ast.literal_eval(toks)).strip()) \
                                        .to_csv(mode_args.datasets_dir / f"{mode_args.corpus_out_prefix}_decade1.txt", index=False, header=False)
        decade1_corpus = extract_representative_words(df_decade1)
        df_decade1_corpus = pd.DataFrame(decade1_corpus.items(), columns=['category_name', 'representative_word'])
        df_decade1_corpus.to_csv(mode_args.datasets_dir / "words_decade1.csv", index=False)

        df_decade2.to_csv(mode_args.datasets_dir / f"{mode_args.dataset_out_prefix}_decade2.csv", index=False)
        df_decade2["tokens_word2vec"].apply(lambda toks: " ".join(ast.literal_eval(toks)).strip()) \
                                        .to_csv(mode_args.datasets_dir / f"{mode_args.corpus_out_prefix}_decade2.txt", index=False, header=False)
        decade2_corpus = extract_representative_words(df_decade2)
        df_decade2_corpus = pd.DataFrame(decade2_corpus.items(), columns=['category_name', 'representative_word'])
        df_decade2_corpus.to_csv(mode_args.datasets_dir / "words_decade2.csv", index=False)

if __name__ == '__main__':
    main(onem_news.Args.parse())