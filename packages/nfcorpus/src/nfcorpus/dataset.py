import math
import ast
from collections import Counter
from functools import partial
from typing import Literal
from pathlib import Path

from cachetools import LRUCache

import pandas as pd
from pandas.api.types import is_integer_dtype

from core.text_processing import make_nlp, preprocess_text

def load_dataset(path: Path, *, relevance_column: str = "relevance", relevance_binary_column: str = "relevance_binary") -> pd.DataFrame:
    """
    :param path: path to the input csv for nfcorpus
    :return: returns a nfcorpus dataframe and adds relevance_binary column if it does not exist already
    """
    df = pd.read_csv(path)
    if relevance_column not in df.columns:
        raise KeyError(f"{relevance_column} is not a valid relevance column name")
    if not is_integer_dtype(df[relevance_column]):
        raise TypeError(f"{relevance_column} is not an integer")

    if relevance_binary_column not in df.columns:
        df[relevance_binary_column] = df[relevance_column].between(1, 3)
    return df

def extract_documents(df: pd.DataFrame, *, document_id_column: str = "doc_id", document_column: str = "doc", document_tokens_column: str = "doc_tfidf_tokens") -> pd.DataFrame:
    df = df.drop_duplicates(subset=document_id_column, keep="first").copy()

    # ensure the tokens column is a real list (if it’s a stringified list)
    if not isinstance(df[document_tokens_column].iloc[0], list):
        df[document_tokens_column] = df[document_tokens_column].apply(ast.literal_eval)

    return df[[document_id_column, document_column, document_tokens_column]]

def extract_queries(df: pd.DataFrame, *, query_id_column: str = "query_id", query_column: str = "query", query_tokens_column: str = "query_tfidf_tokens") -> pd.DataFrame:
    df = df.drop_duplicates(subset=query_id_column, keep="first").copy()

    # ensure the tokens column is a real list (if it’s a stringified list)
    if not isinstance(df[query_tokens_column].iloc[0], list):
        df[query_tokens_column] = df[query_tokens_column].apply(ast.literal_eval)

    return df[[query_id_column, query_column, query_tokens_column]]

def generate_idfs(df: pd.DataFrame) -> pd.DataFrame:
    term_counts = Counter()
    for tokens in df["doc_tfidf_tokens"]:
        unique_tokens = set(tokens)  # only count once per doc
        term_counts.update(unique_tokens)

    N = len(df) # number of documents
    idf_scores = {t: math.log((N + 1) / (term_counts[t] + 1)) + 1 for t in term_counts}
    idf_df = pd.DataFrame(
        [(t, term_counts[t], idf_scores[t]) for t in term_counts],
        columns=["token", "doc_freq", "idf"]
    ).sort_values("idf", ascending=False)
    return idf_df

def preprocess_query_and_document(df: pd.DataFrame, type: Literal["tf-idf", "word2vec"], *, query_column: str = "query", document_column: str = "doc") -> None:
    """
    :param df: nfcorpus dataframe to be preprocessed
    :param query_column:
    :param document_column:
    :return: nfcorpus dataframe with preprocessed query and document columns
    """
    cache = LRUCache(maxsize=2000)
    def with_memoization(*, type, cb, text):
        nonlocal cache
        if text in cache:
            return cache[text]
        cache[text] = cb(text=text)
        return cache[text]

    match type:
        case "tf-idf":
            tf_idf_partial = partial(preprocess_text, nlp=make_nlp(parse_numbers="remove", custom_stop_words=["new"]))
            tf_idf_partial_with_memo = partial(with_memoization, cb=tf_idf_partial, type="query")
            print("tf-idf preprocessing query records")
            df[f"{query_column}_tfidf_tokens"] = df[query_column].apply(lambda text: tf_idf_partial_with_memo(text=text))
            print("tf-idf preprocessing document records")
            cache.clear()
            tf_idf_partial_with_memo = partial(with_memoization, cb=tf_idf_partial, type="doc")
            df[f"{document_column}_tfidf_tokens"] = df[document_column].apply(lambda text: tf_idf_partial_with_memo(text=text))
        case "word2vec":
            word2vec_partial = partial(preprocess_text, nlp=make_nlp(remove_stopwords=False))
            df[f"{query_column}_word2vec_tokens"] = df[query_column].apply(lambda text: word2vec_partial(text=text))
            df[f"{document_column}_word2vec_tokens"] = df[document_column].apply(lambda text: word2vec_partial(text=text))