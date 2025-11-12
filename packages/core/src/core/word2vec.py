from typing import Optional

import os
from pathlib import Path
import time

import pandas as pd
from gensim.models import Word2Vec
from gensim.models.word2vec import LineSentence, KeyedVectors
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

def load_keyed_vectors(path: Path) -> KeyedVectors:
    """
    Loads a Gensim KeyedVectors file depending on its extension.
    Supports:
      - .kv  → Gensim native format
      - .bin → binary word2vec format
    """
    suffix = path.suffix.lower()
    if suffix in {".kv"}:
        return KeyedVectors.load(str(path), mmap="r")
    elif suffix == ".bin":
        return KeyedVectors.load_word2vec_format(str(path), binary=True)

def train_word2vec_model(model_name: str, corpus_file: Path, out_dir: Path,  *, dimensionality: int, window: int, skip_gram: int, min_count: int, epochs: int):
    print(f"Training word2vec model for {corpus_file.name}...")
    sentences = LineSentence(str(corpus_file))
    model = Word2Vec(
        vector_size=dimensionality,
        window=window,
        sg=skip_gram,
        min_count=min_count,
        negative=5,
        seed=42,
        workers=max(os.cpu_count() - 1, 1)
    )
    print(f"building vocabulary...")
    model.build_vocab(sentences)
    print(f"vocab size: {len(model.wv)}")

    sentences = LineSentence(str(corpus_file))
    print("training...")
    start = time.perf_counter()
    model.train(
        corpus_iterable=sentences,
        epochs=epochs,
        total_examples=model.corpus_count, # is now accessible after build vocab
    )
    train_seconds = time.perf_counter() - start

    model.save(str(out_dir / f"{model_name}_params.model"))
    model.wv.save(str(out_dir / f"{model_name}_embeddings.kv"))
    with open(out_dir / f"{model_name}_vocab.txt", "w", encoding="utf-8") as f:
        for w in model.wv.key_to_index.keys():
            f.write(w + "\n")

    return {
        'model': model_name,
        'train_seconds': train_seconds,
        'dimensionality': dimensionality,
        'window': window,
        'algorithm': 'skip-gram',
        'min_count': min_count,
        'epochs': epochs,
        'seed': 42,
        'vocab_size': len(model.wv)
    }

def fine_tune_word2vec_model(
    model_name: str,
    corpus_file: Path,
    out_dir: Path,
    base_model_path: Path,
    *,
    epochs: int = 5,
    min_count: int = 5
):
    sentences = LineSentence(str(corpus_file))

    model = Word2Vec.load(str(base_model_path))
    print(f"loaded base model with vocab size: {len(model.wv)}")
    print("updating vocabulary with new corpus...")
    model.build_vocab(sentences, update=True, min_count=min_count)
    print(f"updated vocab size: {len(model.wv)}")

    sentences = LineSentence(str(corpus_file))
    print("fine-tuning on new corpus...")
    start = time.perf_counter()
    model.train(
        corpus_iterable=sentences,
        total_examples=model.corpus_count,
        epochs=epochs
    )
    train_seconds = time.perf_counter() - start

    # 5️⃣ Save fine-tuned model and artifacts
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir / f"{model_name}_params.model"))
    model.wv.save(str(out_dir / f"{model_name}_embeddings.kv"))

    vocab_path = out_dir / f"{model_name}_vocab.txt"
    with open(vocab_path, "w", encoding="utf-8") as f:
        for w in model.wv.key_to_index.keys():
            f.write(w + "\n")

    return {
        "base_model_path": base_model_path.name,
        "fine_tuned_model": model_name,
        "train_seconds": train_seconds,
        "epochs": epochs,
        "vocab_size": len(model.wv),
        "min_count": min_count,
    }

def build_knn_frame(
    words_df: pd.DataFrame,
    *,
    k :int,
    keyed_vectors_file: Path,
) -> pd.DataFrame:
    kv = load_keyed_vectors(keyed_vectors_file)
    word_col: str = "representative_word"
    anchors = words_df[word_col].dropna().astype(str).tolist()
    rows = []
    for a in anchors:
        a_key = None
        if a.strip() in kv.key_to_index:
            a_key = a
        if not a_key:
            # skip OOV anchors
            continue

        # anchor self
        rows.append({
            "anchor": a,
            "word": a,
            "cosine_sim": 1.0,
            "embedding": kv.get_vector(a_key),
        })

        # k neighbors
        for w, sim in kv.most_similar(a_key, topn=k):
            rows.append({
                "anchor": a,
                "word": w,
                "cosine_sim": float(sim),
                "embedding": kv.get_vector(w),
            })

    return pd.DataFrame(rows)

def tsne_project(
    X: np.ndarray, random_state: int = 42
) -> np.ndarray:
    n = X.shape[0]
    perplexity = min(30, max(2, n // 3)) if n >= 30 else max(2, n // 3 or 2)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=random_state,
        max_iter=1500,
    )
    return tsne.fit_transform(X)

def plot_knn_2d(
    knn_df: pd.DataFrame
):
    dfv = knn_df[knn_df["embedding"].apply(lambda v: isinstance(v, np.ndarray))]
    X = np.stack(dfv["embedding"].to_numpy())
    pts_2d = tsne_project(X)

    # color by anchor (categorical)
    anchors_cat = dfv["anchor"].astype("category")
    colors = anchors_cat.cat.codes.to_numpy()
    labels = list(anchors_cat.cat.categories)

    plt.figure(figsize=(10, 8))
    sc = plt.scatter(pts_2d[:, 0], pts_2d[:, 1], c=colors, s=60, alpha=0.85, edgecolors="k")

    for (x, y), txt in zip(pts_2d, dfv["word"].tolist()):
        plt.text(x + 0.3, y, txt, fontsize=8)

    # legend by anchor
    handles, _ = sc.legend_elements()
    plt.legend(handles, labels, title="Representative Words", loc="upper left")
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.tight_layout()
    plt.show()