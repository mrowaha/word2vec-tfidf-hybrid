import argparse
from core.args_util import existing_file
from core.word2vec import build_knn_frame, plot_knn_2d

import pandas as pd

def main(args) -> None:
    df = pd.read_csv(args.words)
    knn_df = build_knn_frame(df, k=5, keyed_vectors_file=args.kv)
    knn_df[["anchor", "word"]].to_csv("test.csv", index=False)
    plot_knn_2d(knn_df)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-words", required=True, type=existing_file)
    parser.add_argument("-kv", type=existing_file)

    args = parser.parse_args()
    main(args)