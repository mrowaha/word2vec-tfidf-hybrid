import argparse
import tomllib
import json
from pathlib import Path

from core.args_util import existing_file, create_dir_if_not_existing
from core.word2vec import train_word2vec_model, fine_tune_word2vec_model

def load_model_configs(path: Path):
    with open(path, "rb") as f:
        config = tomllib.load(f)
    expected_keys = {"dimensionality", "window", "skip_gram", "min_count", "epochs"}

    missing = expected_keys - config.keys()
    if missing:
        raise ValueError(f"Missing required keys in config: {', '.join(missing)}")
    return config

def main(args) -> None:
    match args.type:
        case "train":
            config = load_model_configs(args.config)
            result = train_word2vec_model(
                f"{args.type}_{args.config.stem}",
                args.corpus,
                args.out,
                **config
            )
            with open(args.report / f"{args.type}_{args.config.stem}_report.json", "w") as f:
                json.dump(result, f, indent=2)
        case "tune":
            config = load_model_configs(args.config)
            result = fine_tune_word2vec_model(
                f"{args.type}_{args.config.stem}",
                args.corpus,
                args.out,
                args.base,
                epochs=config["epochs"],
                min_count=config["min_count"]
            )
            with open(args.report / f"{args.type}_{args.config.stem}_report.json", "w") as f:
                json.dump(result, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="type", required=True, help="type of model to train")

    # -- simple type --
    train_parser = subparsers.add_parser("train", help="train simple model")
    train_parser.add_argument("--config", required=True, type=existing_file, help="path to config file in toml")
    train_parser.add_argument("--corpus", type=existing_file, required=True, help="path to corpus file")
    train_parser.add_argument("--out", type=create_dir_if_not_existing, required=True, help="path to output models")
    train_parser.add_argument("--report", type=create_dir_if_not_existing, required=True, help="path to report dir")

    # -- tuned type --
    tune_parser = subparsers.add_parser("tune", help="tune model")
    tune_parser.add_argument("--base", required=True, type=existing_file, help="path to base model")
    tune_parser.add_argument("--config", required=True, type=existing_file, help="path to config file in toml")
    tune_parser.add_argument("--corpus", type=existing_file, required=True, help="path to corpus file")
    tune_parser.add_argument("--out", type=create_dir_if_not_existing, required=True, help="path to output models")
    tune_parser.add_argument("--report", type=create_dir_if_not_existing, required=True, help="path to report dir")

    args = parser.parse_args()
    main(args)
