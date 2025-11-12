from typing import Literal, Optional

import argparse
from dataclasses import dataclass
from pathlib import Path

from core.args_util import existing_file


@dataclass
class PreprocessArgs:
    input_dataset: Path
    output_dataset: Path

@dataclass(frozen=True)
class DocumentsArgs:
    input_dataset: Path

@dataclass
class Args:
    mode: Literal["preprocess", "documents"]
    preprocess_args: Optional[PreprocessArgs] = None
    documents_args: Optional[DocumentsArgs] = None

    @staticmethod
    def parse() -> "Args":
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="mode", required=True)

        # -- mode preprocess --
        preprocess_parser = subparsers.add_parser("preprocess")
        preprocess_parser.add_argument("--input", type=str, help="path to the input nfcorpus dataset")
        preprocess_parser.add_argument("--output", type=str, help="filename for the processed nfcorpus dataset")

        # -- mode documents --
        documents_parser = subparsers.add_parser("documents")
        documents_parser.add_argument("--input", type=existing_file, required=True, help="path to the input nfcorpus dataset")

        ns = parser.parse_args()
        match ns.mode:
            case "preprocess":
                input_dataset = Path(ns.input)
                if not input_dataset.exists() or (not input_dataset.is_file()):
                    raise FileNotFoundError(f"{input_dataset} does not exist or is not a file")
                output_dataset = input_dataset.parent / ns.output
                preprocess_args = PreprocessArgs(input_dataset, output_dataset)
                return Args(mode=ns.mode, preprocess_args=preprocess_args)
            case "documents":
                documents_args = DocumentsArgs(ns.input)
                return Args(mode=ns.mode, documents_args=documents_args)

        raise argparse.ArgumentTypeError(f"mode {ns.mode} is not supported")