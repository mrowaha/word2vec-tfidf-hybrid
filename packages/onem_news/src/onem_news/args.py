from dataclasses import dataclass
from pathlib import Path
import argparse
import sys
from typing import Optional, Literal

@dataclass
class DownsampleArgs:
    dataset_in: Path
    report: bool
    downsample_out: Path
    report_out: Optional[Path] = None

@dataclass
class PreprocessArgs:
    downsample_in: Path
    text_clean: bool
    report: bool
    report_out: Optional[Path] = None

@dataclass
class CorporaArgs:
    datasets_dir: Path
    dataset_in: Path
    dataset_out_prefix: str
    corpus_out_prefix: str
    report: bool
    report_out_dir: Optional[Path] = None

@dataclass
class Args:
    mode: Literal["downsample", "preprocess", "corpus"]
    downsample_args: Optional[DownsampleArgs] = None
    preprocess_args: Optional[PreprocessArgs] = None
    corpora_args: Optional[CorporaArgs] = None

    @staticmethod
    def parse() -> "Args":
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="mode", required=True)

        # -- mode downsample --
        downsample_parser = subparsers.add_parser("downsample", help="Downsample dataset")
        downsample_parser.add_argument("--dataset-in", type=str, required=True)
        downsample_parser.add_argument("--report", action="store_true")
        downsample_parser.add_argument("--report-out", type=str, required="--report" in sys.argv)
        downsample_parser.add_argument("--downsample-out", type=str, required=True)

        # -- mode preprocess --
        preprocess_parser = subparsers.add_parser("preprocess", help="Preprocess dataset")
        preprocess_parser.add_argument("--downsample-in", type=str, required=True)
        preprocess_parser.add_argument("--text-clean", action="store_true")
        preprocess_parser.add_argument("--report", action="store_true")
        preprocess_parser.add_argument("--report-out", type=str, required="--report" in sys.argv)

        corpora_parser = subparsers.add_parser("corpus", help="Corpus dataset")
        corpora_parser.add_argument("--datasets-dir", type=str, required=True)
        corpora_parser.add_argument("--dataset-in", type=str, required=True)
        corpora_parser.add_argument("--dataset-out-prefix", type=str, required=True)
        corpora_parser.add_argument("--corpus-out-prefix", type=str, required=True)
        corpora_parser.add_argument("--report", action="store_true")
        corpora_parser.add_argument("--report-out-dir", type=str, required="--report" in sys.argv)

        ns = parser.parse_args()
        if ns.mode == "downsample":
            dataset_in_path = Path(ns.dataset_in)
            if not dataset_in_path.exists():
                raise FileNotFoundError(f"{dataset_in_path} does not exist")

            downsample_args = DownsampleArgs(dataset_in=dataset_in_path, report=ns.report, downsample_out=ns.downsample_out, report_out=ns.report_out if ns.report else None)
            return Args(mode=ns.mode, downsample_args=downsample_args)
        elif ns.mode == "preprocess":
            downsample_in_path = Path(ns.downsample_in)
            if not downsample_in_path.exists():
                raise FileNotFoundError(f"{downsample_in_path} does not exist")
            preprocess_args = PreprocessArgs(downsample_in=downsample_in_path, text_clean=ns.text_clean, report=ns.report, report_out=ns.report_out if ns.report else None)
            return Args(mode=ns.mode, preprocess_args=preprocess_args)
        elif ns.mode == "corpus":
            datasets_dir = Path(ns.datasets_dir)
            if not datasets_dir.is_dir():
                raise NotADirectoryError(f"{datasets_dir} does not exist or is not a directory")

            dataset_in = Path(datasets_dir) / ns.dataset_in
            if not dataset_in.exists():
                raise FileNotFoundError(f"{dataset_in} does not exist")

            report_out_dir = None
            if ns.report:
                report_out_dir = Path(ns.report_out_dir)
                if not report_out_dir.is_dir():
                    raise NotADirectoryError(f"{report_out_dir} does not exist or is not a directory")

            corpora_args = CorporaArgs(
                datasets_dir=datasets_dir,
                dataset_in=dataset_in,
                dataset_out_prefix=ns.dataset_out_prefix,
                corpus_out_prefix=ns.corpus_out_prefix,
                report=ns.report,
                report_out_dir=report_out_dir,
            )
            return Args(mode=ns.mode, corpora_args=corpora_args)

        raise argparse.ArgumentTypeError(f"Unknown mode '{ns.mode}'")