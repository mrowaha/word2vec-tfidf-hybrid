from typing import Literal, Optional
from pathlib import Path
import pandas as pd


def load_dataset(path: Path, *, add_year: bool = False, index_col: Optional[str] = None) -> pd.DataFrame:
    def add_year_column(df: pd.DataFrame) -> pd.DataFrame:
        if "pub_date" not in df.columns:
            raise KeyError("Expected 'pub_date' column in DataFrame.")
        df = df.copy()
        df["year"] = df["pub_date"].dt.year
        return df

    if not path.exists():
        raise FileNotFoundError(f"Path {path} does not exist.")

    df = None
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix == ".h5":
        df = pd.read_hdf(path)
    else:
        raise TypeError(f"Unsupported file type: {path.suffix}")

    if index_col is not None:
        df.set_index(index_col, inplace=True)

    if add_year:
        return add_year_column(df)
    else:
        return df

def get_total_records(df: pd.DataFrame) -> int:
    return len(df)


def get_category_counts(df: pd.DataFrame) -> pd.Series:
    if "mapped_section" not in df.columns:
        raise KeyError("Expected 'mapped_section' column in DataFrame.")
    return df["mapped_section"].value_counts().sort_index()


def get_yearly_counts(df: pd.DataFrame) -> pd.Series:
    if "year" not in df.columns:
        raise KeyError("Run add_year_column(df) before calling this.")
    return df["year"].value_counts().sort_index()

import json
import pandas as pd
from typing import Any, Dict

def report_as_json(df: pd.DataFrame) -> str:
    total = get_total_records(df)
    cats = get_category_counts(df)
    yrs = get_yearly_counts(df)

    report: Dict[str, Any] = {
        "summary": {
            "total_documents": int(total),
            "num_categories": int(len(cats)),
            "year_range": [int(yrs.index.min()), int(yrs.index.max())],
        },
        "category_counts": cats.to_dict(),
        "yearly_counts": yrs.to_dict(),
    }

    return json.dumps(report, indent=4)
