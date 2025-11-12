import pandas as pd

def downsample_dataset(
        df: pd.DataFrame,
) -> pd.DataFrame:
    if "year" not in df.columns or "mapped_section" not in df.columns:
        raise KeyError("expected columns (year, mapped_section) for downsampling")

    sampled = (
        df.groupby(["year", "mapped_section"], group_keys=False)
          .sample(frac=0.10, random_state=42)
    )
    return sampled