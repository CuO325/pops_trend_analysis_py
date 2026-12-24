import numpy as np
import pandas as pd


def apply_transform(series: pd.Series, method: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")

    if method == "log10":
        return np.log10(values.where(values > 0, np.nan))

    if method == "sqrt":
        return np.sqrt(values.where(values >= 0, np.nan))

    if method == "none":
        return values

    raise ValueError(f"未対応の変換方法です: {method}")


def create_annual_data(
    df: pd.DataFrame,
    substance: str,
    transform: str,
    agg_method: str,
) -> pd.DataFrame:
    work = df[df["substance"] == substance].copy()

    if agg_method == "geomean":
        work = work[work["concentration_sub"] > 0].copy()
        work["log_value"] = np.log(work["concentration_sub"])

        annual = (
            work.groupby(["site", "year"], as_index=False)["log_value"]
            .mean()
            .assign(
                conc_annual=lambda frame: np.exp(frame["log_value"])
            )
            .drop(columns=["log_value"])
        )
    else:
        annual = (
            work.groupby(["site", "year"], as_index=False)
            ["concentration_sub"]
            .agg(agg_method)
            .rename(columns={"concentration_sub": "conc_annual"})
        )

    annual["y_trans"] = apply_transform(
        annual["conc_annual"],
        transform,
    )

    return annual.dropna(subset=["y_trans"])
