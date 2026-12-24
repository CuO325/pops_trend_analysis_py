# src/breakpoint_ols.py
import numpy as np
import pandas as pd


def fit_single_breakpoint(
    years: np.ndarray,
    values: np.ndarray,
    min_segment: int = 3,
):
    order = np.argsort(years)
    x = np.asarray(years)[order].astype(float)
    y = np.asarray(values)[order].astype(float)

    n = len(x)
    if n < min_segment * 2:
        return None

    best = None

    for breakpoint in x[min_segment:n - min_segment]:
        hinge = np.maximum(0.0, x - breakpoint)
        design = np.column_stack([
            np.ones(n),
            x,
            hinge,
        ])

        coefficients, _, _, _ = np.linalg.lstsq(
            design,
            y,
            rcond=None,
        )

        predicted = design @ coefficients
        rss = float(np.sum((y - predicted) ** 2))

        if best is None or rss < best["rss"]:
            best = {
                "bp_year": int(breakpoint),
                "rss": rss,
                "intercept": float(coefficients[0]),
                "slope_before": float(coefficients[1]),
                "slope_after": float(
                    coefficients[1] + coefficients[2]
                ),
                "x": x,
                "predicted": predicted,
            }

    return best


def run_ols_analysis(annual_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    curve_rows = []

    for site, group in annual_df.groupby("site"):
        years = group["year"].to_numpy()
        values = group["y_trans"].to_numpy()

        result = fit_single_breakpoint(years, values)
        if result is None:
            continue

        summary_rows.append({
            "site": site,
            "n_years": len(group),
            "year_min": int(years.min()),
            "year_max": int(years.max()),
            "bp_year": result["bp_year"],
            "slope_before": result["slope_before"],
            "slope_after": result["slope_after"],
            "rss": result["rss"],
        })

        for year, predicted in zip(
            result["x"],
            result["predicted"],
        ):
            curve_rows.append({
                "site": site,
                "year": int(year),
                "ols_pred": float(predicted),
                "bp_year": result["bp_year"],
            })

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(curve_rows),
    )