import numpy as np
import pandas as pd
import jax.numpy as jnp


def build_panel(annual_df: pd.DataFrame) -> dict:
    df = annual_df.dropna(
        subset=["site", "year", "y_trans"]
    ).copy()

    df["site"] = df["site"].astype(str)
    df["year"] = df["year"].astype(int)

    sites = sorted(df["site"].unique())
    site_to_index = {site: i for i, site in enumerate(sites)}

    year_min = int(df["year"].min())
    year_max = int(df["year"].max())

    site_idx = df["site"].map(site_to_index).to_numpy(
        dtype=np.int32
    )
    x = (df["year"] - year_min).to_numpy(
        dtype=np.float32
    )
    y = df["y_trans"].to_numpy(dtype=np.float32)

    return {
        "site_idx": jnp.asarray(site_idx),
        "x": jnp.asarray(x),
        "y": jnp.asarray(y),
        "n_sites": len(sites),
        "sites": sites,
        "year_min": year_min,
        "year_max": year_max,
        "n_obs": len(df),
    }
