import pandas as pd
import numpy as np
import arviz as az
import jax
from numpyro.infer import MCMC, NUTS

from .bayes_models import hierarchical_breakpoint_model


def run_mcmc(
    data: dict,
    warmup: int = 600,
    samples: int = 800,
    chains: int = 2,
    seed: int = 42,
    margin: float = 2.0,
    soft_hinge: bool = True,
):
    x_min = float(data["x"].min())
    x_max = float(data["x"].max())

    kernel = NUTS(
        hierarchical_breakpoint_model,
        target_accept_prob=0.9,
    )

    method = "sequential" if chains > 1 else "vectorized"

    mcmc = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=chains,
        chain_method=method,
        progress_bar=False,
    )

    mcmc.run(
        jax.random.PRNGKey(seed),
        site_idx=data["site_idx"],
        x=data["x"],
        y=data["y"],
        n_sites=data["n_sites"],
        x_min=x_min,
        x_max=x_max,
        margin=margin,
        use_soft_hinge=soft_hinge,
    )

    return mcmc


def convergence_summary(mcmc) -> dict:
    if mcmc.num_chains < 2:
        return {
            "df": None,
            "max_rhat": np.nan,
            "min_ess_bulk": np.nan,
            "reason": "Chains=1のためR-hatは計算できません。",
        }

    idata = az.from_numpyro(mcmc)
    df = az.summary(idata).reset_index()
    df = df.rename(columns={df.columns[0]: "param"})

    rhat = df["r_hat"] if "r_hat" in df else None
    ess = df["ess_bulk"] if "ess_bulk" in df else None

    return {
        "df": df,
        "max_rhat": float(rhat.max()) if rhat is not None else np.nan,
        "min_ess_bulk": float(ess.min()) if ess is not None else np.nan,
        "reason": "",
    }


def summarize_fit(mcmc, data: dict) -> dict:
    samples = mcmc.get_samples()
    year_min = data["year_min"]

    tau = np.asarray(samples["tau"])
    beta1 = np.asarray(samples["beta1"])
    beta2 = np.asarray(samples["beta2"])

    mu_tau = year_min + np.asarray(samples["mu_tau"])

    global_summary = {
        "mu_tau_year_mean": float(mu_tau.mean()),
        "mu_tau_year_q025": float(np.quantile(mu_tau, .025)),
        "mu_tau_year_q975": float(np.quantile(mu_tau, .975)),
        "sigma_tau_years": float(np.asarray(
            samples["sigma_tau"]
        ).mean()),
        "sigma_y": float(np.asarray(
            samples["sigma_y"]
        ).mean()),
    }

    rows = []
    for i, site in enumerate(data["sites"]):
        site_tau = year_min + tau[:, i]
        rows.append({
            "site": site,
            "tau_year_mean": float(site_tau.mean()),
            "tau_year_q025": float(np.quantile(site_tau, .025)),
            "tau_year_median": float(np.quantile(site_tau, .5)),
            "tau_year_q975": float(np.quantile(site_tau, .975)),
            "slope1_mean": float(beta1[:, i].mean()),
            "slope2_mean": float(beta2[:, i].mean()),
            "prob_slope_decreased": float(
                np.mean(beta2[:, i] < beta1[:, i])
            ),
        })

    return {
	"mcmc": mcmc,
        "samples": samples,
        "data": data,
        "global_summary": global_summary,
        "site_summary_df": pd.DataFrame(rows),
    	#"divergences": summary["divergences"],
   	#"convergence": summary["convergence"],
        "divergences": int(np.sum(            mcmc.get_extra_fields().get(                "diverging", np.zeros(1) )      )),
        "convergence": convergence_summary(mcmc),
    }


def fit_hierarchical(
    annual_df,
    warmup=600,
    samples=800,
    chains=2,
):
    from .panel import build_panel

    data = build_panel(annual_df)
    mcmc = run_mcmc(
        data,
        warmup=warmup,
        samples=samples,
        chains=chains,
    )
    return summarize_fit(mcmc, data)


import numpy as np
import pandas as pd


def posterior_curves(
    result: dict,
    grid_step: float = 0.5,
) -> pd.DataFrame:
    samples = result["samples"]
    data = result["data"]

    year_min = data["year_min"]
    year_max = data["year_max"]

    x_grid = np.arange(
        0,
        year_max - year_min + 1e-9,
        grid_step,
    )
    years = year_min + x_grid

    alpha = np.asarray(samples["alpha"])
    beta1 = np.asarray(samples["beta1"])
    delta = np.asarray(samples["delta_beta"])
    tau = np.asarray(samples["tau"])

    rows = []

    for i, site in enumerate(data["sites"]):
        hinge = np.maximum(
            0,
            x_grid[None, :] - tau[:, i, None],
        )

        prediction = (
            alpha[:, i, None]
            + beta1[:, i, None] * x_grid[None, :]
            + delta[:, i, None] * hinge
        )

        for j, year in enumerate(years):
            rows.append({
                "site": site,
                "year": float(year),
                "mu_mean": float(prediction[:, j].mean()),
                "mu_q025": float(
                    np.quantile(prediction[:, j], 0.025)
                ),
                "mu_q975": float(
                    np.quantile(prediction[:, j], 0.975)
                ),
            })

    return pd.DataFrame(rows)

