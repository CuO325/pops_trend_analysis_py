import numpy as np
import pandas as pd
import arviz as az
import jax

from numpyro.infer import MCMC, NUTS, log_likelihood


def build_idata(
    model_fn,
    samples,
    data,
    margin_years,
    use_soft_hinge,
):
    x_min = float(data["x"].min())
    x_max = float(data["x"].max())

    ll = log_likelihood(
        model_fn,
        samples,
        site_idx=data["site_idx"],
        x=data["x"],
        y=data["y"],
        n_sites=data["n_sites"],
        x_min=x_min,
        x_max=x_max,
        margin=margin_years,
        use_soft_hinge=use_soft_hinge,
    )

    posterior = {
        key: np.asarray(value)[None, ...]
        for key, value in samples.items()
    }

    return az.from_dict(
        posterior=posterior,
        log_likelihood={
            "y": np.asarray(ll["y"])[None, ...]
        },
        observed_data={
            "y": np.asarray(data["y"])
        },
    )


def run_model(
    model_fn,
    data,
    warmup,
    samples,
    chains,
    seed,
    margin_years,
    use_soft_hinge,
):
    kernel = NUTS(model_fn, target_accept_prob=0.9)

    mcmc = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=chains,
        chain_method="sequential" if chains > 1 else "vectorized",
        progress_bar=False,
    )

    mcmc.run(
        jax.random.PRNGKey(seed),
        site_idx=data["site_idx"],
        x=data["x"],
        y=data["y"],
        n_sites=data["n_sites"],
        x_min=float(data["x"].min()),
        x_max=float(data["x"].max()),
        margin=margin_years,
        use_soft_hinge=use_soft_hinge,
    )

    posterior_samples = mcmc.get_samples()

    idata = build_idata(
        model_fn,
        posterior_samples,
        data,
        margin_years,
        use_soft_hinge,
    )

    divergences = int(
        np.sum(
            mcmc.get_extra_fields().get(
                "diverging",
                np.zeros(1),
            )
        )
    )

    return idata, divergences


def compare_shared_vs_hierarchical_tau(
    annual_df,
    build_panel_fn,
    shared_model_fn,
    hierarchical_model_fn,
    num_warmup=600,
    num_samples=800,
    num_chains=2,
    margin_years=2.0,
    use_soft_hinge=True,
):
    data = build_panel_fn(annual_df)

    shared_idata, shared_div = run_model(
        shared_model_fn,
        data,
        num_warmup,
        num_samples,
        num_chains,
        42,
        margin_years,
        use_soft_hinge,
    )

    hier_idata, hier_div = run_model(
        hierarchical_model_fn,
        data,
        num_warmup,
        num_samples,
        num_chains,
        43,
        margin_years,
        use_soft_hinge,
    )

    idata_dict = {
        "shared_tau": shared_idata,
        "hierarchical_tau_i": hier_idata,
    }

    loo = az.compare(
        idata_dict,
        ic="loo",
        scale="deviance",
    )

    waic = az.compare(
        idata_dict,
        ic="waic",
        scale="deviance",
    )

    pareto_k = {}

    for name, idata in idata_dict.items():
        loo_result = az.loo(
            idata,
            pointwise=True,
            scale="deviance",
        )

        values = np.asarray(
            loo_result.pareto_k
        ).ravel()

        valid = values[np.isfinite(values)]

        pareto_k[name] = {
            "max_k": float(valid.max()) if len(valid) else np.nan,
            "n_gt_05": int(np.sum(valid > 0.5)),
            "n_gt_07": int(np.sum(valid > 0.7)),
            "n_obs": int(len(valid)),
            "values": values,
            "warning": bool(np.any(valid > 0.7)),
        }

    return {
        "best_model_by_loo": str(loo.index[0]),
        "comp_loo": loo,
        "comp_waic": waic,
        "pareto_k": pareto_k,
        "divergences": {
            "shared_tau": shared_div,
            "hierarchical_tau_i": hier_div,
        },
        "idata": idata_dict,
    }
