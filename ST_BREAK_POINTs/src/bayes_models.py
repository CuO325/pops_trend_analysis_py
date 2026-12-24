# src/bayes_models.py
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist


def _hinge(x, tau, use_soft_hinge: bool = True, softness: float = 2.0):
    diff = x - tau
    if use_soft_hinge:
        return jax.nn.softplus(softness * diff) / softness
    return jnp.maximum(0.0, diff)

def hinge(x, tau, soft=True, softness=2.0):
    difference = x - tau

    if soft:
        return jax.nn.softplus(softness * difference) / softness

    return jnp.maximum(0.0, difference)


def hierarchical_breakpoint_model(
    site_idx,
    x,
    y=None,
    n_sites=1,
    x_min=0.0,
    x_max=20.0,
    margin=2.0,
    use_soft_hinge=True,
    softness=2.0,
):
    low = x_min + margin
    high = x_max - margin

    if high <= low:
        raise ValueError(
            "変化点の候補範囲がありません。"
            "観測期間を長くするか、marginを小さくしてください。"
        )

    center = (low + high) / 2
    scale = max(1.0, (high - low) * 0.25)

    mean_y = jnp.mean(y) if y is not None else 0.0

    mu_alpha = numpyro.sample(
        "mu_alpha",
        dist.Normal(mean_y, 5.0),
    )
    sigma_alpha = numpyro.sample(
        "sigma_alpha",
        dist.HalfNormal(2.0),
    )

    mu_beta1 = numpyro.sample(
        "mu_beta1",
        dist.Normal(0.0, 1.0),
    )
    sigma_beta1 = numpyro.sample(
        "sigma_beta1",
        dist.HalfNormal(0.5),
    )

    mu_delta = numpyro.sample(
        "mu_delta",
        dist.Normal(0.0, 1.0),
    )
    sigma_delta = numpyro.sample(
        "sigma_delta",
        dist.HalfNormal(0.5),
    )

    mu_tau = numpyro.sample(
        "mu_tau",
        dist.TruncatedNormal(
            center,
            scale,
            low=low,
            high=high,
        ),
    )
    sigma_tau = numpyro.sample(
        "sigma_tau",
        dist.HalfNormal(max(1.0, (high - low) * 0.15)),
    )
    sigma_y = numpyro.sample(
        "sigma_y",
        dist.HalfNormal(1.0),
    )

    with numpyro.plate("site", n_sites):
        alpha_raw = numpyro.sample(
            "alpha_raw",
            dist.Normal(0.0, 1.0),
        )
        beta_raw = numpyro.sample(
            "beta1_raw",
            dist.Normal(0.0, 1.0),
        )
        delta_raw = numpyro.sample(
            "delta_raw",
            dist.Normal(0.0, 1.0),
        )
        tau_raw = numpyro.sample(
            "tau_raw",
            dist.Normal(0.0, 1.0),
        )

        alpha = numpyro.deterministic(
            "alpha",
            mu_alpha + sigma_alpha * alpha_raw,
        )
        beta1 = numpyro.deterministic(
            "beta1",
            mu_beta1 + sigma_beta1 * beta_raw,
        )
        delta = numpyro.deterministic(
            "delta_beta",
            mu_delta + sigma_delta * delta_raw,
        )
        beta2 = numpyro.deterministic(
            "beta2",
            beta1 + delta,
        )
        tau = numpyro.deterministic(
            "tau",
            jnp.clip(
                mu_tau + sigma_tau * tau_raw,
                low,
                high,
            ),
        )

    local_tau = tau[site_idx]
    local_hinge = hinge(
        x,
        local_tau,
        soft=use_soft_hinge,
        softness=softness,
    )

    mean = (
        alpha[site_idx]
        + beta1[site_idx] * x
        + delta[site_idx] * local_hinge
    )

    with numpyro.plate("obs", len(x)):
        numpyro.sample(
            "y",
            dist.Normal(mean, sigma_y),
            obs=y,
        )



def shared_tau_breakpoint_model(
    site_idx,
    x,
    y=None,
    n_sites: int = 1,
    x_min: float = 0.0,
    x_max: float = 20.0,
    margin: float = 2.0,
    use_soft_hinge: bool = True,
    softness: float = 2.0,
):
    """モデルA: 全地点で共通の変化点 tau を持つ 1-Break モデル（切片・傾きは地点別）"""
    mu_alpha = numpyro.sample(
        "mu_alpha", dist.Normal(jnp.mean(y) if y is not None else 0.0, 5.0)
    )
    sigma_alpha = numpyro.sample("sigma_alpha", dist.HalfNormal(2.0))

    mu_beta1 = numpyro.sample("mu_beta1", dist.Normal(0.0, 1.0))
    sigma_beta1 = numpyro.sample("sigma_beta1", dist.HalfNormal(0.5))

    mu_delta = numpyro.sample("mu_delta", dist.Normal(0.0, 1.0))
    sigma_delta = numpyro.sample("sigma_delta", dist.HalfNormal(0.5))

    low_tau = float(x_min + margin)
    high_tau = float(x_max - margin)
    mid_tau = 0.5 * (low_tau + high_tau)
    span_tau = max(1.0, 0.25 * (high_tau - low_tau))

    # 全地点共通の tau
    tau = numpyro.sample(
        "tau", dist.TruncatedNormal(mid_tau, span_tau, low=low_tau, high=high_tau)
    )
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(1.0))

    with numpyro.plate("site", n_sites):
        alpha_raw = numpyro.sample("alpha_raw", dist.Normal(0.0, 1.0))
        beta1_raw = numpyro.sample("beta1_raw", dist.Normal(0.0, 1.0))
        delta_raw = numpyro.sample("delta_raw", dist.Normal(0.0, 1.0))

        alpha = numpyro.deterministic("alpha", mu_alpha + sigma_alpha * alpha_raw)
        beta1 = numpyro.deterministic("beta1", mu_beta1 + sigma_beta1 * beta1_raw)
        delta_beta = numpyro.deterministic("delta_beta", mu_delta + sigma_delta * delta_raw)

    hinge = _hinge(x, tau, use_soft_hinge=use_soft_hinge, softness=softness)
    mu = alpha[site_idx] + beta1[site_idx] * x + delta_beta[site_idx] * hinge

    with numpyro.plate("obs", len(x)):
        numpyro.sample("y", dist.Normal(mu, sigma_y), obs=y)