import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar


def half_life_days(rate_k: float) -> float:
    """擬一次速度定数 k (1/日) から半減期 (日) を返す"""
    return np.log(2.0) / rate_k


def conversion_fraction(u):
    """無次元反応量 u = k * T に対する平均転換率 1 - (1 - exp(-u)) / u"""
    u_arr = np.asarray(u, dtype=float)
    small = np.abs(u_arr) < 1e-6
    out = np.empty_like(u_arr)

    u_s = u_arr[small]
    out[small] = 0.5 * u_s - (u_s**2) / 6.0 + (u_s**3) / 24.0

    u_l = u_arr[~small]
    out[~small] = 1.0 - (1.0 - np.exp(-u_l)) / u_l

    return float(out.item()) if np.ndim(u) == 0 else out


def pred_and_gen(tau, rate_k: float):
    """単位捕集速度 (1.0) あたりの残存前駆体 A(tau) と累積生成ターゲット B(tau)"""
    remaining_a = (1.0 / rate_k) * (1.0 - np.exp(-rate_k * tau))
    accumulated_b = tau - remaining_a
    return remaining_a, accumulated_b


def apparent_conc(T, c_prec: float, p_true: float, rate_k: float):
    """サンプリング期間 T におけるターゲットの見かけの大気中濃度"""
    return p_true + c_prec * conversion_fraction(rate_k * np.asarray(T, dtype=float))


def plot_collection_and_transformation(
    compare_days: float = 7.0,
    c_prec: float = 10.0,
    p_true: float = 10.0,
    alpha_hv: float = 1.0,
    alpha_mv: float | None = None,
    rate_k: float = 1.5,
    t_max: float = 10.0,
) -> None:
    """1. 前駆体・生成物と HV / MV の累積回収量推移"""
    if alpha_mv is None:
        alpha_mv = 1.0 / compare_days

    t = np.linspace(0.0, t_max, 1000)
    a_unit, b_unit = pred_and_gen(t, rate_k)

    hv_amount = alpha_hv * (c_prec * b_unit + p_true * t)
    mv_amount = alpha_mv * (c_prec * b_unit + p_true * t)

    plt.figure(figsize=(8, 5))
    plt.plot(t, a_unit, label="Remaining Precursor A (unit flux)")
    plt.plot(t, b_unit, label="Accumulated Target B (unit flux)")
    plt.plot(t, hv_amount, label="HV Total Amount")
    plt.plot(t, mv_amount, label=f"MV Total Amount (flow = 1/{compare_days:g})")
    plt.xlabel("Time t (days)")
    plt.ylabel("Amount")
    plt.title(
        f"Collection and Transformation (k = {rate_k}/day, t_1/2 = {half_life_days(rate_k):.2f} d)"
    )
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_hv_vs_mv_time_scaling(
    compare_days: float = 7.0,
    base_days: float = 1.0,
    c_prec: float = 10.0,
    p_true: float = 10.0,
    alpha_hv: float = 1.0,
    alpha_mv: float | None = None,
    rate_k: float = 1.5,
    t_max: float = 10.0,
) -> None:
    """2. 同一時間 t と N倍時間 (N*t) における HV vs MV 回収量比較"""
    scale = compare_days / base_days
    if alpha_mv is None:
        alpha_mv = 1.0 / scale

    t = np.linspace(0.0, t_max, 1000)
    _, b_t = pred_and_gen(t, rate_k)
    _, b_nt = pred_and_gen(scale * t, rate_k)

    hv_same_t = alpha_hv * (c_prec * b_t + p_true * t)
    mv_same_t = alpha_mv * (c_prec * b_t + p_true * t)
    mv_nx_time = alpha_mv * (c_prec * b_nt + p_true * (scale * t))

    _, b_base = pred_and_gen(base_days, rate_k)
    _, b_comp = pred_and_gen(compare_days, rate_k)
    gen_hv_base = alpha_hv * c_prec * b_base
    gen_mv_comp = alpha_mv * c_prec * b_comp
    print(
        f"[Precursor-derived B] HV({base_days:g}d)={gen_hv_base:.4f}, "
        f"MV({compare_days:g}d)={gen_mv_comp:.4f}, "
        f"Ratio(MV {compare_days:g}d / HV {base_days:g}d)={gen_mv_comp / gen_hv_base:.4f}"
    )

    plt.figure(figsize=(8, 5))
    plt.plot(t, hv_same_t, label="HV (time = t)")
    plt.plot(t, mv_same_t, label=f"MV (time = t, flow = 1/{scale:g})")
    plt.plot(t, mv_nx_time, "--", label=f"MV (time = {scale:g}t, flow = 1/{scale:g})")
    plt.xlabel("Base Time t (days)")
    plt.ylabel("Amount")
    plt.title(f"HV vs MV: Same Time t and {scale:g}x Time ({scale:g}t)")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_apparent_conc_vs_duration(
    compare_days: float = 7.0,
    base_days: float = 1.0,
    c_prec: float = 10.0,
    p_true: float = 10.0,
    rate_k: float = 1.5,
    t_max: float | None = None,
) -> None:
    """3. サンプリング期間 T に対する見かけ大気中濃度の推移"""
    if t_max is None:
        t_max = max(10.0, compare_days * 1.5)

    t_grid = np.linspace(0.1, t_max, 500)
    c_app_grid = apparent_conc(t_grid, c_prec, p_true, rate_k)

    c_base = apparent_conc(base_days, c_prec, p_true, rate_k)
    c_comp = apparent_conc(compare_days, c_prec, p_true, rate_k)

    print(
        f"[Apparent Conc.] {base_days:g}d={c_base:.4f} (+{c_base - p_true:.4f}), "
        f"{compare_days:g}d={c_comp:.4f} (+{c_comp - p_true:.4f}), "
        f"Ratio({compare_days:g}d/{base_days:g}d)={c_comp / c_base:.4f}"
    )

    plt.figure(figsize=(8, 5))
    plt.plot(t_grid, c_app_grid, label="Apparent Target Concentration")
    plt.axhline(p_true, color="black", linestyle="--", label=f"True Concentration (P = {p_true})")
    plt.scatter(
        [base_days, compare_days],
        [c_base, c_comp],
        zorder=5,
        label=f"{base_days:g}-day and {compare_days:g}-day",
    )
    plt.xlabel("Sampling Duration T (days)")
    plt.ylabel("Apparent Concentration")
    plt.title(
        f"Sampling Duration vs. Apparent Conc. "
        f"(C={c_prec}, P={p_true}, k={rate_k}/day, t_1/2={half_life_days(rate_k):.2f} d)"
    )
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_sensitivity_and_ratio(
    compare_days: float = 7.0,
    base_days: float = 1.0,
    p_true: float = 10.0,
    c_list=(5.0, 20.0, 50.0, 100.0),
    k_fixed: float = 0.2,
    k_list=(0.05, 0.2, 0.5, 1.5),
    c_fixed: float = 1000.0,
    t_max: float | None = None,
) -> None:
    """4. 前駆体濃度 C と変換速度定数 k を変えたときの見かけ濃度推移と 比較日数/基準日数 比"""
    if t_max is None:
        t_max = max(15.0, compare_days * 1.5)

    t_grid = np.linspace(0.1, t_max, 400)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # (0, 0) Cを変えたときの見かけ濃度推移
    ax = axes[0, 0]
    for c_val in c_list:
        ax.plot(t_grid, apparent_conc(t_grid, c_val, p_true, k_fixed), label=f"C = {c_val}")
    ax.axhline(p_true, color="black", linestyle="--", linewidth=1, label=f"True P = {p_true}")
    ax.axvline(base_days, color="gray", linestyle=":", linewidth=1)
    ax.axvline(compare_days, color="gray", linestyle=":", linewidth=1)
    ax.set_title(
        f"Apparent Conc. vs. T (k = {k_fixed}/day, t_1/2 = {half_life_days(k_fixed):.2f} d, P = {p_true})"
    )
    ax.set_xlabel("Sampling Duration T (days)")
    ax.set_ylabel("Apparent Concentration")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # (0, 1) Cに対する比
    ax = axes[0, 1]
    c_range = np.linspace(0.0, 150.0, 200)
    ratio_c = (
        apparent_conc(compare_days, c_range, p_true, k_fixed)
        / apparent_conc(base_days, c_range, p_true, k_fixed)
    )
    ax.plot(c_range, ratio_c, color="tab:blue", linewidth=2)
    ax.set_title(
        f"{compare_days:g}-day / {base_days:g}-day Ratio vs. C (k = {k_fixed}/day, P = {p_true})"
    )
    ax.set_xlabel("Precursor Concentration C")
    ax.set_ylabel(f"Ratio: C_app({compare_days:g}d) / C_app({base_days:g}d)")
    ax.grid(True, alpha=0.4)

    # (1, 0) kを変えたときの見かけ濃度推移
    ax = axes[1, 0]
    for k_val in k_list:
        ax.plot(
            t_grid,
            apparent_conc(t_grid, c_fixed, p_true, k_val),
            label=f"k = {k_val}/day (t_1/2 = {half_life_days(k_val):.2f} d)",
        )
    ax.axhline(p_true, color="black", linestyle="--", linewidth=1, label=f"True P = {p_true}")
    ax.axvline(base_days, color="gray", linestyle=":", linewidth=1)
    ax.axvline(compare_days, color="gray", linestyle=":", linewidth=1)
    ax.set_title(f"Apparent Conc. vs. T (C = {c_fixed}, P = {p_true})")
    ax.set_xlabel("Sampling Duration T (days)")
    ax.set_ylabel("Apparent Concentration")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # (1, 1) kに対する比
    ax = axes[1, 1]
    k_range = np.linspace(0.001, 2.5, 300)
    ratio_k = (
        apparent_conc(compare_days, c_fixed, p_true, k_range)
        / apparent_conc(base_days, c_fixed, p_true, k_range)
    )
    ax.plot(k_range, ratio_k, color="tab:orange", linewidth=2)

    imax = np.argmax(ratio_k)
    k_peak = k_range[imax]
    ratio_peak = ratio_k[imax]

    ax.scatter(k_peak, ratio_peak, color="red", s=80, zorder=5, label=f"Peak (k={k_peak:.3f})")
    ax.annotate(
        f"k={k_peak:.3f}/d\nRatio={ratio_peak:.3f}\nt1/2={half_life_days(k_peak):.2f} d",
        xy=(k_peak, ratio_peak),
        xytext=(20, -100),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->"),
        fontsize=9,
    )

    ax.set_title(
        f"{compare_days:g}-day / {base_days:g}-day Ratio vs. k (C = {c_fixed}, P = {p_true})"
    )
    ax.set_xlabel("Conversion Rate Constant k (1/day)")
    ax.set_ylabel(f"Ratio: C_app({compare_days:g}d) / C_app({base_days:g}d)")
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.show()


def plot_2d_ratio_map(compare_days: float = 7.0, base_days: float = 1.0) -> None:
    """パターンC: 濃度比 (C/P) と速度定数 k に対する比の2次元マップ"""
    max_limit = max(compare_days / base_days, base_days / compare_days)
    cp_grid = np.geomspace(1e-1, 1e5, 300)
    k_grid = np.geomspace(1e-3, 3.0, 300)
    CP, K = np.meshgrid(cp_grid, k_grid)

    RATIO_MAP = (1.0 + CP * conversion_fraction(compare_days * K)) / (
        1.0 + CP * conversion_fraction(base_days * K)
    )

    cp_ridge = np.geomspace(1e-1, 1e5, 300)
    k_search = np.geomspace(1e-5, 5.0, 5000)
    k_peaks = []
    for cp in cp_ridge:
        ratio = (1.0 + cp * conversion_fraction(compare_days * k_search)) / (
            1.0 + cp * conversion_fraction(base_days * k_search)
        )
        k_peaks.append(k_search[np.argmax(ratio)])

    fig, ax = plt.subplots(figsize=(7, 5.5))
    cf = ax.contourf(
        CP, K, RATIO_MAP, levels=np.linspace(1.0, max_limit, 61), cmap="viridis"
    )
    plt.colorbar(
        cf, ax=ax, label=f"{compare_days:g}-day / {base_days:g}-day Apparent Conc. Ratio"
    )

    # 等高線レベルを理論上限に合わせて動的生成
    levels = [v for v in [1.1, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 6.9] if v < max_limit]
    if not levels:
        levels = np.linspace(1.05, max_limit * 0.95, 5).tolist()
    cs = ax.contour(CP, K, RATIO_MAP, levels=levels, colors="white", linewidths=0.8)
    ax.clabel(cs, inline=True, fontsize=8.5, fmt="%.1f")

    ax.plot(
        cp_ridge,
        k_peaks,
        color="red",
        linewidth=2.2,
        linestyle="--",
        label="Peak Ridge (Max Ratio at each C/P)",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Precursor-to-Target Concentration Ratio (C / P)")
    ax.set_ylabel("Conversion Rate Constant k (1/day)")
    ax.set_title(
        f"2D Map of {compare_days:g}-day / {base_days:g}-day Ratio & Peak Ridge"
    )
    ax.legend(loc="lower left")
    ax.grid(True, which="both", alpha=0.25, color="white")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 入力で比較日数を指定（空欄 Enter ならデフォルト 7 日）
    user_input = input("比較するサンプリング日数を入力してください (デフォルト: 7): ").strip()
    compare_days = float(user_input) if user_input else 7.0
    base_days = 1.0
    p_true = 10.0
    max_limit = compare_days / base_days

    plot_collection_and_transformation(compare_days=compare_days)
    plot_hv_vs_mv_time_scaling(compare_days=compare_days, base_days=base_days)
    plot_apparent_conc_vs_duration(compare_days=compare_days, base_days=base_days)
    plot_sensitivity_and_ratio(
        compare_days=compare_days,
        base_days=base_days,
        p_true=p_true,
        c_list=(5.0, 20.0, 50.0, 100.0),
        k_fixed=0.2,
        k_list=(0.05, 0.2, 0.5, 0.77, 1.5),
        c_fixed=1000.0,
    )

    # C -> +0 の極限で R(k) が最大になる k
    res_c0 = minimize_scalar(
        lambda k: -(
            conversion_fraction(compare_days * k) - conversion_fraction(base_days * k)
        ),
        bounds=(1e-4, 5.0),
        method="bounded",
    )
    k_c0_peak = res_c0.x

    c_values = np.geomspace(1e-2, 1e7, 250)
    k_range = np.geomspace(1e-5, 5.0, 4000)

    max_ratios = []
    k_peaks = []
    for c in c_values:
        ratio = apparent_conc(compare_days, c, p_true, k_range) / apparent_conc(
            base_days, c, p_true, k_range
        )
        idx = np.argmax(ratio)
        max_ratios.append(ratio[idx])
        k_peaks.append(k_range[idx])

    plt.figure(figsize=(6.5, 5))
    plt.plot(max_ratios, k_peaks, "-o", ms=2.5, label="Peak (k, Max Ratio) for C > 0")
    plt.scatter(
        [1.0, 1.0],
        [0.0, k_c0_peak],
        color="red",
        zorder=5,
        s=40,
        label=f"Ratio = 1 Points: (1.0, 0.0) and (1.0, ~{k_c0_peak:.3f})",
    )
    plt.xlim(0.95, max_limit + 0.05)
    plt.ylim(-0.05, max(0.75, k_c0_peak + 0.1))
    plt.xlabel(f"Maximum {compare_days:g}-day / {base_days:g}-day Ratio")
    plt.ylabel("k at Maximum Ratio (1/day)")
    plt.title("Peak k versus Maximum Ratio")
    plt.legend(loc="upper right", fontsize=8.5)
    plt.grid(True, alpha=0.5)
    plt.tight_layout()
    plt.show()

    cp_ratios = np.geomspace(1e-2, 1e6, 300)
    k_range = np.geomspace(1e-5, 5.0, 5000)

    max_ratios = []
    k_peaks = []
    for cp in cp_ratios:
        ratio = (1.0 + cp * conversion_fraction(compare_days * k_range)) / (
            1.0 + cp * conversion_fraction(base_days * k_range)
        )
        idx = np.argmax(ratio)
        max_ratios.append(ratio[idx])
        k_peaks.append(k_range[idx])

    fig, ax = plt.subplots(figsize=(7, 5))
    (l1,) = ax.semilogx(
        cp_ratios,
        max_ratios,
        color="tab:blue",
        linewidth=2.5,
        label=f"Max {compare_days:g}d/{base_days:g}d Ratio (Left)",
    )
    ax.axhline(
        max_limit,
        color="tab:blue",
        linestyle="--",
        alpha=0.5,
        label=f"Theoretical Limit = {max_limit:g}",
    )
    ax.set_xlabel("Precursor-to-Target Concentration Ratio (C / P)")
    ax.set_ylabel(
        f"Maximum {compare_days:g}-day / {base_days:g}-day Ratio", color="tab:blue"
    )
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_ylim(0.8, max_limit + 0.3)
    ax.grid(True, which="both", alpha=0.4)

    ax2 = ax.twinx()
    (l2,) = ax2.semilogx(
        cp_ratios,
        k_peaks,
        color="tab:orange",
        linewidth=2.5,
        linestyle="-.",
        label="Peak k (Right)",
    )
    ax2.set_ylabel("k at Maximum Ratio (1/day)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    ax2.set_ylim(-0.05, max(0.75, k_c0_peak + 0.1))

    lines = [l1, l2]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    plt.title(
        f"Upper Limit of {compare_days:g}d/{base_days:g}d Ratio and Peak k vs. C/P"
    )
    plt.tight_layout()
    plt.show()

    plot_2d_ratio_map(compare_days=compare_days, base_days=base_days)