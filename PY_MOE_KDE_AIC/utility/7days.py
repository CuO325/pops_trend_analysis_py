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
    c_prec: float = 10.0,
    p_true: float = 10.0,
    alpha_hv: float = 1.0,
    alpha_mv: float = 1.0 / 7.0,
    rate_k: float = 1.5,
    t_max: float = 10.0,
) -> None:
    """1. 前駆体・生成物と HV / MV の累積回収量推移"""
    t = np.linspace(0.0, t_max, 1000)
    a_unit, b_unit = pred_and_gen(t, rate_k)

    hv_amount = alpha_hv * (c_prec * b_unit + p_true * t)
    mv_amount = alpha_mv * (c_prec * b_unit + p_true * t)

    plt.figure(figsize=(8, 5))
    plt.plot(t, a_unit, label="Remaining Precursor A (unit flux)")
    plt.plot(t, b_unit, label="Accumulated Target B (unit flux)")
    plt.plot(t, hv_amount, label="HV Total Amount")
    plt.plot(t, mv_amount, label="MV Total Amount (flow = 1/7)")
    plt.xlabel("Time t (days)")
    plt.ylabel("Amount")
    plt.title(f"Collection and Transformation (k = {rate_k} /day, t_1/2 = {half_life_days(rate_k):.2f} d)")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_hv_vs_mv_time_scaling(
    c_prec: float = 10.0,
    p_true: float = 10.0,
    alpha_hv: float = 1.0,
    alpha_mv: float = 1.0 / 7.0,
    rate_k: float = 1.5,
    t_max: float = 10.0,
) -> None:
    """2. 同一時間 t と 7倍時間 (7t) における HV vs MV 回収量比較"""
    t = np.linspace(0.0, t_max, 1000)
    _, b_t = pred_and_gen(t, rate_k)
    _, b_7t = pred_and_gen(7.0 * t, rate_k)

    hv_same_t = alpha_hv * (c_prec * b_t + p_true * t)
    mv_same_t = alpha_mv * (c_prec * b_t + p_true * t)
    mv_7x_time = alpha_mv * (c_prec * b_7t + p_true * (7.0 * t))

    _, b_1d = pred_and_gen(1.0, rate_k)
    _, b_7d = pred_and_gen(7.0, rate_k)
    gen_hv_1d = alpha_hv * c_prec * b_1d
    gen_mv_7d = alpha_mv * c_prec * b_7d
    print(
        f"[Precursor-derived B] HV(1d)={gen_hv_1d:.4f}, "
        f"MV(7d)={gen_mv_7d:.4f}, Ratio(MV 7d / HV 1d)={gen_mv_7d / gen_hv_1d:.4f}"
    )

    plt.figure(figsize=(8, 5))
    plt.plot(t, hv_same_t, label="HV (time = t)")
    plt.plot(t, mv_same_t, label="MV (time = t, flow = 1/7)")
    plt.plot(t, mv_7x_time, "--", label="MV (time = 7t, flow = 1/7)")
    plt.xlabel("Base Time t (days)")
    plt.ylabel("Amount")
    plt.title("HV vs MV: Same Time t and 7x Time (7t)")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_apparent_conc_vs_duration(
    c_prec: float = 10.0,
    p_true: float = 10.0,
    rate_k: float = 1.5,
    t_max: float = 10.0,
) -> None:
    """3. サンプリング期間 T に対する見かけ大気中濃度の推移"""
    t_grid = np.linspace(0.1, t_max, 500)
    c_app_grid = apparent_conc(t_grid, c_prec, p_true, rate_k)

    c_1d = apparent_conc(1.0, c_prec, p_true, rate_k)
    c_7d = apparent_conc(7.0, c_prec, p_true, rate_k)

    print(
        f"[Apparent Conc.] 1d={c_1d:.4f} (+{c_1d - p_true:.4f}), "
        f"7d={c_7d:.4f} (+{c_7d - p_true:.4f}), "
        f"Ratio(7d/1d)={c_7d / c_1d:.4f}"
    )

    plt.figure(figsize=(8, 5))
    plt.plot(t_grid, c_app_grid, label="Apparent Target Concentration")
    plt.axhline(p_true, color="black", linestyle="--", label=f"True Concentration (P = {p_true})")
    plt.scatter([1.0, 7.0], [c_1d, c_7d], zorder=5, label="1-day and 7-day")
    plt.xlabel("Sampling Duration T (days)")
    plt.ylabel("Apparent Concentration")
    plt.title(
        f"Sampling Duration vs. Apparent Conc. "
        f"(C={c_prec}, P={p_true}, k={rate_k} /day, t_1/2={half_life_days(rate_k):.2f} d)"
    )
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


def plot_sensitivity_and_7d_1d_ratio(
    p_true: float = 10.0,
    c_list=(5.0, 20.0, 50.0, 100.0),
    k_fixed: float = 0.2,
    k_list=(0.05, 0.2, 0.5, 1.5),
    c_fixed: float = 1000.0,
    t_max: float = 15.0,
) -> None:
    """4. 前駆体濃度 C と変換速度定数 k を変えたときの見かけ濃度推移と 7日/1日比"""
    t_grid = np.linspace(0.1, t_max, 400)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # (0, 0) Cを変えたときの見かけ濃度推移
    ax = axes[0, 0]
    for c_val in c_list:
        ax.plot(t_grid, apparent_conc(t_grid, c_val, p_true, k_fixed), label=f"C = {c_val}")
    ax.axhline(p_true, color="black", linestyle="--", linewidth=1, label=f"True P = {p_true}")
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.axvline(7.0, color="gray", linestyle=":", linewidth=1)
    ax.set_title(
        f"Apparent Conc. vs. T (k = {k_fixed} /day, t_1/2 = {half_life_days(k_fixed):.2f} d, P = {p_true})"
    )
    ax.set_xlabel("Sampling Duration T (days)")
    ax.set_ylabel("Apparent Concentration")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # (0, 1) Cに対する 7日/1日比
    ax = axes[0, 1]
    c_range = np.linspace(0.0, 150.0, 200)
    ratio_c = apparent_conc(7.0, c_range, p_true, k_fixed) / apparent_conc(1.0, c_range, p_true, k_fixed)
    ax.plot(c_range, ratio_c, color="tab:blue", linewidth=2)
    ax.set_title(f"7-day / 1-day Ratio vs. C (k = {k_fixed} /day, P = {p_true})")
    ax.set_xlabel("Precursor Concentration C")
    ax.set_ylabel("Ratio: C_app(7d) / C_app(1d)")
    ax.grid(True, alpha=0.4)

    # (1, 0) kを変えたときの見かけ濃度推移
    ax = axes[1, 0]
    for k_val in k_list:
        ax.plot(
            t_grid,
            apparent_conc(t_grid, c_fixed, p_true, k_val),
            label=f"k = {k_val} /day (t_1/2 = {half_life_days(k_val):.2f} d)",
        )
    ax.axhline(p_true, color="black", linestyle="--", linewidth=1, label=f"True P = {p_true}")
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.axvline(7.0, color="gray", linestyle=":", linewidth=1)
    ax.set_title(f"Apparent Conc. vs. T (C = {c_fixed}, P = {p_true})")
    ax.set_xlabel("Sampling Duration T (days)")
    ax.set_ylabel("Apparent Concentration")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # (1, 1) kに対する 7日/1日比
    ax = axes[1, 1]
    k_range = np.linspace(0.001, 2.5, 300)
    ratio_k = apparent_conc(7.0, c_fixed, p_true, k_range) / apparent_conc(1.0, c_fixed, p_true, k_range)
    ax.plot(k_range, ratio_k, color="tab:orange", linewidth=2)

    # 極大点
    imax = np.argmax(ratio_k)
    k_peak = k_range[imax]
    ratio_peak = ratio_k[imax]

    # 極大点を表示
    ax.scatter(
        k_peak,
        ratio_peak,
        color="red",
        s=80,
        zorder=5,
        label=f"Peak (k={k_peak:.3f})",
    )

    # 注記
    ax.annotate(
        f"k={k_peak:.3f} /d\nRatio={ratio_peak:.3f}\nt1/2={half_life_days(k_peak):.2f} d)",
        xy=(k_peak, ratio_peak),
        xytext=(20, -100),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->"),
        fontsize=9,
    )

    ax.set_title(f"7-day / 1-day Ratio vs. k (C = {c_fixed}, P = {p_true})")
    ax.set_xlabel("Conversion Rate Constant k (1/day)")
    ax.set_ylabel("Ratio: C_app(7d) / C_app(1d)")
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.show()


def plot_2d_ratio_map() -> None:
    """パターンC: 濃度比 (C/P) と速度定数 k に対する 7日/1日比の2次元マップ"""
    # 1. 2次元グリッドの作成（等高線・カラーマップ用）
    cp_grid = np.geomspace(1e-1, 1e5, 300)  # 横軸: 前駆体/ターゲット濃度比 C/P
    k_grid = np.geomspace(1e-3, 3.0, 300)   # 縦軸: 変換速度定数 k (1/day)
    CP, K = np.meshgrid(cp_grid, k_grid)

    # 無次元化された 7日/1日比: R = (1 + (C/P)*f(7k)) / (1 + (C/P)*f(k))
    RATIO_MAP = (1.0 + CP * conversion_fraction(7.0 * K)) / (
        1.0 + CP * conversion_fraction(K)
    )

    # 2. 各 C/P における最大倍率とそのときのピーク k（尾根線）の計算
    cp_ridge = np.geomspace(1e-1, 1e5, 300)
    k_search = np.geomspace(1e-5, 5.0, 5000)
    k_peaks = []
    for cp in cp_ridge:
        ratio = (1.0 + cp * conversion_fraction(7.0 * k_search)) / (
            1.0 + cp * conversion_fraction(k_search)
        )
        k_peaks.append(k_search[np.argmax(ratio)])

    # 3. プロット
    fig, ax = plt.subplots(figsize=(7, 5.5))

    # 塗りつぶし等高線（カラーマップ）
    cf = ax.contourf(
        CP, K, RATIO_MAP, levels=np.linspace(1.0, 7.0, 61), cmap="viridis"
    )
    plt.colorbar(cf, ax=ax, label="7-day / 1-day Apparent Conc. Ratio")

    # 白い等高線と数値ラベル
    levels = [1.1, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 6.9]
    cs = ax.contour(CP, K, RATIO_MAP, levels=levels, colors="white", linewidths=0.8)
    ax.clabel(cs, inline=True, fontsize=8.5, fmt="%.1f")

    # 最大倍率を与える尾根線（赤い破線）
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
    ax.set_title("2D Map of 7-day / 1-day Ratio & Peak Ridge")
    ax.legend(loc="lower left")
    ax.grid(True, which="both", alpha=0.25, color="white")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    p_true = 10.0

    plot_collection_and_transformation()
    plot_hv_vs_mv_time_scaling()
    plot_apparent_conc_vs_duration()
    plot_sensitivity_and_7d_1d_ratio(
        p_true=p_true,
        c_list=(5.0, 20.0, 50.0, 100.0),
        k_fixed=0.2,
        k_list=(0.05, 0.2, 0.5, 0.77, 1.5),
        c_fixed=1000.0,
        t_max=15.0,
    )

    # C -> +0 の極限で R(k) が最大になる k（f(7k) - f(k) の最大化）
    res_c0 = minimize_scalar(
        lambda k: -(conversion_fraction(7.0 * k) - conversion_fraction(k)),
        bounds=(1e-4, 5.0),
        method="bounded",
    )
    k_c0_peak = res_c0.x  # 約 0.6253

    c_values = np.geomspace(1e-2, 1e7, 250)
    k_range = np.geomspace(1e-5, 5.0, 4000)

    max_ratios = []
    k_peaks = []

    for c in c_values:
        ratio = (
            apparent_conc(7.0, c, p_true, k_range)
            / apparent_conc(1.0, c, p_true, k_range)
        )
        idx = np.argmax(ratio)
        max_ratios.append(ratio[idx])
        k_peaks.append(k_range[idx])

    plt.figure(figsize=(6.5, 5))
    # C > 0 のピーク推移（C -> +0 で (1.0, ~0.6253) に接続）
    plt.plot(max_ratios, k_peaks, "-o", ms=2.5, label="Peak (k, Max Ratio) for C > 0")
    # Ratio = 1 となる 2 点を個別にプロット
    plt.scatter(
        [1.0, 1.0],
        [0.0, k_c0_peak],
        color="red",
        zorder=5,
        s=40,
        label=f"Ratio = 1 Points: (1.0, 0.0) and (1.0, ~{k_c0_peak:.3f})",
    )
    plt.xlim(0.95, 7.05)
    plt.ylim(-0.05, 0.75)
    plt.xlabel("Maximum 7-day / 1-day Ratio")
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
        ratio = (1.0 + cp * conversion_fraction(7.0 * k_range)) / (
            1.0 + cp * conversion_fraction(k_range)
        )
        idx = np.argmax(ratio)
        max_ratios.append(ratio[idx])
        k_peaks.append(k_range[idx])

    # 例：パターンB（2軸プロット）
    fig, ax = plt.subplots(figsize=(7, 5))
    (l1,) = ax.semilogx(
        cp_ratios, max_ratios, color="tab:blue", linewidth=2.5, label="Max 7d/1d Ratio (Left)"
    )
    ax.axhline(7.0, color="tab:blue", linestyle="--", alpha=0.5, label="Theoretical Limit = 7.0")
    ax.set_xlabel("Precursor-to-Target Concentration Ratio (C / P)")
    ax.set_ylabel("Maximum 7-day / 1-day Ratio", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_ylim(0.8, 7.3)
    ax.grid(True, which="both", alpha=0.4)

    ax2 = ax.twinx()
    (l2,) = ax2.semilogx(
        cp_ratios, k_peaks, color="tab:orange", linewidth=2.5, linestyle="-.", label="Peak k (Right)"
    )
    ax2.set_ylabel("k at Maximum Ratio (1/day)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    ax2.set_ylim(-0.05, 0.75)

    lines = [l1, l2]
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    plt.title("Upper Limit of 7d/1d Ratio and Peak k vs. C/P")
    plt.tight_layout()
    plt.show()

    plot_2d_ratio_map()