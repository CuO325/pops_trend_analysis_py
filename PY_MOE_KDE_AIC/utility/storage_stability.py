import numpy as np
import matplotlib.pyplot as plt
#import japanize_matplotlib as plt

# Windows標準の日本語フォントを指定（優先順位順にリスト化）
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic"]
# マイナス記号が文字化けするのを防ぐ設定
plt.rcParams["axes.unicode_minus"] = False

def half_life_days(rate_k):
    """擬一次速度定数 k (1/日) から半減期 (日) を計算"""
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


def apparent_conc(
    T,
    c_prec: float,
    p_true: float,
    rate_k: float,
    t_store: float = 0.0,
    k_store: float | None = None,
):
    """
    サンプリング期間 T および保管期間 t_store におけるターゲットの見かけの大気中濃度。

    Parameters
    ----------
    T : float or array-like
        サンプリング期間 (日)
    c_prec : float
        前駆体の大気中濃度
    p_true : float
        ターゲット物質の本来の大気中濃度
    rate_k : float
        サンプリング中の捕集材上での擬一次変換速度定数 (1/日)
    t_store : float, default=0.0
        サンプリング終了後から分析までの保管期間 (日)
    k_store : float or None, default=None
        保管中の擬一次変換速度定数 (1/日)。None の場合は rate_k と同じ値を使用。
    """
    if k_store is None:
        k_store = rate_k

    T_arr = np.asarray(T, dtype=float)
    t_store_arr = np.asarray(t_store, dtype=float)

    # 1. サンプリング中の転換率 f_samp
    f_samp = conversion_fraction(rate_k * T_arr)

    # 2. サンプリング終了時に未反応で残存している割合 (1 - f_samp) のうち、
    #    保管期間 t_store 中に追加で変換される割合 f_store_add
    f_store_add = (1.0 - f_samp) * (1.0 - np.exp(-k_store * t_store_arr))

    # 合計の転換率
    total_conv = f_samp + f_store_add
    res = p_true + c_prec * total_conv

    if np.ndim(T) == 0 and np.ndim(t_store) == 0:
        return float(res.item())
    return res


def plot_storage_effect():
    """保管時間と保管温度（k_store）が見かけ濃度に与える影響を可視化"""
    # パラメータ設定
    p_true = 1.0       # 本来のターゲット濃度 (基準値 1.0)
    c_prec = 2.0       # 前駆体濃度 (ターゲットの2倍存在すると仮定)
    rate_k = np.log(2.0) / 3.0  # サンプリング中の半減期 = 3.0日 (k ≈ 0.231 /日)

    t_store_days = np.linspace(0, 14, 200)  # 保管期間 0〜14日

    # 保管条件ごとの速度定数 k_store
    conditions = [
        ("室温保管 (k_store = k, 半減期 3日)", rate_k, "#d62728", "-"),
        ("冷蔵保管 (k_store = k/5, 半減期 15日)", rate_k / 5.0, "#ff7f0e", "--"),
        ("冷凍保管 (k_store = k/30, 半減期 90日)", rate_k / 30.0, "#1f77b4", "-."),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    sampling_cases = [
        (1.0, "HV 1日サンプリング (T = 1 day)"),
        (7.0, "MV 7日サンプリング (T = 7 days)"),
    ]

    for ax, (T_val, title) in zip(axes, sampling_cases):
        # 真の濃度ライン
        ax.axhline(p_true, color="black", linestyle=":", linewidth=1.2, label="真の濃度 (P_true)")
        # 最大到達濃度 (全前駆体が変換された場合)
        ax.axhline(
            p_true + c_prec,
            color="gray",
            linestyle=":",
            linewidth=1.0,
            label="上限 (P_true + C_prec)",
        )

        for label, k_st, color, ls in conditions:
            c_app = apparent_conc(
                T=T_val,
                c_prec=c_prec,
                p_true=p_true,
                rate_k=rate_k,
                t_store=t_store_days,
                k_store=k_st,
            )
            ax.plot(t_store_days, c_app, label=label, color=color, linestyle=ls, linewidth=2)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("サンプリング後の保管期間 t_store (日)")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("見かけのターゲット濃度 C_app")
    axes[1].legend(loc="lower right", fontsize=9)
    plt.suptitle(
        f"サンプリング後の保管条件によるアーティファクト増加 (P_true={p_true}, C_prec={c_prec}, サンプリング中半減期=3日)",
        fontsize=12,
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_storage_effect()