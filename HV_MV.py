import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ==========================
# データ入力
# ==========================

HV = np.array([
    3.4, 2.7, 5.1, 2.9, 1.6, 2.7, 2.3,
    2.9, 1.4, 1.7, 2.2, 1.9, 2.4,
    1.7, 1.8, 2.0, 3.7, 3.5, 1.1,
    4.7, 5.6
])

MV = np.array([
    4.7, 5.0, 4.8, 5.9, 5.6, 6.8, 5.1,
    5.4, 5.8, 6.9, 6.6, 6.5, 5.8,
    7.1
])

import pandas as pd
import numpy as np

# ==========================
# データ入力
# ==========================
df = pd.read_csv("HV_MV.txt", sep="\t")

# 濃度データを抽出
HV = df.loc[df["HV_MV"] == "HV", "concentration"].to_numpy(dtype=float)
MV = df.loc[df["HV_MV"] == "MV", "concentration"].to_numpy(dtype=float)

# Pythonコードとして出力
print("# ==========================")
print("# データ入力")
print("# ==========================")

print("\nHV = np.array([")
for i, v in enumerate(HV):
    end = "," if i < len(HV)-1 else ""
    print(f"    {v}{end}")
print("])")

print("\nMV = np.array([")
for i, v in enumerate(MV):
    end = "," if i < len(MV)-1 else ""
    print(f"    {v}{end}")
print("])")



# ==========================
# 基本統計量
# ==========================

def descriptives(x):
    return {
        "N": len(x),
        "Mean": np.mean(x),
        "SD": np.std(x, ddof=1),
        "Median": np.median(x),
        "Min": np.min(x),
        "Max": np.max(x)
    }

print("\n==============================")
print("Descriptive Statistics")
print("==============================")

for name, data in {"HV": HV, "MV": MV}.items():
    d = descriptives(data)

    print(f"\n{name}")
    for k, v in d.items():
        print(f"{k:8s}: {v:.4f}" if isinstance(v, float) else f"{k:8s}: {v}")

# ==========================
# 正規性
# ==========================

print("\n==============================")
print("Shapiro-Wilk Test")
print("==============================")

for name, data in {"HV": HV, "MV": MV}.items():

    w, p = stats.shapiro(data)

    print(
        f"{name}: "
        f"W={w:.4f}, "
        f"p={p:.6f}"
    )

# ==========================
# 分散均一性
# ==========================

print("\n==============================")
print("Levene Test")
print("==============================")

lev_stat, lev_p = stats.levene(
    HV,
    MV,
    center='median'
)

print(
    f"Statistic={lev_stat:.4f}, "
    f"p={lev_p:.6f}"
)

# ==========================
# Welch t-test
# ==========================

print("\n==============================")
print("Welch t-test")
print("==============================")

t, p = stats.ttest_ind(
    HV,
    MV,
    equal_var=False
)

print(f"t={t:.4f}")
print(f"p={p:.8f}")

# ==========================
# Mann-Whitney
# ==========================

print("\n==============================")
print("Mann-Whitney U")
print("==============================")

u, p = stats.mannwhitneyu(
    HV,
    MV,
    alternative="two-sided"
)

print(f"U={u:.4f}")
print(f"p={p:.8f}")

# ==========================
# Brunner-Munzel
# ==========================

print("\n==============================")
print("Brunner-Munzel Test")
print("==============================")

bm, p = stats.brunnermunzel(
    HV,
    MV
)

print(f"BM={bm:.4f}")
print(f"p={p:.8f}")

# ==========================
# Cohen's d
# ==========================

n1, n2 = len(HV), len(MV)

s1 = np.var(HV, ddof=1)
s2 = np.var(MV, ddof=1)

pooled_sd = np.sqrt(
    ((n1-1)*s1 + (n2-1)*s2)
    /(n1+n2-2)
)

d = (
    np.mean(MV)-np.mean(HV)
) / pooled_sd

print("\n==============================")
print("Effect Size")
print("==============================")

print(f"Cohen's d = {d:.4f}")

# ==========================
# Cliff's Delta
# ==========================

greater = 0
less = 0

for x in HV:
    for y in MV:
        if x > y:
            greater += 1
        elif x < y:
            less += 1

delta = (
    greater - less
) / (len(HV)*len(MV))

print(f"Cliff's Delta = {delta:.4f}")

import numpy as np
from scipy import stats

# ==========================
# 1. 複数の正規性検定（歪度・尖度・AD検定）
# ==========================
print("\n==============================")
print("Additional Normality Tests & Shape")
print("==============================")

for name, data in {"HV": HV, "MV": MV}.items():
    # 歪度（Skewness: 0に近いほど対称。正の値は右裾が長い）
    skew = stats.skew(data, bias=False)
    # 尖度（Excess Kurtosis: 0に近いほど正規分布に近い）
    kurt = stats.kurtosis(data, bias=False)
    
    # Anderson-Darling検定（裾のズレに敏感な正規性検定）
    ad_res = stats.anderson(data, dist='norm')
    
    # 対数変換後のShapiro-Wilk検定（対数正規性の確認）
    w_log, p_log = stats.shapiro(np.log(data))
    
    print(f"\n[{name}] (N={len(data)})")
    print(f"  Skewness (歪度)          : {skew:.4f}")
    print(f"  Kurtosis (尖度)          : {kurt:.4f}")
    print(f"  Anderson-Darling A^2     : {ad_res.statistic:.4f} (5%臨界値: {ad_res.critical_values[2]:.4f})")
    print(f"  Log-Shapiro-Wilk (対数)  : W={w_log:.4f}, p={p_log:.6f}")

# ==========================
# 2. AICによる分布モデルの直接比較
#    （正規分布 vs 対数正規分布のどちらに当てはまるか）
# ==========================
print("\n==============================")
print("Distribution Model Comparison (AIC)")
print("==============================")

for name, data in {"HV": HV, "MV": MV}.items():
    # 正規分布の最尤推定とAIC（パラメータ数 k=2: loc, scale）
    mu, std = stats.norm.fit(data)
    ll_norm = np.sum(stats.norm.logpdf(data, mu, std))
    aic_norm = 2 * 2 - 2 * ll_norm
    
    # 対数正規分布の最尤推定とAIC（floc=0で2パラメータ化: s, scale）
    s, loc, scale = stats.lognorm.fit(data, floc=0)
    ll_lognorm = np.sum(stats.lognorm.logpdf(data, s, loc, scale))
    aic_lognorm = 2 * 2 - 2 * ll_lognorm
    
    better = "Normal (正規分布)" if aic_norm < aic_lognorm else "Lognormal (対数正規分布)"
    diff = abs(aic_norm - aic_lognorm)
    
    print(f"\n[{name}]")
    print(f"  Normal AIC    : {aic_norm:.4f}")
    print(f"  Lognormal AIC : {aic_lognorm:.4f}")
    print(f"  -> Better fit : {better} (ΔAIC = {diff:.2f})")

# ==========================
# 3. 経験累積分布関数 (ECDF) と理論正規CDFの比較プロット
#    （QQプロット以外の視覚的表現）
# ==========================
#import matplotlib.pyplot as plt

# Windows標準の日本語フォントを指定（文字化け防止）
plt.rcParams['font.family'] = 'Meiryo'  # または 'Yu Gothic' / 'MS Gothic'

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, (name, data) in zip(axes, {"HV": HV, "MV": MV}.items()):
    x_sorted = np.sort(data)
    ecdf = np.arange(1, len(data) + 1) / len(data)
    
    x_grid = np.linspace(data.min() * 0.8, data.max() * 1.1, 200)
    norm_cdf = stats.norm.cdf(x_grid, np.mean(data), np.std(data, ddof=1))
    
    s, loc, scale = stats.lognorm.fit(data, floc=0)
    lognorm_cdf = stats.lognorm.cdf(x_grid, s, loc, scale)
    
    ax.step(x_sorted, ecdf, where='post', label='Empirical CDF (実測)', color='black', linewidth=2)
    ax.plot(x_grid, norm_cdf, '--', label='Normal CDF (正規分布)', color='tab:red')
    ax.plot(x_grid, lognorm_cdf, ':', label='Lognormal CDF (対数正規)', color='tab:blue', linewidth=2)
    ax.set_title(f"ECDF Comparison: {name}")
    ax.set_xlabel("Concentration (pg/m³)")
    ax.set_ylabel("Cumulative Probability")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ==========================
# 可視化
# ==========================

fig, ax = plt.subplots(
    2, 3,
    figsize=(12, 8)
)

# Boxplot
ax[0,0].boxplot(
    [HV, MV],
    tick_labels=["HV","MV"]     #labels=["HV","MV"] has been deprecated in favor of tick_labels
)

ax[0,0].set_title("Boxplot")

# Violin
ax[0,1].violinplot(
    [HV, MV],
    showmeans=True
)

ax[0,1].set_xticks([1,2])
ax[0,1].set_xticklabels(
    ["HV","MV"]
)

ax[0,1].set_title("Violin Plot")

# Histogram
ax[0,2].hist(
    HV,
    bins=8,
    alpha=0.5,
    label="HV"
)

ax[0,2].hist(
    MV,
    bins=8,
    alpha=0.5,
    label="MV"
)

ax[0,2].legend()
ax[0,2].set_title("Histogram")

# QQ Plot
stats.probplot(
    MV,
    dist="norm",
    plot=ax[1,1]
)

ax[1,1].set_title(
    "QQ Plot (MV)"
)

stats.probplot(
    HV,
    dist="norm",
    plot=ax[1,0]
)

ax[1,0].set_title(
    "QQ Plot (HV)"
)
from scipy import stats
import numpy as np

stats.probplot(
    np.log(HV),
    dist="norm",
    plot=ax[1,2]
)

ax[1,2].set_title("QQ Plot (log HV)")
plt.tight_layout()
plt.show()