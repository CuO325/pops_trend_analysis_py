
```markdown
# PY_MOE_KDE_AIC

環境省の化学物質環境実態調査（黒本）における経年変化解析モデル（KDE-MLE / AIC）を核に、**FFT-KDE を用いた高速ベイズ推定・熱力学積分（TI）**および**2群濃度データの統計比較・分布評価**までをまとめた解析ディレクトリです[cite: 1, 2, 3]。

---

## 📁 ディレクトリ構成

```text
PY_MOE_KDE_AIC/
├── kde_mle/                      # 環境省（黒本）準拠の KDE-MLE / AIC 解析[cite: 2]
├── PY_pops_moe_analysis_plus/    # FFT-KDE + ベイズ推定（emcee）+ 熱力学積分（TI）解析[cite: 1]
├── utility/                      # 2群濃度データ（HV / MV）の統計解析・分布評価[cite: 3]
└── README.md                     # 本ファイル

```

---

## 📂 各サブフォルダーの概要

| フォルダー | 主なスクリプト | 目的・アプローチ | 特徴 |
| --- | --- | --- | --- |
| **[kde_mle](https://github.com/CuO325/pops_trend_analysis_py/tree/main/PY_MOE_KDE_AIC/kde_mle)** | `kde_mle_iterative_v1_1e.py` | 環境省（2025）補足説明に準拠した経年変化解析

 | 軽量・高速。KDE-MLE（simple / iterative / 年度別残差合成）、ブートストラップ検定、二項ロジスティック回帰、AICc 算出に対応

 |
| **[PY_pops_moe_analysis_plus](https://github.com/CuO325/pops_trend_analysis_py/tree/main/PY_MOE_KDE_AIC/PY_pops_moe_analysis_plus)** | `pops_fft_kde_analysis_v1.2a.py` | FFT-KDE をベースにしたベイズ推定・モデル比較

 | `emcee` による MCMC 推定、熱力学積分（TI）によるベイズ因子（$BF_{10}$）算出、HTML レポート・JSON・プロットの自動出力

 |
| **[utility](https://github.com/CuO325/pops_trend_analysis_py/tree/main/PY_MOE_KDE_AIC/utility)** | `HV_MV_stat.py` | `HV` / `MV` の 2群濃度データ比較と分布評価

 | 基本統計量、正規性・等分散性検定、2群間差検定（Welch / Mann-Whitney / Brunner-Munzel）、効果量、AIC 分布比較、ECDF/QQ プロット出力

 |

---

## 🔍 各ツールの詳細

### 1. [kde_mle](https://github.com/CuO325/pops_trend_analysis_py/tree/main/PY_MOE_KDE_AIC/kde_mle) — KDE-MLE / AIC（環境省 補足説明準拠）

POPs 等の環境モニタリングデータに対し、0次モデル（傾向なし）と 1次モデル（傾向あり）を AIC / AICc で比較し、経年トレンドを多角的に評価します。

* **実装されている 5 つの解析手法**
1. **KDE-MLE（simple）**: 全データ残差から単一 KDE を構築し最尤推定（数値ヘッセ行列で 95% CI 算出）


2. **KDE-MLE（iterative）**: 全体残差 KDE を反復更新しながら MLE を実行（残差ブートストラップで 95% CI 算出）


3. **KDE-MLE（MOE Fig.5 Yearly Pooled）**: 年度ごとの残差分布を合成して共通分布を構築（年度内平均による中心化と共通バンド幅で切片ドリフトとスパイク化を抑制）


4. **ブートストラップ検定**: 観測期間を前期・後期に分割し、平均値差の 95% CI を評価


5. **二項ロジスティック回帰**: 最大検出下限値を基準とした ND 割合の経年変化を評価




* **実行例**:
```bash
python kde_mle_iterative_v1_1e.py
# ファイル名やディレクトリを指定する場合
python kde_mle_iterative_v1_1e.py 水質 底質 生物 --data-dir data --output-dir outputs

```


詳細は `kde_mle/` 内の README を参照してください。



---

### 2. [PY_pops_moe_analysis_plus](https://github.com/CuO325/pops_trend_analysis_py/tree/main/PY_MOE_KDE_AIC/PY_pops_moe_analysis_plus) — FFT-KDE ベイズ推定・熱力学積分（TI）

FFT を活用したカーネル密度推定（FFT-KDE）をベースに、頻度主義（MLE-AIC）とベイズ統計（MCMC + TI）を併用した堅牢な傾向判定を行います。

* **主な機能・出力**
* `emcee` による MCMC 事後分布推定（収束判定 R-hat、CI 幅による Auto-Stop 対応）


* 熱力学積分（TI）による対数周辺尤度（`logZ`）とベイズ因子（$BF_{10}$）の算出（Kass & Raftery, 1995 準拠の判定基準を採用）


* `RUN_TI`、`MIN_SAMPLES`、`PROB_THRESHOLD` や `DEFAULT_BAYES_CFG`（LOO 尤度、$\beta$ スケジュールなど）で柔軟に設定変更が可能


* 結果を JSON ファイル、詳細な HTML レポート、プロット画像（`outputs/plots_fft_kde`）として自動保存




* **実行例**:
```bash
python pops_fft_kde_analysis_v1.2a.py

```


詳細は `PY_pops_moe_analysis_plus/` 内の README を参照してください。



---

### 3. [utility](https://github.com/CuO325/pops_trend_analysis_py/tree/main/PY_MOE_KDE_AIC/utility) — 2群濃度データの統計解析・分布評価（`HV_MV_stat.py`）

タブ区切りテキスト（`HV_MV.txt`）から `HV` 群・`MV` 群の濃度データを読み込み、比較検定と分布モデルの評価を一括実行します。

* **主な出力**
* 再利用可能な `np.array([...])` 形式でのデータ出力


* 基本統計量、Shapiro-Wilk / Anderson-Darling / Levene 検定、歪度・尖度


* Welch の t 検定、Mann-Whitney U 検定、Brunner-Munzel 検定、効果量（Cohen's d / Cliff's Delta）


* 正規分布 vs 対数正規分布の AIC モデル比較


* ECDF 比較プロットおよび 2×3 総合プロット（Boxplot / Violin / Histogram / QQ Plot）




* **実行例**:
```bash
python HV_MV.py

```


詳細は `utility/` 内の `README_HV_MV_stat.md` を参照してください。



---

## 📥 共通の入力データ仕様（経年解析用）

`kde_mle/` および `PY_pops_moe_analysis_plus/` の `data/` フォルダーに配置する CSV には、以下の列が必要です。

| 列名 | 説明 |
| --- | --- |
| `substance` | 物質名

 |
| `year` | 観測年（整数）

 |
| `site_id` | サンプリング地点 ID

 |
| `concentration` | 測定濃度

 |
| `detection_limit` | 検出下限値

 |

* **ND（不検出）データの扱い**: `detection_limit / sqrt(2)` を代替値として用い、常用対数変換（`log10`）を行います。



---

## 🧩 必要環境・インストール

Python 3.8 以上を推奨します。全フォルダーの機能を動かす場合、以下のライブラリをインストールしてください。

```bash
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn emcee japanize-matplotlib

```

※ Windows 以外の環境で `utility/HV_MV_stat.py` を実行する場合は、スクリプト内のフォント指定（`Meiryo`）を環境に合わせて変更してください。

---

## 📄 ライセンス

リポジトリ全体のライセンス（MIT License）に従います。

```

```
