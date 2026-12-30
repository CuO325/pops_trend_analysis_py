# Multi-Site Annual BreakPoint Analysis 結果の読み方ガイド

本ドキュメントは、**Multi-Site Annual BreakPoint Analysis (Shared Loader)** アプリで表示されるグラフ・統計指標・診断結果・出力CSVの**一般的な読み方**をまとめたガイドです。

> ※ 本ガイドでは特定のデータセットや物質に依存しない一般的な解釈基準を説明します。実際の環境基準・排出規制・測定条件などを踏まえて総合的に判断してください。

---

## 目次

1. [前処理・解析設定の確認](#1-前処理解析設定の確認)
2. [全体トレンド図（Multi-Site Annual Trend & 1-Break Fit）](#2-全体トレンド図multi-site-annual-trend--1-break-fit)
3. [地点別 BreakPoint 推定サマリー（OLS）](#3-地点別-breakpoint-推定サマリーols)
4. [階層ベイズ 1-Break モデルの結果](#4-階層ベイズ-1-break-モデルの結果)
   - 4.1 [線形モデルの全体傾き（`mu_beta1`）](#41-線形モデルの全体傾きmu_beta1)
   - 4.2 [変化点パラメータ（`μ_τ`・`σ_τ`）](#42-変化点パラメータμ_τσ_τ)
   - 4.3 [モデル比較（1-Break vs Linear / 共通τ vs 階層τ_i）](#43-モデル比較1-break-vs-linear--共通τ-vs-階層τ_i)
5. [MCMC 収束診断（信頼性チェック）](#5-mcmc-収束診断信頼性チェック)
6. [出力CSV・グラフの種類](#6-出力csvグラフの種類)
7. [結果を解釈する際の注意点・チェックリスト](#7-結果を解釈する際の注意点チェックリスト)

---

## 1. 前処理・解析設定の確認

結果を読む前に、サイドバーで選択した条件が解釈の前提になっていることを確認します。

| 設定項目 | 読み方のポイント |
|---|---|
| **対象物質** | 解析対象の化学物質・項目名です。物質ごとに検出下限や排出背景が異なります。 |
| **変換方法**（例: `log10`） | `log10` を選択した場合、グラフの縦軸や**傾き（slope）は対数スケール**になります。例えば log10 で傾きが -0.10 /年 の場合、1年あたり 10<sup>-0.10</sup> ≈ 0.794 （約 -20.6% /年）の減少を意味します。 |
| **同一年・同一地点の集約**（例: `median`） | 同一年に複数回測定がある場合、`median`（中央値）は外れ値の影響を抑えた代表値になります。 |
| **地点ごとの最低年数** | 指定した年数以上のデータがある地点のみが解析対象になります。年数が短い地点を含めると変化点推定が不安定になりやすくなります。 |
| **地点マスタCSV** | 未登録の地点IDがある場合、グラフ・表では元の `site_id` が表示されます。解析自体には影響しません。 |

---

## 2. 全体トレンド図（Multi-Site Annual Trend & 1-Break Fit）

横軸に年（Year）、縦軸に濃度（または変換後の濃度）をとり、解析対象となる全地点の時系列推移と 1-Break（1箇所の折れ曲がり点を持つ）フィット曲線を重ねて表示します。

- **全体的な方向性**：多くの地点が同じ時期に低下・上昇へ転じているか、ばらつきが大きいかを視覚的に把握します。
- **凡例の `(n=XX)`**：各地点の有効な観測年数を示します。年数が少ない地点は他の地点と比べて推定値の信頼性が低くなる点に注意します。
- **急激なスパイク・欠測**：特定の年だけ大きく上下している場合は、測定条件の変更や一時的なイベント、検出下限値付近のばらつきの可能性があります。

---

## 3. 地点別 BreakPoint 推定サマリー（OLS）

各地点のデータに対して個別に最小二乗法（OLS）で折れ線回帰（1-Break モデル）を当てはめた結果の一覧表です。

| 列名 | 意味 | 読み方のポイント |
|---|---|---|
| `site` | 地点名（または `site_id`） | 解析対象となった各地点です。 |
| `n_years` | 有効な年数 | 大きいほど安定した推定になります。 |
| `year_min` / `year_max` | 観測期間の開始年 / 終了年 | 地点間で期間がずれていないか確認します。 |
| `bp_year` | 推定された変化点（BreakPoint）の年 | 傾きが大きく変化したと推定された年です。**観測期間の端（開始直後・終了直前）に張り付いている場合**は、変化点が明確でない（単調傾向またはノイズ）可能性があります。 |
| `slope_before` | 変化点**前**の傾き | 正なら増加傾向、負なら減少傾向、0付近なら横ばいです。 |
| `slope_after` | 変化点**後**の傾き | `slope_before` と比較して、「減少が加速した」「減少が鈍化した」「増加から減少に転じた」などを読み取ります。 |

---

## 4. 階層ベイズ 1-Break モデルの結果

全地点の情報を統合し、**地点ごとのばらつきを許しながら全体の共通傾向と変化点を同時に推定する**モデルです。OLS（地点ごと独立）に比べて、データが少ない地点やノイズが大きい地点の推定が安定しやすい特徴があります。

> **Soft Hinge（収束安定化）**：変化点付近の折れ曲がりを滑らかに近似し、MCMCのサンプリングを安定させるためのオプションです。

### 4.1 線形モデルの全体傾き（`mu_beta1`）

変化点がない（直線トレンド）と仮定した場合の全地点平均の傾きです。

- **全体傾き `mean`**：1年あたりの平均変化率です（`log10` 変換時は対数スケール）。負なら全地点平均で減少傾向、正なら増加傾向を示します。
- **95% CI（95% 信用区間）**：真のパラメータが95%の確率で含まれる範囲です。**区間が 0 をまたいでいなければ**、統計的に明確な増減傾向があると言えます。
- **`P(傾き < 0)`**：全体の傾きが負（減少傾向）である事後確率です。例えば `95%` 以上や `99%` 以上であれば、非常に高い確信度で「減少傾向にある」と解釈できます。

### 4.2 変化点パラメータ（`μ_τ`・`σ_τ`）

| 指標 | 意味 | 読み方のポイント |
|---|---|---|
| **全体 `μ_τ` (年)** | 全地点を通じた平均的な変化点の年 | 「いつ頃に全体のトレンドが変化したか」の代表値です。 |
| **95% CI** | `μ_τ` の95%信用区間 | 幅が狭いほど、変化した時期がピンポイントに特定できています。幅が広い場合（数年〜10年以上など）は、変化が緩やかか、地点間で時期がばらついている可能性があります。 |
| **地点間 `σ_τ` (年)** | 各地点の変化点 `τ_i` のばらつき（標準偏差） | 小さいほど（例: 1年未満）**全地点がほぼ同じ時期に変化した**ことを示します。大きいほど、**地点によって変化した時期が異なる**ことを示します。 |

### 4.3 モデル比較（1-Break vs Linear / 共通τ vs 階層τ_i）

- **1-Break（変化点あり） vs Linear（変化点なし）**：`LOO` / `WAIC`（情報量規準）を用いて、予測精度を比較します。
  - 一般に **LOO（ELPD）が高い / WAIC が低い** モデルがデータによく適合しており、過学習も抑えられていると判断します。
  - 差が小さい場合（目安として標準誤差の数倍以内）は、「変化点がある」と強く主張できず、より単純な Linear（直線）モデルで十分に説明できる可能性があります。
- **共通 `τ` vs 階層 `τ_i`**：すべての地点で変化点が同じ年と仮定するモデル（共通 `τ`）と、地点ごとに異なる変化点を許すモデル（階層 `τ_i`）を比較します。`σ_τ` が小さい場合は共通 `τ` で十分なことがあります。

#### 補足：LOO / WAIC（情報量規準）とは？

ベイズモデルが「未知のデータに対してどれくらい良く予測できるか（予測精度）」を評価するための指標です。データへの当てはまりの良さだけでなく、モデルの複雑さ（過学習のしやすさ）にペナルティを課してバランスを取ります。

| 指標 | 正式名称・概要 | 良いモデルの基準 |
| --- | --- | --- |
| **LOO（ELPD-LOO）** | **Leave-One-Out Cross-Validation**（1つ抜き交差検証）。データを1点ずつ抜いて予測した際の対数予測密度（ELPD）を近似計算します。 | **値が大きい**（0に近い）ほど良い |
| **WAIC** | **Widely Applicable Information Criterion**（広く適用可能な情報量規準）。AICのベイズ版で、事後分布全体を使って予測誤差を推定します。 | **値が小さい**ほど良い |

**比較時のチェックポイント**
- **差の大きさ（ΔELPD / ΔWAIC）と標準誤差（SE）**：2つのモデルの差が、標準誤差（SE）の **2倍〜4倍以上** あれば「明確に予測精度が優れている」と判断しやすくなります。差がSEと同程度なら、統計的な差はほぼありません。
- **迷ったらシンプルなモデルを優先**：1-Break と Linear で明確な差がない場合は、過学習のリスクが低い **Linear（直線）モデル** を選ぶのが一般的です。
- **LOO と WAIC が食い違う場合**：一般に外れ値や影響力の強いデータ点（Pareto *k* が大きい点）に対しては **LOO（PSIS-LOO）** の診断が分かりやすいため、LOO を優先して確認することが推奨されます。

---

## 5. MCMC 収束診断（信頼性チェック）

階層ベイズモデルの推定結果（`μ_τ` や `CI` など）を信用してよいかを確認するための必須チェック項目です。**数値が基準を満たしていない場合は、推定値をそのまま解釈せず再実行（Warmup/Samplesを増やす等）を検討してください。**

| 診断指標 | 目安（良好な状態） | 悪化している場合の対処 |
|---|---|---|
| **Divergences** | **`0`** | 0より大きい場合、サンプリングが不安定です。Soft Hingeの有効化、Warmupの増加、モデル設定の見直しを検討します。 |
| **Max R-hat** | **`1.01` 以下**（少なくとも `1.05` 未満） | チェーン間で収束していません。WarmupやSamplesを増やして再実行します。 |
| **R-hat > 1.05 件数** | **`0`** | 1件以上ある場合、`パラメータ別 R-hat / ESS 詳細表` でどのパラメータが収束していないか確認します。 |
| **Min ESS (bulk)** | **`400` 以上**（Chains=2 の場合） | 有効サンプルサイズが不足しています。SamplesやChainsを増やすと95% CIの精度が上がります。 |

---

## 6. 出力CSV・グラフの種類

アプリからダウンロードできる主なデータです。論文・報告書作成や二次解析に利用できます。

- **OLSサマリーCSV / OLS折れ線図データCSV**：地点別OLS回帰の推定値テーブルと、描画用プロットデータです。
- **収束診断CSV**：パラメータごとの `R-hat` や `ESS` の詳細一覧です。
- **事後曲線CSV**：階層ベイズモデルで推定された各年の事後平均・信用区間の時系列データです。
- **観測値CSV**：前処理（変換・集約・最低年数フィルタ）後の解析用データです。
- **フォレスト図CSV**：各地点の変化点や傾きの推定値と信用区間を横並びで比較するフォレスト図用データです。
- **地点別サマリーCSV**：階層ベイズモデルにおける各地点の要約統計量です。

---

## 7. 結果を解釈する際の注意点・チェックリスト

結果を報告・活用する前に、以下の点を確認してください。

- [ ] **収束診断は問題ないか？**（Divergences = 0、Max R-hat が 1.01〜1.05 未満、Min ESS が十分か）
- [ ] **1-Break モデルは Linear モデルより明らかに優れているか？**（LOO / WAIC に十分な差があるか）
- [ ] **対数変換（`log10` など）のスケールを間違えていないか？**（傾きをそのまま「濃度/年」ではなく「比率/%変化/年」として解釈しているか）
- [ ] **OLS の `bp_year` が観測期間の端に張り付いていないか？**（端に近い場合、真の変化点ではない可能性が高い）
- [ ] **地点間の `n_years` や観測期間の違いを考慮しているか？**
- [ ] **統計的な変化点と、実際の物理的・社会的要因（法規制、排出源の変化、測定法の変更など）の整合性を確認したか？**


# Guide to Interpreting Multi-Site Annual BreakPoint Analysis Results

This document is a guide summarizing the **general interpretation** of the graphs, statistical metrics, diagnostic results, and output CSV files displayed in the **Multi-Site Annual BreakPoint Analysis (Shared Loader)** app.

> * This guide explains general interpretation criteria that are not dependent on specific datasets or substances. Please make a comprehensive judgment based on actual environmental standards, emission regulations, measurement conditions, and other factors.

---

## Table of Contents

1. [Verifying Preprocessing and Analysis Settings](#1-Verifying-Preprocessing-and-Analysis-Settings)
2. [Overall Trend Chart (Multi-Site Annual Trend & 1-Break Fit)](#2-Overall-Trend-Chart-multi-site-annual-trend--1-break-fit)
3. [Summary of Breakpoint Estimates by Site (OLS)](#3-Summary-of-Breakpoint-Estimates-by-Site-OLS)
4. [Results of the Hierarchical Bayesian 1-Break Model](#4-Results-of-the-Hierarchical-Bayesian-1-Break-Model)
   - 4.1 [Overall Slope of the Linear Model (`mu_beta1`)](#41-Overall-Slope-of-the-Linear-Model-mu_beta1)
   - 4.2 [Breakpoint Parameters (`μ_τ` and `σ_τ`)](#42-Breakpoint-Parameters-μ_τ-σ_τ)
   - 4.3 [Model Comparison (1-Break vs. Linear / Common τ vs. Hierarchical τ_i)](#43-Model-Comparison-1-Break-vs-Linear--Common-τ-vs-Hierarchical-τ_i)
5. [MCMC Convergence Diagnosis (Reliability Check)](#5-MCMC-Convergence-Diagnosis-Reliability-Check)
6. [Output CSV and Graph Types](#6-Output-CSV-and-Graph-Types)
7. [Points to Note and Checklist for Interpreting Results](#7-Points-to-Note-and-Checklist-for-Interpreting-Results)

---

## 1. Verifying Preprocessing and Analysis Settings

Before reviewing the results, verify that the conditions selected in the sidebar serve as the basis for interpretation.

| Setting Item | Key Points for Interpretation |
|---|---|
| **Target Substance** | The name of the chemical substance or parameter being analyzed. The limit of detection and emission background vary by substance. |
| **Conversion Method** (e.g., `log10`) | If `log10` is selected, the vertical axis and **slope of the graph will be on a logarithmic scale**. For example, if the slope is `-0.10/year` on a `log10` scale, this indicates a decrease of 10<sup>-0.10</sup> ≈0.794 (approximately **-20.6%/year**) per year. |
| **Aggregation for the Same Year and Same Location** (e.g., `median`) | If there are multiple measurements in the same year, the `median` serves as a representative value that minimizes the influence of outliers. |
| **Minimum Number of Years per Location** | Only locations with data covering at least the specified number of years will be included in the analysis. Including locations with fewer years can make the estimation of inflection points unstable. |
| **Site Master CSV** | If there are unregistered site IDs, the original `site_id` will be displayed in graphs and tables. This does not affect the analysis itself. |

---

## 2. Overall Trend Chart (Multi-Site Annual Trend & 1-Break Fit)

With year on the horizontal axis and concentration (or converted concentration) on the vertical axis, this chart overlays the time-series trends for all analyzed sites with a 1-Break fit curve (a curve with a single inflection point).

- **Overall Trend**: Visually assess whether most sites are shifting toward a decline or increase at the same time, or if there is significant variation.
- **Legend `(n=XX)`**: Indicates the number of valid observation years for each site. Note that estimates for sites with fewer years are less reliable compared to those with more.
- **Sudden Spikes or Missing Data**: If there are significant fluctuations in a specific year only, this may indicate changes in measurement conditions, temporary events, or variability near the detection limit.

---

## 3. BreakPoint Estimation Summary by Site (OLS)

This is a summary table of the results obtained by applying a line regression (1-Break model) using the ordinary least squares (OLS) method to the data for each site individually.

| Column Name | Meaning | Reading Tips |
|---|---|---|
| `site` | Site Name (or `site_id`) | The sites analyzed. |
| `n_years` | Number of Valid Years | A larger value indicates a more stable estimate. |
| `year_min` / `year_max` | Start Year / End Year of Observation Period | Check to ensure there are no discrepancies in the time periods between sites. |
| `bp_year` | Estimated Breakpoint Year | The year in which a significant change in slope is estimated to have occurred. **If the breakpoint is right at the edge of the observation period (immediately after the start or just before the end),** the breakpoint may not be clear (monotonic trend or noise). |
| `slope_before` | Slope **before** the breakpoint | A positive value indicates an increasing trend, a negative value indicates a decreasing trend, and a value near 0 indicates a flat trend. |
| `slope_after` | Slope **after** the breakpoint | Compared to `slope_before`, this allows us to interpret whether “the rate of decrease accelerated,” “the rate of decrease slowed,” or “the trend shifted from increasing to decreasing.” |

---

## 4. Results of the Hierarchical Bayesian 1-Break Model

This model integrates information from all locations to **simultaneously estimate the overall common trend and points of change while allowing for **variation among individual locations**. Compared to OLS (where locations are treated independently), it tends to produce more stable estimates for locations with limited data or high noise levels.

> **Soft Hinge (Convergence Stabilization)**: An option that smooths out kinks near change points to stabilize MCMC sampling.

### 4.1 Overall Slope of the Linear Model (`mu_beta1`)

This is the average slope across all locations, assuming there are no change points (a linear trend).

- **Overall Slope `mean`**: The average rate of change per year (on a logarithmic scale when using the `log10` transformation). A negative value indicates a decreasing trend on average across all locations, while a positive value indicates an increasing trend.
- **95% CI (95% Confidence Interval)**: The range within which the true parameter is contained with 95% probability. **If the interval does not cross 0**, it can be said that there is a statistically significant trend of increase or decrease.
- **`P(slope < 0)`**: The posterior probability that the overall slope is negative (decreasing trend). For example, if it is `95%` or higher, or `99%` or higher, it can be interpreted with a very high degree of confidence that there is a “decreasing trend.”

### 4.2 Change Point Parameters (`μ_τ`・`σ_τ`)

| Metric | Meaning | Key Points for Interpretation |
|---|---|---|
| **Overall `μ_τ` (years)** | The average year of the change point across all locations | This is a representative value indicating “around when the overall trend changed.” |
| **95% CI** | 95% confidence interval for `μ_τ` | The narrower the interval, the more precisely the timing of the change can be pinpointed. If the interval is wide (e.g., several years to over 10 years), the change may be gradual, or the timing may vary among sites. |
| **Inter-site `σ_τ` (years)** | Variance (standard deviation) of the breakpoints `τ_i` at each site | A smaller value (e.g., less than 1 year) indicates that **all sites changed at roughly the same time**. A larger value indicates that **the timing of the change varies by site**. |

### 4.3 Model Comparison (1-Break vs. Linear / Common τ vs. Hierarchical τ_i)

- **1-Break (with breakpoints) vs. Linear (without breakpoints)**: We compare prediction accuracy using `LOO` / `WAIC` (information criteria).
  - Generally, models with **high LOO (ELPD) / low WAIC** are considered to fit the data well and to have reduced overfitting.
  - If the difference is small (as a guideline, within a few times the standard error), we cannot strongly assert that “there is a breakpoint,” and the data may be sufficiently explained by the simpler Linear (straight-line) model.
- **Common `τ` vs. Hierarchical `τ_i`**: We compare a model that assumes the point of change is the same year for all locations (common `τ`) with a model that allows for different points of change at each location (hierarchical `τ_i`). If `σ_τ` is small, the common `τ` model may be sufficient.

---

## 5. MCMC Convergence Diagnosis (Reliability Check)

These are essential checks to confirm whether the estimation results of hierarchical Bayesian models (such as `μ_τ` and `CI`) can be trusted. **If the values do not meet the criteria, do not interpret the estimates as is; instead, consider rerunning the analysis (e.g., by increasing the warmup or the number of samples).**

| Diagnostic Metric | Guideline (Good Condition) | Action if Deteriorating |
|---|---|---|
| **Divergences** | **`0`** | If greater than 0, sampling is unstable. Consider enabling Soft Hinge, increasing the warmup, or reviewing the model settings. |
| **Max R-hat** | **`1.01` or less** (at least less than `1.05`) | Convergence is not achieved across chains. Re-run the simulation with increased Warmup or Samples. |
| **Number of R-hat > 1.05** | **`0`** | If there is one or more instances, check the `Detailed Table of R-hat / ESS by Parameter` to see which parameters have not converged. |
| **Min ESS (bulk)** | **`400` or more** (when Chains=2) | The effective sample size is insufficient. Increasing Samples or Chains will improve the accuracy of the 95% CI. |

---

## 6. Types of Output CSV Files and Graphs

These are the main data sets available for download from the app. They can be used for writing papers and reports, as well as for secondary analysis.

- **OLS Summary CSV / OLS Line Chart Data CSV**: A table of OLS regression estimates by location and plot data for graphing.
- **Convergence Diagnosis CSV**: A detailed list of `R-hat` and `ESS` values for each parameter.
- **Posterior Curve CSV**: Time-series data of posterior means and confidence intervals for each year, estimated using a hierarchical Bayesian model.
- **Observation CSV**: Data prepared for analysis after preprocessing (transformation, aggregation, and minimum-year filter).
- **Forest Plot CSV**: Data for forest plots that allow side-by-side comparison of estimated inflection points and slopes at each location, along with their confidence intervals.
- **Location-Specific Summary CSV**: Summary statistics for each location in the hierarchical Bayesian model.

---

## 7. Points to Note and Checklist for Interpreting Results

Please verify the following points before reporting or utilizing the results.

- [ ] **Is the convergence diagnosis satisfactory?** (Divergences = 0, Max R-hat between 1.01 and less than 1.05, and Min ESS sufficient)
- [ ] **Is the 1-Break model clearly superior to the Linear model?** (Is there a sufficient difference in LOO and WAIC?)
- [ ] **Did you use the correct scale for the logarithmic transformation (e.g., `log10`)?** (Are you interpreting the slope as a “ratio/percentage change per year” rather than “concentration per year”?)
- [ ] **Is the OLS `bp_year` value too close to the end of the observation period?** (If it is close to the end, it is highly likely that it is not a true inflection point.)
- [ ] **Have you accounted for differences in `n_years` and observation periods between sites?**
- [ ] **Have you verified the consistency between the statistically identified change points and actual physical and social factors (such as regulations, changes in emission sources, or changes in measurement methods)?**


