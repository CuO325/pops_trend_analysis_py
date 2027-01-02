# Multi-Site Annual BreakPoint Analysis

多地点の年次濃度データを対象に、**濃度推移の変化点（BreakPoint）**を探索・推定する Streamlit アプリケーションです。地点別の最小二乗法による探索に加え、NumPyro を用いた階層ベイズモデルと、全地点で変化点を共有するモデルの比較を行います。

> **開発状況**：解析用プロトタイプです。推定結果の利用前に、入力データ、MCMC 診断、モデル適合性を確認してください。
<img width="941" height="443" alt="image" src="https://github.com/user-attachments/assets/0f7247df-b975-4193-9c7d-2ba11767edaa" />

## 主な機能

- **多地点・複数物質の CSV 読み込み**：物質・地点を選択して解析
- **年次集計**：地点・年ごとの中央値（`median`）、算術平均（`mean`）、幾何平均（`geomean`）
- **濃度変換**：`log10`、変換なし（`none`）、平方根（`sqrt`）
- **地点別 1-Break 推定**：最小二乗グリッド探索による変化点と前後の傾きの推定
- **階層ベイズ 1-Break モデル**：地点別変化点と地点間の共通傾向を推定
- **モデル比較**：全地点共通変化点モデルと地点別階層変化点モデルを PSIS-LOO / WAIC で比較
- **診断・可視化**：R-hat、ESS、divergences、Pareto k、事後曲線、変化点フォレストプロット
- **CSV エクスポート**：推定結果、曲線、観測値、モデル比較・診断情報

## 必要環境

Python 3.10 以降を想定しています（実行確認済みバージョンを示すものではありません）。

```bash
pip install numpy pandas streamlit matplotlib jax numpyro arviz
```

日本語フォントは、Meiryo、Yu Gothic、Hiragino、IPA、Noto などのインストール済みフォントから選択します。利用可能なフォントがない場合は、日本語表示が崩れることがあります。

## 起動方法

本ファイルと同じディレクトリで次を実行します。

```bash
streamlit run st_site_break_point2.py
```

レファクトリング版は次の方法で実行できますが、テスト中です。

```bash
streamlit run st_year2.py
```

起動後、サイドバーから解析用 CSV をアップロードしてください。

## 入力 CSV

基本的な列構成は次のとおりです。

```csv
substance,site,year,concentration,detection_limit
Compound_A,Site_01,2015,2.4,0.1
Compound_A,Site_01,2016,1.9,0.1
Compound_A,Site_02,2015,3.1,0.2
Compound_A,Site_02,2016,2.8,0.2
```

| 列名 | 説明 |
| --- | --- |
| `substance` | 物質名（必須） |
| `site` | 地点識別子。`station`、`location`、`地点` も認識。省略時は `SingleSite` |
| `year` | 観測年。年次解析に必要 |
| `concentration` | 濃度（必須） |
| `detection_limit` | 検出下限値（任意） |

CSV は UTF-8（BOM あり・なし）または CP932 に対応しています。上記の数値は**入力形式を説明するための架空例**です。

### 検出下限値以下の処理

`detection_limit` が存在し、`concentration <= detection_limit` の行について、解析用濃度 `concentration_sub` を **検出下限値の 1/2** に置換します。`nd` という文字列は読み込み時に `0` に変換されます。検出下限値が欠損している場合、この置換は行われません。

この処理は簡便な代入法であり、打切りデータを明示的にモデル化する方法ではありません。検出下限値の変化や非検出割合が大きいデータでは、変化点・傾きの推定に影響し得ます。

### 地点マスタ CSV（任意）

```csv
site_id,site_name,water_area
Site_01,Station A,Area X
Site_02,Station B,Area Y
```

地点 ID に地点名・水域名を対応付けるための入力です。地点表示形式を選択できます。なお、現行コードでは地点メタデータの結合と解析データの生成順序に注意が必要で、全グラフに表示名が反映されるとは限りません。

## 解析方法

### 1. 地点別最小二乗 1-Break モデル

各地点について、候補変化年を観測年から選び、残差平方和（RSS）が最小となる折れ線回帰を探索します。

$$
y_t = \alpha + \beta_1 t + \Delta\beta\max(0,t-\tau)+\varepsilon_t
$$

- $\tau$：変化点
- $\beta_1$：変化点以前の傾き
- $\beta_1+\Delta\beta$：変化点以後の傾き

候補点の両側には最低 3 観測年を確保します。ここで得られる変化点は **RSS に基づく点推定**であり、信頼区間は計算しません。

### 2. 階層ベイズ 1-Break モデル

地点 $i$ の年次観測値を、地点別の切片・傾き・変化点を持つ折れ線として表します。

$$
y_{it}\sim\mathcal{N}(\mu_{it},\sigma_y),\qquad
\mu_{it}=\alpha_i+\beta_{1i}t+\Delta\beta_i\max(0,t-\tau_i)
$$

地点別パラメータには階層事前分布を設定し、地点間で情報を部分的に共有します。変化点は全体平均 $\mu_\tau$ と地点間ばらつき $\sigma_\tau$ を介して推定されます。実装では変化点を解析期間の内側に制限し、範囲外の値を `clip` しています。

**Soft Hinge** を有効にすると、折れ線の折れ目を滑らかな関数に置き換えてサンプリングします。これは厳密な折れ線モデルとは異なる近似です。

### 3. 全地点共通変化点モデルとの比較

- **`shared_tau`**：変化点 $\tau$ を全地点で共有し、切片・傾きは地点別
- **`hierarchical_tau_i`**：地点ごとの変化点 $\tau_i$ を階層的に推定

両モデルを同じデータに当てはめ、ArviZ の **PSIS-LOO** と **WAIC** で比較します。実装では `deviance` スケールを指定しており、比較指標が小さいモデルを優先します。ただし、差の不確実性と診断結果を合わせて判断する必要があります。

## 操作手順

1. CSV をアップロードする。
2. 対象物質、濃度変換、年次集計方法、地点ごとの最低年数を設定する。
3. 対象地点を選び、地点別最小二乗フィットを確認する。
4. 必要に応じて Warmup、Samples、Chains、Soft Hinge を設定し、**「階層ベイズを実行」**を押す。
5. 変化点の事後推定、傾き、収束診断、事後曲線、フォレストプロットを確認する。
6. **「共通τ vs 階層τ_i を比較」**でモデル比較を行う。
7. 必要な結果を CSV で保存する。

## 主な出力

| 出力 | 内容 |
| --- | --- |
| `ols_summary_*.csv` | 地点別変化点、前後の傾き、RSS |
| `ols_curve_*.csv` | 最小二乗フィット曲線 |
| `mcmc_convergence_*.csv` | パラメータ別 R-hat / ESS |
| `bayes_curves_*.csv` | 地点別事後平均曲線と 2.5%・97.5% 分位点 |
| `obs_annual_*.csv` | 年次集計した観測値 |
| `bayes_forest_*.csv` | 地点別変化点と全体変化点の要約 |
| `bayes_site_summary_*.csv` | 地点別変化点、傾き、事後確率 |
| `compare_loo_*.csv` | PSIS-LOO モデル比較 |
| `compare_waic_*.csv` | WAIC モデル比較 |
| `pareto_k_*.csv` | 観測点別 Pareto k |

CSV は UTF-8 BOM 付きで出力されます。ファイル名の `*` は対象物質名・変換方法などに置き換わります。

## 結果の解釈と注意事項

- **変化点は統計的な推定値**です。外部要因による因果的な変化を直接証明するものではありません。
- 事後分布の 2.5%・97.5% 分位点は **95%信用区間（credible interval）**として解釈します。アプリ画面では一部を `95% CI` と表示しています。
- **Chains = 1** の場合、チェーン間 R-hat は計算できません。収束評価には複数チェーンの実行を推奨します。
- divergences、R-hat、ESS、Pareto k の警告を確認し、問題がある場合はモデル比較の結論を保留してください。
- Pareto k が大きい観測点がある場合、PSIS-LOO の近似精度に注意が必要です。
- `log10` 変換ではゼロ以下、`sqrt` 変換では負の値が解析対象から除外されます。幾何平均集計では正の濃度のみ使用します。
- 年次集計によって年内変動は縮約されます。また、異なる地点で測定期間・欠測状況が異なる場合、推定の比較可能性を検討してください。
- **Soft Hinge 使用時の注意**：現行の事後曲線生成関数は通常の `max(0, t-τ)` を使用しており、Soft Hinge を有効にした推定モデルと曲線表示が完全には一致しません。

## substanceと siteの入れ替え

地点別の解析への応用

<img width="680" height="400" alt="image" src="https://github.com/user-attachments/assets/a10f7fef-f183-48f2-8c8a-136f0f3e596f" />


## 実装上の確認事項

現行ソースには、通常の Streamlit 画面から直接呼ばれていない `fit_hierarchical_breakpoint()` 内で、`samples`、`data_panel`、`global_summary`、`site_rows`、`divergences` を定義する前に `st.session_state` に格納する箇所があります。このヘルパー関数を再利用する場合は修正が必要です。

本 README は**添付ソースの静的確認**に基づき作成しています。全環境での実行試験や推定値の数値検証を完了したことを意味しません。

## 使用ライブラリ

- [Streamlit](https://streamlit.io/)
- [NumPy](https://numpy.org/)、[pandas](https://pandas.pydata.org/)
- [Matplotlib](https://matplotlib.org/)
- [JAX](https://docs.jax.dev/)、[NumPyro](https://num.pyro.ai/)
- [ArviZ](https://python.arviz.org/)

## ライセンス

ライセンスはMITです。
