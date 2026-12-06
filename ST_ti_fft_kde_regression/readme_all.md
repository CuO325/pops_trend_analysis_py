
---

# 📊 ベイズ傾向分析 Web GUI アプリ

> **環境モニタリングデータ（検出・不検出）に向けた、OLS / MLE / FFT-KDE ベイズ回帰 & 熱力学積分（TI）統合解析ツール**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

化学物質などの環境モニタリングデータ（濃度・不検出データ含む）に対し、最小二乗法 (OLS)、最大尤度推定 (MLE)、および FFT-KDE ベイズ推定を用いた傾向分析をブラウザ上で行える Streamlit アプリケーションです。

<img width="1193" height="708" alt="image" src="https://github.com/user-attachments/assets/7aa7503e-67e0-4b0c-934b-036d8b455891" />

---

## 🌟 主な機能

* 🧹 **データ前処理・不検出対応**
  * データ内の記号表記（`tr()`, `nd`, `---` など）を自動検出して数値クレンジング。
  * 不検出（ND）データは検出限界値（DL）に基づき **$DL / 2$** で自動置換後、対数変換（ $\log_{10}$ ）を実施。
* 📈 **複数の回帰・推論手法**
  * **OLS（普通最小二乗法）**: 直感的な基本トレンドの把握。
  * **MLE + AIC**: 環境省の標準手法等に基づく最大尤度推定とモデル比較。
  * **FFT-KDE ベイズ推定（MCMC）**: 高速フーリエ変換と核密度推定を活用した高速ベイズ推論と信頼・信用区間の算出。
  * **熱力学積分 (TI: Thermodynamic Integration)**: 周辺尤度（モデル証拠）の算出による客観的なモデル選択。
* 📝 **可視化と自動レポート生成**
  * 解析結果をひとまとめにした **HTML レポート** を自動生成。
  * 傾き（ $a$ ）や切片（ $b$ ）の後験分布（ヒストグラム、Corner plot、Joint posterior plot）を描画・保存可能。

---

## 🚀 起動方法

### 1. 依存ライブラリのインストール
事前に以下のパッケージをインストールしてください。

```bash
pip install streamlit numpy pandas matplotlib seaborn corner

```

### 2. アプリの起動

ターミナルで対象ディレクトリに移動し、以下のコマンドを実行します。

```bash
streamlit run ST_MOE_Bayesian3.py

```

### 3. ブラウザでアクセス

自動的にブラウザが開かない場合は、指定されたローカルURL（例: `http://localhost:8501`）へアクセスしてください。

## 解析フロー

📁 Data Entry (sidebar)

    ↓
    
📁 Data Preview (tab1)

    ↓
    
📊 Distribution & Comparison (tab4)

    ↓
    
変換方法決定 (sidebar)

    ↓
    
📊 Run Analysis (tab2)

    ↓
    
📈 Plot (tab3)

    ↓
    
HTML Report

# Tab 1: 📁 Data Preview 説明書 (`readme_tab1.md`)

## 1. 概要
**📁 Data Preview** タブは、左サイドバーからアップロードした CSV ファイルが正しく読み込まれ、意図通りに数値化・列生成されているかを確認するためのデータ検証画面です。

---

## 2. 操作手順
1. 左サイドバーの **📁 Data Entry** から CSV ファイルを選択します。
2. メイン画面の **📁 Data Preview** タブを開きます（初期表示タブです）。
3. ファイル名・対象物質一覧・列名・行数・先頭データ・欠損値数を一通り確認したうえで、**Distribution & Comparison** タブまたは **📊 Run Analysis** タブへ進みます。

---

## 3. 表示項目の詳細

| 表示項目 | 内容・確認ポイント |
| :--- | :--- |
| **File name** | 拡張子を除いたデータセット名（出力レポートや JSON ファイル名の接頭辞として使用されます）。 |
| **Target Substances** | CSV の `substance` 列から抽出されたユニークな解析対象物質（またはサンプラー区分）のリスト。 |
| **Column Names** | 前処理後に保持されている全列名。必須列（`year`, `substance`, `concentration`, `detection_limit`, `concentration_sub` 等）が揃っているかを確認します。 |
| **Number of lines** | 欠損除去後に有効となった総レコード（行）数。 |
| **Preview Table** | データフレームの先頭 5 行プレビュー。`concentration` と `concentration_sub`（ND に対して `detection_limit / 2` が代入されているか）の変換結果を目視確認できます。 |
| **Missing Values** | 各列ごとの欠損値（`NaN`）件数。解析対象列に予期しない欠損が残っていないかを確認します。 |

# Tab 2: 📊 Run Analysis 説明書 (`readme_tab2.md`)

## 1. 概要
**📊 Run Analysis** タブは、読み込んだ各物質データに対して経年変化（トレンド）解析を実行し、数値結果（JSON）や統合解析レポート（HTML）を出力するメイン解析画面です。

各物質について有効データ数が **24件以上** かつユニークな濃度値が **3種類以上** ある場合に解析が実行されます（条件を満たさない場合は自動スキップされます）。

---

## 2. 上部コントロール
* **Reset session ボタン**：セッション内に保存されている過去の解析結果（`ols_results`, `mle_results`, `bayes_results`, `ti_results`）をすべてクリアして初期状態に戻します。変換方式や MCMC 設定を大きく変えてやり直す際に使用します。

---

## 3. 解析セクションの構成と使い方

### Section 1: 全物質 — 個別手法の実行（JSON保存 / HTMLなし）
3つのボタンから特定の手法だけを選択し、全物質に対して順番に実行します。結果は画面に表示されるとともに、`outputs/results/<safe_f_substance>_<method>.json` に保存されます。

* **📊 OLS (最小二乗法)**：`run_ols_analysis` を実行し、傾き・切片・ $p$ 値・ $R^2$ 等を算出します。
* **📈 MLE + AIC**：環境省（MOE）方式に基づく打ち切り考慮型最尤推定（`run_mle_and_aic`）と AIC を算出します。
* **🧬 FFT-KDE Bayesian**：カーネル密度推定によるノンパラメトリック残差尤度と打ち切り積分を用いたベイズ MCMC 推定（`run_fft_bayes`）を実行します（JSON には `samples` 配列を除いた軽量版を保存し、メモリ上の `st.session_state["bayes_results"]` には全サンプルを保持します）。

---

### Section 2: 全物質 — 全手法の一括解析 & HTMLレポート生成
* **🚀 全手法を一括実行 ＋ HTMLレポート保存** ボタンを押すと、全物質について **OLS → MLE → FFT-KDE ベイズ** を連続実行します。
* 同時に回帰比較プロット（`outputs/plots_regression/<safe_f_substance>_regression_<timestamp>.png`）と HTML レポート（`outputs/<safe_f_substance>_report_<timestamp>.html`）を自動生成し、画面内の埋め込みビューアに即座にプレビュー表示します。

---

### Section 3: 個別物質 — Thermodynamic Integral (TI) & 全手法の一括解析 & HTMLレポート生成
モデル比較（周辺尤度・ベイズファクター評価）のための **Thermodynamic Integral (TI)** を含むフル解析を実行します。

1. **Select the chemical to run thermodynamic integral (TI)** で対象物質（または `All`）を選択します。
2. **TIを含めた全行程（ OLS, MLE, Bayesian and TI ）の実行 ＋ HTMLレポート保存** をクリックします。
3. 実行中はプログレスバーと各 $beta$ ステップの進捗テーブルが表示され、完了後に `outputs/<file_name>_<substance>_loo_<mode_loo>_<beta_schedule>_report_<timestamp>.html` が保存されます。

> **運用上の注意**： $\hat{R}$（R-hat）の不収束、 $E[\log L]$ の対数爆発、 $Var[\log L]$ の極端な巨大化が見られる場合は、無理に計算時間を延ばさず、AIC や Section 2 の Bayesian MCMC 単体の結果を参照してください。

---

### Section 4: 個別物質 — HTMLレポートの生成（再生成）
* Section 1 などで既に計算済みの結果（`ols_results` / `mle_results` / `bayes_results` / `ti_results`）を組み合わせて、計算を再実行せずに HTML レポート（`outputs/<safe_f_substance>_after_report_<timestamp>.html`）のみを出力・ブラウザ表示します。

# Tab 3: 📈 Plot 説明書 (`readme_tab3.md`)

## 1. 概要
**📈 Plot** タブは、**📊 Run Analysis** タブで **FFT-KDE Bayesian**（または一括実行・TI実行）を完了した物質について、事後分布の詳細な診断プロットおよび各解析手法（OLS / MLE / Bayes）の回帰直線比較図を確認・ダウンロードするための可視化画面です。

---

## 2. 操作手順
1. 先に **📊 Run Analysis** タブで FFT-KDE ベイズ解析を実行します（未実行の場合は案内メッセージが表示されます）。
2. **📈 Plot** タブを開き、**Select substance tab3** のドロップダウンから確認したい物質を選択します。
3. 画面上部にその解析実行時に使用された **Bayes settings (`config`)** が表示され、続けて 4 種類のプロットが描画されます。
4. 各グラフ下の **Download ... Plot (PNG)** ボタンから、高解像度 PNG 画像として個別に保存できます。

---

## 3. 出力プロットの詳細

### 1. Corner Plot（パラメータの周辺・同時事後分布）
* `corner` ライブラリにより、傾き $a$（slope）と切片 $b$（intercept）の 1 次元ヒストグラム（分位点付き）および 2 次元等高線・散布図を一覧表示します。パラメータ間の相関や多峰性の有無を確認できます。

### 2. Posterior of slope a（傾き $a$ の事後分布ヒストグラム）
* トレンドの増減速度を表す傾き $a$ の事後サンプル分布を表示します。
* **赤破線**：事後平均（`a_mean`）
* **緑点線**：95% 信用区間（`2.5%` 〜 `97.5%`）
* 95% 信用区間が `0` をまたいでいるか（減少・増加トレンドの確実性）を視覚的に判断できます。

### 3. Joint posterior (a vs b)（傾き $a$ と切片 $b$ の同時事後分布）
* MCMC サンプルの散布図に 2 次元カーネル密度推定（KDE 等高線）と事後平均点（赤点）を重ねて表示します。

### 4. Regression Fits Comparison（回帰直線比較プロット）
* `plot_regression_results2` により、実測値・検出下限（ND）プロット上に **OLS**、**MLE**、**FFT-KDE Bayes** の回帰直線と信頼区間／信用区間を重ねて描画します。
* 縦軸ラベルはサイドバーで選択した変換モード（`log10(Concentration)` / `Concentration (Raw / Sub)` / `sqrt(Concentration)`）に応じて自動的に切り替わります。

# Tab 4: Distribution & Comparisonタブ 説明書 (`readme_tab4.md`)

## 1. 概要
**Distribution & Comparison** タブは、CSVから読み込んだデータ（代替値適用後の実測スケール：`concentration_sub`）の分布特性と群間差を統計的に診断するための機能です。

トレンド解析（OLS・MLE・FFT-KDEベイズ推定・TI）を実行する前に、対象データ（例えば、 HV サンプラーと MV サンプラーなど採取法・条件が異なる系列）が**正規分布**と**対数正規分布**のどちらに適合するかを判定し、サイドバーの変換設定（`log10` / `none` / `sqrt`）を適切に選択するための根拠を提供します。

---

## 2. 操作手順
1. 左サイドバーの **📁 Data Entry** から CSV ファイルをアップロードします。
2. メイン画面上部の **Distribution & Comparison (HV/MV)** タブを開きます。
3. **「評価する物質（サンプラー区分）を選択」** のマルチセレクトボックスから、診断したい物質（例：`PFOS_MV`, `PFOS_HV`）を選択します。
   * **1つ選択した場合**：その物質の「1. 基本統計量」「2. 正規性検定・AICモデル比較」「4. 分布プロット」「5. QQプロット・ECDF比較」が表示されます。
   * **2つ以上選択した場合**：上記に加えて、2群間の差や等分散性を評価する **「3. Two-Group Comparison（2群間比較）」** が自動的に表示されます（3つ以上選択した場合は、比較する Group 1 / Group 2 をドロップダウンで指定できます）。
4. 診断結果（特に `Better_Fit` の推奨変換）を確認したうえで、左サイドバーの **Default value transformation** または **物質ごとの変換方法を指定** で `log10` / `none` を設定し、**📊 Run Analysis** タブへ進みます。

---

## 3. 出力セクションの詳細と指標の読み方

### 1. Descriptive Statistics（基本統計量）
選択した各物質・サンプラー区分について、実測スケール（`concentration_sub`）の基本要約統計量を一覧表示します。

| 指標 | 説明 |
| :--- | :--- |
| **Substance** | 物質名・サンプラー区分名 |
| **N** | 有効データ件数 |
| **Mean** | 算術平均値 |
| **SD** | 標本標準偏差（不偏標準偏差, `ddof=1`） |
| **Median** | 中央値（50パーセンタイル） |
| **Min / Max** | 最小値および最大値 |

---

### 2. Normality Tests & Distribution Model Comparison (AIC)
元の実測スケール（Raw）と対数変換スケール（Log）のどちらが正規分布に近いかを、歪度・尖度・正規性検定・情報量規準（AIC）で多角的に評価します。

| 指標 | 説明・判断基準 |
| :--- | :--- |
| **Skewness（歪度）** | 分布の非対称性。`0` に近いほど左右対称。正の値が大きい場合は右に裾が長い（対数正規的）。 |
| **Kurtosis（尖度）** | 正規分布を基準（`0`）とした尖り具合・裾の重さ（Fisher定義）。 |
| **Shapiro_W / Shapiro_p** | 原スケールデータに対する Shapiro-Wilk 検定の統計量 $W$ と $p$ 値。$p < 0.05$ の場合、原スケールでの正規性は棄却されます。 |
| **AD_A2 / AD_crit_5%** | Anderson-Darling 正規性検定の統計量 $A^2$ と有意水準 5% の臨界値。`AD_A2 > AD_crit_5%` の場合、正規分布からの逸脱が示唆されます。 |
| **Log_Shapiro_W / Log_Shapiro_p** | 正の値（ $> 0$）を自然対数変換したデータに対する Shapiro-Wilk 検定。これが $p \ge 0.05$ で $W$ が `1` に近ければ、対数正規分布によく適合しています。 |
| **AIC_Normal / AIC_Lognormal** | 正の値データに対して正規分布モデルと対数正規分布モデルを最尤推定で当てはめた際の赤池情報量規準（AIC）。値が小さい方が当てはまりが良好です。 |
| **Delta_AIC** | `|AIC_Normal - AIC_Lognormal|`。一般に `2` 以上で明確な差、`10` 以上で非常に強い支持とみなされます。 |
| **Better_Fit** | AIC比較に基づく推奨変換モードの自動判定（`Normal (none推奨)` または `Lognormal (log10推奨)`）。 |

---

### 3. Two-Group Comparison（2群間の差・等分散性・効果量）
2つ以上の物質・サンプラー区分を選択した際に表示され、両群のばらつきと代表値の差をパラメトリック・ノンパラメトリックの両面から検定します。

| 検定・指標 | 目的・読み方 |
| :--- | :--- |
| **Levene Test（等分散性）** | 中央値基準の Levene 検定。 $p < 0.05$ なら2群の分散（ばらつき）が異なると判断します。 |
| **Welch's t-test（平均差）** | 等分散性を仮定しない2標本 $t$ 検定。両群の平均値に有意差があるかを評価します。 |
| **Mann-Whitney U（中央値/順位）** | 分布の正規性を仮定しないノンパラメトリック検定。順位・代表値の位置の差を評価します。 |
| **Brunner-Munzel Test** | 等分散性も正規性も仮定しない頑健な確率的優越性検定。分布形が異なる2群（正規 vs 対数正規）の比較でも信頼性が高い指標です。 |
| **Cohen's d** | 標準化平均差（効果量）。目安として `0.2`（小）、`0.5`（中）、`0.8` 以上（大）で群間差の大きさを表します。 |
| **Cliff's Delta** | ノンパラメトリックな効果量（`-1` 〜 `+1`）。Group 1 の値が Group 2 より大きい確率から小さい確率を引いた値で、外れ値や歪んだ分布の影響を受けません。 |

---

### 4. Distribution Overview Plots（分布の全体比較プロット）
選択した全群を並べて視覚的に比較する 3 種類のグラフを出力します。

* **Boxplot（箱ひげ図）**：中央値、四分位範囲（IQR）、外れ値（〇）の位置を比較します。右裾が長い対数正規データでは上側に、底上げされたデータに低濃度サンプルが混在する場合は下側に外れ値が現れやすくなります。
* **Violin Plot（バイオリンプロット）**：カーネル密度推定による分布の形状（単峰性・二峰性・裾の広がり）と平均値を表示します。
* **Histogram（ヒストグラム）**：度数分布を重ね合わせて表示し、両群の重なり具合や水準のズレを確認します。

---

### 5. QQ Plots (Raw vs Log) & ECDF Comparison（物質別の適合度詳細プロット）
選択した物質ごとに 3 枚の診断プロットを生成します。

1. **QQ Plot (Raw)**：原スケールデータを正規分布の理論分位点とプロットします。点が赤い直線上に並べば正規分布に適合しています。
2. **QQ Plot (log10)**：常用対数変換（`log10`）後のデータを正規分布の理論分位点とプロットします。点が赤い直線上に並べば対数正規分布に適合しています。
3. **ECDF Comparison**：経験累積分布関数（Empirical CDF, 黒実線）に、推定された正規分布 CDF（赤破線）と対数正規分布 CDF（青点線）を重ねて表示し、分布全体（特に裾部分）の適合度を確認します。

---

## 4. トレンド解析への反映例（HV / MV の使い分け）
* **HV サンプラー（例：`PFOS_HV`）**：右に裾を引く分布となり `Log_Shapiro_p` が高く `Better_Fit` が `Lognormal (log10推奨)` となる場合は、サイドバーで **`log10`** を選択します。
* **MV サンプラー（例：`PFOS_MV`）**：左右対称に近く `Better_Fit` が `Normal (none推奨)` となる場合は、対数変換すると逆に左へ強く歪むため、サイドバーで **`none`**（無変換）を選択してトレンド解析を実行します。

