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
