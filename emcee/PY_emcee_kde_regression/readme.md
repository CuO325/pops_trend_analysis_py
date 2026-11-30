

---

![plot](examples/総PCB_PCBwater_regression.png)

# 残差KDE（カーネル密度推定）を活用した環境省法 + MCMC ベイズ推論 (`emcee`)【参照実装】

## 概要・位置づけ
本モジュール（`pops_trend_analysis_v1.1a.py`）は、環境モニタリングデータのトレンド解析において、残差分布にノンパラメトリックな KDE（カーネル密度推定）を適用した **MCMC ベイズ推論（`emcee`）の参照実装（Reference Implementation）** です。

対数線形回帰（最尤推定法: MLE）に加え、KDE 尤度を用いたベイズ推論、二項回帰モデル（GLM）、期間分割ブートストラップ法による比較分析に対応しています。

> **⚠️ 実行時間と使い分けについて**
> 本スクリプトは近似を使わずに厳密なカーネル密度評価と MCMC サンプリングを行うため、**1物質あたり数十分の計算時間**を要します。
> * **アルゴリズムの検証・少数の特定物質の精緻な解析** → **本モジュール（`emcee` 参照実装版）**
> * **大量物質の一括スクリーニング・高速処理** → **FFT-KDE 版（`PY_ti_fft_kde_regression`）**

---

## 実装上の特徴（なぜこの構成にしているか）
本スクリプトでは、計算の厳密性と実装のシンプルさを重視し、以下の設計を採用しています。

1. **近似なしの厳密な KDE 評価（`scipy.stats.gaussian_kde`）**
   * `KDEpy` などの FFT（高速フーリエ変換）ベースのグリッド補間は使用せず、標準的なガウシアン KDE による直接計算を行っています。グリッド幅による離散化誤差や外挿の影響を受けないため、ベンチマークや精度検証の基準（リファレンス）として機能します。
2. **KDE 形状の事前固定（`fixed_kde`）**
   * MCMC の各ステップで KDE を再構築するのではなく、最初に MLE（最尤推定）の残差から一度だけ `gaussian_kde` を生成し、尤度評価（`kde_log_likelihood_from_residuals`）で使い回すことで計算負荷を抑えています。
3. **信用区間に基づく自動早期停止（Auto-Stop）**
   * 一定ステップ（`chunk`）ごとに傾き $a$ の 95% 信用区間の幅と符号（正負）を判定し、トレンドの有無が統計的に確定した時点でサンプリングを自動終了します（`run_bayes_kde_auto_stop`）。
4. **多角的な比較手法の同時実行**
   * **最尤推定（MLE）**: 残差 KDE に基づく AIC 比較
   * **二項回帰モデル（Binomial GLM）**: 検出限界（DL）以下の不検出率の推移評価
   * **期間分割ブートストラップ検定**: 前期・後期の平均値差に対する 95% 信頼区間の算出

---

## 動作環境・依存ライブラリ
Python 3.8 以上推奨。

```bash
pip install numpy pandas matplotlib scipy scikit-learn statsmodels emcee japanize-matplotlib

```

---

## 使い方

### 1. データの準備

`data/` ディレクトリ配下に、以下のカラムを含む CSV ファイルを用意します。

* `substance` : 物質名
* `year` : 観測年
* `site_id` : 調査地点 ID
* `concentration` : 測定濃度値
* `detection_limit` : 検出限界値 (DL)

### 2. スクリプトの実行

`PY_emcee_kde_regression/pops_trend_analysis_v1.1a.py` 内の対象ファイル名（`filenames`）や対象物質（`substance`）を設定して実行します。

```bash
python PY_emcee_kde_regression/pops_trend_analysis_v1.1a.py

```

---

## 出力物

1. **変換済みデータ**（`data/<filename>_conv.csv`）
* 欠測値処理、不検出データの代替値処理（$DL / 2$）、および $\log_{10}$ 変換後のデータ


2. **回帰プロット**（`plots_regression/`）
* 実測値、検出限界（DL）、MLE 回帰直線、分割年ラインなどを可視化した PNG 画像


3. **解析レポート**（`outputs/`）
* 各手法の推定結果や統計量をまとめた HTML ファイル



## ライセンス

本プロジェクトは MIT ライセンスです。



