
# 📚 POPsTAP 🧰

# (Persistent Organic Pollutants Trend Analysis Platform)
>環境モニタリングデータ向けの
>時系列解析・ベイズモデリング・予測ツール集です。

**推奨アプリ：**
`ST_ti_fft_kde_regression`
`PY_Hierarchical_numpyro`

主な機能：
FFT-KDE / MCMC / Thermodynamic Integration /
Bayes Factor / 階層ベイズ / SARIMA

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![UI Framework](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

残留性有機汚染物質（POPs）をはじめとする環境データの時系列解析や統計モデリングを行うためのPythonスクリプトおよびWebアプリケーション群です。  
環境省（MOE）で採用されているいくつかの統計手法(1)に加えて、MCMCを用いた階層ベイズモデル、FFT（高速フーリエ変換）との融合モデルまで、環境データの解析に利用可能なアプリとしてまとめています。

本コードは、環境モニタリングデータの解析手法を検討・共有する目的で公開しています。利用に当たっては、各自で解析目的への適合性および結果の妥当性を確認してください。

[(1) 環境省(2025): 経年分析の方法等に関する補足説明](https://www.env.go.jp/chemi/kurohon/2025/shosai/3_8.pdf)



### 📁 全体構成
```text
pops_trend_analysis_py/
├── PY_Hierarchical_numpyro/     # 階層ベイズモデル (NumPyro版)　地点別の傾向分析
├── PY_MOE_KDE_AIC/              # MOE / KDE-AIC 比較解析　（環境省の黒本記載の方法です）
│   └── kde_mle                  # 💡**環境省法　  レファクタリング版 v1_1e**
│   └── PY_pops_moe_analysis_plus/ # 💡 環境省法（v1_1c相当) + KDEベイズ回帰　レファクタリング版 v1.2a
│ 
├── emcee/                       # emcee版(参照実装）
│   └── PY_emcee_kde_regression/ # KDEベイズ回帰
│   └── PY_ti_fft_kde_regression # FFT-KDEベイズ回帰 + TI
│   └── PY_Hierarchical_emcee/   # 階層ベイズモデル (emcee版)　地点別の傾向分析
│
├── ST_ti_fft_kde_regression/  # FFTを用いたKDE高速化モデル　(ブラウザ上で動作。TIも選択できます。)
├── ST_BREAK_POINTs/             # 変化点分析 (Breakpoint)　高頻度測定での季節変動を除外した経年変動を折れ線で解析します。
├── ST_SARIMA_prediction/        # 時系列予測 (SARIMA) 高頻度測定の精度管理、警鐘のためのアプリです。
└── README.md

```
---

---
## 🚀 初めて利用する方へ

#### 環境省のPOPsモニタリングの解析法をお探しの場合は、
**[PY_MOE_KDE_AIC/](./PY_MOE_KDE_AIC/)**　をお試しください。バッチ処理ができます。
  -  **[PY_MOE_KDE_AIC/kde_mle](./PY_MOE_KDE_AIC/kde_mle/)**
  - **[PY_MOE_KDE_AIC/PY_pops_moe_analysis_plus](./PY_MOE_KDE_AIC/PY_pops_moe_analysis_plus/)** 

#### ブラウザによる操作をしたい方は、ファイル名がST_で始まるアプリをお試しください。

  **[ST_ti_fft_kde_regression](./ST_ti_fft_kde_regression)**　がブラウザ上で動作。KDEベイズ回帰 + TI も選択できます。

---
## Current Status

### 推奨版（Current implementation）
👉 **[PY_MOE_KDE_AIC/kde_mle](./PY_MOE_KDE_AIC/kde_mle/)** AICによるモデル比較(環境省法に準拠)

##### [出力例 csv](./PY_MOE_KDE_AIC/kde_mle/水質_2025_moe_output.csv)


👉 **[ST_ti_fft_kde_regression](./ST_ti_fft_kde_regression)** AICとBayes Factorによるモデル比較

<img width="750" height="600" alt="13HCBD_ヘキサクロロブタ-1_3-ジエン_regression_20260806_195424" src="https://github.com/user-attachments/assets/5c13bf30-6dcc-4b47-8158-f778aae32113" />

- 全体の傾向解析
- FFT-KDE高速尤度
- Thermodynamic Integration (TI)
- Bayes Factorによるモデル比較
- ブラウザ上で動作
- 最新機能を実装
- 
  コマンドラインでのバッチ処理には、
    > [PY_pops_moe_analysis_plus](./PY_pops_moe_analysis_plus/)　
---

👉 **[PY_Hierarchical_numpyro](./PY_Hierarchical_numpyro/)**
- 地域別の傾向解析
- 高速な階層ベイズ
  
<img width="750" height="600" alt="水質_α-HCH_44" src="https://github.com/user-attachments/assets/55f39c51-276d-4df0-95c1-c6b0f58367a9" />

---
### 季節変動を考慮した時系列モニタリングの解析
👉 `ST_BREAK_POINTs`
- 季節変動を示す高頻度モニタリングの解析
- break pointの解析
  
<img width="850" height="600" alt="PCB-Di_mean_fit_20260604_171348" src="https://github.com/user-attachments/assets/0d102940-2505-4c21-b6b9-0e852035b961" />

---
👉 `ST_SARIMA_prediction`
- 次年度の予測とアラート

<img width="750" height="600" alt="hedo_pcb" src="https://github.com/user-attachments/assets/1d5285b4-d4b4-4cd0-ac57-15ca854df121" />


### 参照実装（Reference implementation）
`esmee`は、手法の検証の目的で保存されています。
- emceeを用いたオリジナル実装　(初期段階で作成されました。遅いです)

---
## ✨ 主な機能と特徴

* 🧠 **階層ベイズモデル（MCMC）**: `emcee` や `NumPyro` を活用した柔軟で高速なベイズ推論
* 📈 **環境省（MOE）手法の再現＆拡張**: カーネル密度推定（KDE）、AICによるモデル選択、ブートストラップ法、MCMCへの応用
* 🔄 **時系列・周波数解析**: FFTとKDEを組み合わせた高度な回帰分析（TI: Thermodynamic Integration）
* 🎯 **変化点検出 & 予測**: 構造変化点（ブレイクポイント）の検出および SARIMA モデルによるアラート機能
* 🖥️ **直感的なWeb UI**: Streamlit を用いたインタラクティブな解析アプリを同梱

---

## 📁 各ディレクトリ内での実行スクリプト

### 🐍 Pythonスクリプト・モジュール (`PY_`)

実行：　py ファイル名

| ファイル名 | 概要 | 主な手法・ライブラリ |
| :--- | :--- | :--- |
| **[pops_hierarchical_numpyro.py](./PY_Hierarchical_numpyro/)** | 高速な階層ベイズモデリング （💡推奨版）（ST_版はありません）| `NumPyro`, `JAX` |
| **[kde_mle_iterative_v1_1e.py](./PY_MOE_KDE_AIC/kde_mle/)** | 環境省手法：(v1_1e) KDE、AICモデル選択、最尤推定、ブートストラップ （💡推奨版）(信頼区間付き、AICcの追加、不検出=DL/2)| KDE, AIC, MLE |
| **[pops_fft_kde_analysis_v1.2a.py](./PY_MOE_KDE_AIC/PY_pops_moe_analysis_plus/)** | 環境省手法（v1_1c, 最新ではありません）＋ベイズ分析（MCMC）＋　TI　（💡推奨版） | ベイズ統計, MCMC |

### 🎈 Streamlit アプリケーション (`ST_`)

実行: streamlit run ファイル名


| ファイル名 | 概要 |
| :--- | :--- |
| **[st_base_break_point_v1k.py](./ST_BREAK_POINTs/)** | 高頻度測定の時系列データにおける構造変化点（ブレイクポイント）の検出アプリ |
| **[st_pops_mon_v1a.py](./ST_SARIMA_prediction/)** | 高頻度測定の時系列データのSARIMAモデルを用いたアラート機能 |
| **[ST_MOE_Bayesian.py](./ST_ti_fft_kde_regression)** | FFT・KDEを用いた時系列回帰分析アプリ、TI実装（💡推奨版） |

---

## 🛠 動作環境・依存ライブラリ

* **Python 3.9+**

### 主要依存パッケージ
* **数値計算・データ処理**: `numpy`, `scipy`, `pandas`, `statsmodels`
* **可視化**: `matplotlib`, `seaborn`
* **ベイズ推論・MCMC**: [`emcee`](https://emcee.readthedocs.io/), [`numpyro`](https://num.pyro.ai/), `jax` / `jaxlib`
* **Web UI**: `streamlit`

---

## 🚀 使い方

### 1. リポジトリのクローン
```bash
git clone [https://github.com/CuO325/pops_trend_analysis_py.git](https://github.com/CuO325/pops_trend_analysis_py.git)
cd pops_trend_analysis_py

```

### 2. 仮想環境の構築とライブラリのインストール

JAX等の依存関係を考慮し、仮想環境の利用を強く推奨します。

```bash
# 仮想環境の作成と有効化
python -m venv .venv
source .venv/bin/activate  # Windowsの場合: .venv\Scripts\activate

# 依存ライブラリを一括インストール
pip install numpy scipy pandas matplotlib seaborn emcee numpyro jax statsmodels streamlit

```

### 3. 解析の実行

* **標準スクリプト (`PY_` ディレクトリ)**
各ディレクトリ内の `README.md` またはメインスクリプト（`.py` / `.ipynb`）を参照して実行してください。
* **Streamlit Webアプリ (`ST_` ディレクトリ)**
対象ディレクトリに移動し、以下のコマンドでブラウザ上に画面を起動します。
```bash
cd ST_BREAK_POINTs
streamlit run app.py  # ※実際のファイル名に合わせて変更してください

```

---

## 📊 データフォーマット

入力CSVの列名、日付フォーマット、サンプルデータにつきましては、各モジュールディレクトリ内の README をご確認ください。

---

## 🤖 AI アシスタンス表記

本リポジトリに含まれるコードおよびドキュメントの生成・最適化にあたっては、支援ツールとして **Google Gemini** および **Microsoft Copilot** を活用しています。
レファクタリングに　**Anthropic Claud　Code**　を使用している場合があります。

---


## 📝 ライセンス

### 本プロジェクトのコード
本リポジトリに含まれるソースコードは [MIT License](https://ja.wikipedia.org/wiki/MIT%E3%83%A9%E3%82%A4%E3%82%BB%E3%83%B3%E3%82%B9) のもとで公開されています。

### デモデータについて（出典・引用）
- **MIT License はサンプルデータには適用されません。**
* **利用規約:** [環境省ホームページ 利用規約（公共データ利用規約（第1.0版））](https://www.env.go.jp/other/kiyaku.html) に基づき出典を明記の上、利用しています。

本アプリケーションのデモデータには、環境省が公開している以下のデータを加工・引用して使用しています。

* **出典:** 
年１回のモニタリンク結果は、
[化学物質と環境](https://www.env.go.jp/chemi/kurohon/)　
[環境省 化学物質と環境 データ検索](https://www.kuro-hon.env.go.jp/search/ja)

高頻度監視データは、
環境省「化学物質と環境（令和7年度版 / 2025）」添付資料5 POPs残留状況の高頻度監視分析機関報告データ
* **URL:** https://www.env.go.jp/chemi/kurohon/2025/shosai/5_5.pdf

※デモ用にデータの一部抽出やフォーマットの変換を行っています。
- サンプルデータの利用条件・二次利用（出典の記載等）については、[環境省ホームページの著作権・リンクについて](https://www.env.go.jp/mail.html) に従ってください。

### サードパーティ・ライブラリ
- **NumPyro / JAX** : Apache License 2.0
- **emcee** : MIT License
- **Streamlit** : Apache License 2.0
- **NumPy / SciPy / Pandas / statsmodels** : BSD License

### サードパーティ・ライブラリ

* **NumPyro / JAX**: Apache License 2.0
* **emcee**: MIT License
* **Streamlit**: Apache License 2.0
* **NumPy / SciPy / Pandas / statsmodels**: BSD License


Hiroaki Shiraishi （2026）
