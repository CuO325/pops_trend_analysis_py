# HV_MV_stat.py — 2群濃度データの統計解析・分布評価スクリプト

`PY_MOE_KDE_AIC/utility/HV_MV_stat.py` は、`HV` 群と `MV` 群の濃度データ（`pg/m³`）を比較し、**基本統計量・正規性・等分散性・群間差検定・効果量・AICによる分布モデル比較・可視化**を一括で実行するPythonスクリプトです。

---

## 主な機能

1. **データ読み込み & Python配列出力**
   - タブ区切りテキストファイル `HV_MV.txt` から `HV` / `MV` それぞれの濃度データを抽出します。
   - 抽出したデータをそのまま再利用可能な `np.array([...])` 形式のコードとして標準出力に表示します。
2. **基本統計量（Descriptive Statistics）**
   - サンプル数（`N`）、平均（`Mean`）、不偏標準偏差（`SD`、`ddof=1`）、中央値（`Median`）、最小値（`Min`）、最大値（`Max`）を算出します。
3. **正規性・分布形状の評価**
   - **Shapiro-Wilk 検定**（元データおよび対数変換データ）
   - **歪度（Skewness）**・**尖度（Excess Kurtosis）**
   - **Anderson-Darling 検定**（5%臨界値を併記）
4. **等分散性検定**
   - **Levene 検定**（中央値基準：`center='median'`）
5. **2群間差の仮説検定**
   - **Welch の t 検定**（`equal_var=False`）
   - **Mann-Whitney U 検定**（両側検定）
   - **Brunner-Munzel 検定**
6. **効果量（Effect Size）**
   - **Cohen's d**（プールされた標準偏差を使用、`MV - HV`）
   - **Cliff's Delta**（ノンパラメトリック効果量）
7. **AIC による分布モデル比較**
   - 正規分布（`Normal`, `k=2`）と対数正規分布（`Lognormal`, `floc=0`, `k=2`）の最尤推定を行い、AIC および $\Delta\text{AIC}$ から当てはまりの良いモデルを判定します。
8. **可視化（Matplotlib）**
   - **ECDF 比較プロット**：実測の経験累積分布関数（ECDF）と正規分布・対数正規分布の理論 CDF を重ねて表示します。
   - **総合プロット（2×3）**：
     - Boxplot（箱ひげ図）
     - Violin Plot（バイオリンプロット、平均値表示あり）
     - Histogram（ヒストグラム、`bins=8`）
     - QQ Plot（HV / MV / log HV）

---

## 必要環境・ライブラリ

Python 3.x および以下のライブラリが必要です。

```bash
pip install numpy pandas matplotlib scipy
```

> **フォントに関する注意**:  
> スクリプト内で日本語ラベルの文字化け対策として `Meiryo` フォントを指定しています。Windows 以外の環境（macOS / Linux）で実行する場合は、`HV_MV.py` 内の以下の行を環境にある日本語フォント（例: `Hiragino Sans`, `IPAexGothic`, `Noto Sans CJK JP` など）に変更してください。
> ```python
> plt.rcParams['font.family'] = 'Meiryo'
> ```

---

## 入力データの形式

スクリプトと同じディレクトリ（またはカレントディレクトリ）に、タブ区切りテキストファイル **`HV_MV.txt`** を配置してください。

### 必須カラム
| カラム名 | 内容 | 型 |
| --- | --- | --- |
| `HV_MV` | 群ラベル（`"HV"` または `"MV"`） | 文字列 |
| `concentration` | 濃度データ（単位: `pg/m³`） | 数値（float） |

### サンプル (`HV_MV.txt`)
```tsv
HV_MV	concentration
HV	12.3
HV	15.8
HV	9.4
MV	24.1
MV	28.7
MV	22.5
```

---

## 使い方

`HV_MV.txt` があるディレクトリで以下を実行します。

```bash
python HV_MV.py
```

実行すると、コンソールに各統計量・検定結果・AIC比較結果が出力され、続いて 2 枚のグラフウィンドウ（ECDF 比較プロット、2×3 総合プロット）が表示されます。

---

## 出力内容の概要

```text
# ==========================
# データ入力
# ==========================
HV = np.array([...])
MV = np.array([...])

==============================
Descriptive Statistics
==============================
...
# 各群の基本統計量
（サンプル数 N、平均 Mean、標準偏差 SD、中央値 Median、最小/最大値 Min/Max）

==============================
Shapiro-Wilk Test
==============================
...
# 正規性の検定（p < 0.05 で正規分布に従わないことを示す）

==============================
Levene Test
==============================
...
# 等分散性の検定（p < 0.05 で2群のばらつきに差があることを示す）

==============================
Welch t-test
==============================
...
# 等分散を仮定しないパラメトリック検定（2群の平均値の差を比較）

==============================
Mann-Whitney U
==============================
...
# ノンパラメトリック検定（分布の形を仮定せず、順位にもとづいて2群を比較）

==============================
Brunner-Munzel Test
==============================
...
# 等分散性・正規性をともに仮定しない頑健なノンパラメトリック検定

==============================
Effect Size
==============================
Cohen's d = ...
Cliff's Delta = ...
# 差の大きさを示す指標
（Cohen's d: パラメトリック、Cliff's Delta: ノンパラメトリック）

==============================
Additional Normality Tests & Shape
==============================
...
# 分布の形状
（歪度 Skewness・尖度 Kurtosis）、Anderson-Darling検定、
対数変換後の正規性検定（Log-Shapiro-Wilk）
...

==============================
Distribution Model Comparison (AIC)
==============================

[HV]
  Normal AIC    : 304.4115
  Lognormal AIC : 265.9279
  -> Better fit : Lognormal (対数正規分布) (ΔAIC = 38.48)

[MV]
  Normal AIC    : 229.4890
  Lognormal AIC : 244.0026
  -> Better fit : Normal (正規分布) (ΔAIC = 14.51)
...

```
<img width="995" height="390" alt="image" src="https://github.com/user-attachments/assets/f652bc79-9130-4890-98b6-4e4da1192f1d" />

<img width="1189" height="790" alt="image" src="https://github.com/user-attachments/assets/490c5797-2a25-4f20-bdd6-8d628c7af1b6" />

---

## 補足・注意点

- 対数変換（`np.log`）および対数正規分布のフィッティング（`floc=0`）を含むため、濃度データに **0 以下の値**が含まれるとエラーまたは意図しない結果になります。
- `HV` 群の対数正規性確認用として、QQ Plot に `QQ Plot (log HV)` を含めています。
- `plt.show()` を 2 回呼び出しているため、1 枚目のグラフウィンドウを閉じると 2 枚目が描画されます。

---

## ライセンス

リポジトリ全体のライセンスに従ってください。
