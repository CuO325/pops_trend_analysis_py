# サイドバー（Data Entry & MCMC Settings）説明書 (`readme_sidebar.md`)

## 1. 概要
画面左側のサイドバーは、解析対象となる **CSVデータの読み込み・前処理・数値変換方式の指定** と、FFT-KDE ベイズ推定および Thermodynamic Integral (TI) で使用する **MCMC ハイパーパラメータの設定** を行うコントロールパネルです。

---

## 2. 📁 Data Entry（データ読み込みと前処理）

### 操作手順
1. **Select a CSV file** から環境モニタリングデータの CSV ファイルをアップロードします。
2. 読み込みと同時に、アプリ内部で自動的に以下の前処理が実行されます。
   * **文字列クリーニング (`clean_value_user`)**：`tr(...)`（痕跡値表記）の括弧除去、`---` の欠損扱い、`nd` の `0` 置換を行い数値化します。
   * **ファイル・物質識別子の生成**：`safe_substance`（記号を `_` に置換した物質名）および `safe_f_substance`（`ファイル名_物質名`）を生成します。
   * **検出下限（ND）の代替値処理**：`concentration <= detection_limit` に該当する行を検出下限未満（ND）と判定し、`concentration_sub = detection_limit / 2.0` を設定します。
3. 変換設定の適用後、前処理済みデータが `data/<ファイル名>_conv.csv` として自動保存されます。

### 数値変換方式の指定（`Default value transformation` / 物質ごとの変換方法）
**Distribution & Comparison** タブでの分布診断結果に基づき、解析に使用する尺度（`log_conc` 列に格納される変換値）を指定します。

| 設定値 | 変換式・処理内容 | 推奨されるケース |
| :--- | :--- | :--- |
| **`log10`**（デフォルト） | $\log_{10}(	ext{concentration\_sub})$（$0$ 以下は除外） | 対数正規分布に適合する一般的な環境データ（PFAS_HV 等） |
| **`none`** | 変換なし（`concentration_sub` をそのまま使用） | 正規分布に適合する系列や、対数変換すると左に歪むデータ（PFAS_MV 等） |
| **`sqrt`** |  $\sqrt{	ext{concentration\_sub}}$（ $0$ 未満は除外） | ポアソン的・カウント的なばらつきや中程度の右歪みを持つデータ |

* **一括同期機能**：上部の **Default value transformation** を変更すると、`on_change` コールバックにより下の「物質ごとの変換方法を指定（任意）」内の全物質の選択肢も一斉に同じ値へ揃います。
* **個別上書き**：一括で揃えたあと、特定の物質（例：`PFOS_MV` だけ `none`、それ以外は `log10`）のドロップダウンを個別に変更することで、物質ごとに異なる変換方式を混在させて解析できます。

---

## 3. ⚙️ MCMC settings (`config.py`)
FFT-KDE ベイズ回帰および TI 計算のサンプラー設定です。変更すると即座に `st.session_state["cfg"]` に反映されます。

| パラメータ | デフォルト | 説明・調整の目安 |
| :--- | :--- | :--- |
| **`n_walkers`** | `32` | アンサンブル MCMC（`emcee`）のウォーカー数（パラメータ数 2 に対して最低 4 以上、通常 32〜64）。 |
| **`n_steps`** | `3000` | 最大サンプリングステップ数。収束判定（ $\hat{R}$ と事後信頼区間幅）を満たした場合は早期終了します。 |
| **`burn_frac`** | `0.5` | バーンイン（初期過渡期として破棄する前半ステップ）の割合（`0.1` 〜 `0.9`）。 |
| **`bw_factor`** | `1.0` | FFT-KDE（カーネル密度推定）のバンド幅調整係数。大きいほど残差密度が滑らかになり、小さいほど局所的な形状に追従します。 |
| **`grid_size_lookup`** | `1024` | FFT-KDE の離散評価グリッド数（`1024` / `2048` / `4096`）。裾が広いデータや高精度評価では `2048` 以上を選択します。 |
| **`mode_loo`** | `True` | Leave-One-Out クロスバリデーション風の対数尤度評価モードを有効にするかどうか。 |
| **`Beta Schedule`** | `test` | Thermodynamic Integral (TI) で逆温度 $beta \in [0, 1]$ を分割するスケジュール（`test`, `recommended`, `geometric`, `default`, `coarse`, `fine`, `ultra_fine`）。 |
