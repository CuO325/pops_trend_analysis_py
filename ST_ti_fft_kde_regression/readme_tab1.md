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
