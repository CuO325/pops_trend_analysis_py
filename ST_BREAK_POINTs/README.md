# ST_BREAK_POINTs

`pops_trend_analysis_py` リポジトリ内の `ST_BREAK_POINTs` ディレクトリです。  
月次（`monthly`）および年次（`yearly`）のデータに基づいたブレークポイント（1変化点）分析および Streamlit アプリケーションを格納しています。

## ディレクトリ構成

```text
ST_BREAK_POINTs/
├── monthly/   # 月次データ向けの分析・アプリ
└── yearly/    # 年次データ向けの分析・アプリ（Streamlit 実行コマンド修正・リファクタリングノートあり）
```

## 各フォルダーの概要

### 1. `monthly/`
- **概要**: 月次単位でのトレンド・ブレークポイント分析用モジュール／アプリケーションを格納しています。
- **備考**: `ST_break_point` のフォルダー整理により、`yearly/` と分離して管理されています。
- **実行ファイル**: （st_bayes_break_point_v1k.py）
```bash
streamlit run st_bayes_break_point_v1k.py
```
### 2. `yearly/`
- **概要**: 年次単位でのトレンド・ブレークポイント分析用モジュール／アプリケーションを格納しています。
- **備考**: Streamlit 実行コマンドの更新およびテスト中のリファクタリング版（st_year2.py）が追加されています。
- **実行ファイル**: （st_site_break_point2.py）
```bash
streamlit run st_base_break_point2.py
```
## 実行方法（Streamlit）

各フォルダー内の Streamlit アプリを実行する場合は、以下のようにコマンドを実行します。

```bash
# 例: yearly フォルダーのアプリを起動する場合
cd ST_BREAK_POINTs/yearly
streamlit run <app_file.py>

# 例: monthly フォルダーのアプリを起動する場合
cd ST_BREAK_POINTs/monthly
streamlit run <app_file.py>
```

> **Note**: `<app_file.py>` は各フォルダー内の実際のエントリーポイントファイル名に置き換えてください。



## 更新履歴（ディレクトリ概要）
- `ST_break_point` のフォルダー整理（`monthly` / `yearly` への分割）
- `yearly`: Streamlit 実行コマンドの修正とリファクタリングノートの追加

```text
    ST_BREAK_POINTs/
    ├── monthly/   # 月次データ向けの分析・アプリ
    └── yearly/    # 年次データ向けの分析・アプリ（Streamlit 実行コマンド修正・リファクタリングノートあり）
        ├── st_year2.py     #レファクタリング中
        └── src/
            ├── __init__.py
            ├── config.py
            ├── data_loader.py
            ├── aggregation.py
            ├── bayes_fit.py
            ├── bayes_models.py
            ├── model_compare.py
            ├── panel.py
            ├── exports.py      #under construction
            └── run_meta.py     #under construction

```
