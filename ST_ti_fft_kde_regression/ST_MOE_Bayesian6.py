# streamlit run ti_fft_kde_regression_v1e.py より、UIボタンの形状, figのHTML埋め込み処理の追加に伴う変更

# UI for Bayesian Trend Analysis with Thermodynamic Integral (TI) using Streamlit
# streamlit run ST_POPs_MOE_ti_fft_kde_regression_v3c.py


import os
import streamlit as st
import pandas as pd
from analysis.config import BayesConfig, build_beta_grid
from analysis.run_analysis3 import run_ols_analysis, run_mle_and_aic, run_fft_bayes, generate_html_report, run_ti , plot_regression_results2

import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib
import re
import datetime 
import corner
import seaborn as sns

from scipy import stats
# ---- primaryボタンを緑色にするCSSスタイル定義 ----
st.markdown(
    """
    <style>
    /* type="primary" のボタン背景を赤色に変更 */
    div.stButton > button[kind="primary"] {
        background-color: #ff4b4b !important; /* 赤色 */
        color: white !important;               /* 文字色 */
        border-color: #ff4b4b !important;
    }
    
    /* マウスホバー時の色 */
    div.stButton > button[kind="primary"]:hover {
        background-color: #e03e3e !important;
        border-color: #e03e3e !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
# ---- secondaryボタンを緑色にするCSSスタイル定義 ----
st.markdown(
    """
    <style>
    /* type="secondary" のボタンを緑色にカスタマイズ */
    div.stButton > button[kind="secondary"] {
        background-color: #28a745 !important; /* ボタンの背景色（緑） */
        color: white !important;               /* 文字色 */
        border-color: #28a745 !important;       /* 枠線の色 */
    }
    /* ホバー（カーソルを乗せたとき）の色 */
    div.stButton > button[kind="secondary"]:hover {
        background-color: #218838 !important;
        border-color: #1e7e34 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- tertiaryボタンを青色にするCSSスタイル定義 ---
st.markdown("""
    <style>
    /* type="tertiary" のボタンを青色にカスタマイズ */
    div.stButton > button[kind="tertiary"] {
        background-color: #007bff !important; /* ボタンの背景色（青） */
        color: white !important;               /* 文字色 */
        border-color: #007bff !important;       /* 枠線の色 */
    }
    /* ホバー（カーソルを乗せたとき）の色 */
    div.stButton > button[kind="tertiary"]:hover {
        background-color: #0069d9 !important;
        border-color: #0056b3 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
#-- Known issue: If the substance name is the same, the session is overwritten, resulting in unintended output.
# This issue can be addressed by changing the names of the chemicals, such as "PCB_Water" and "PCB_Air". 

@st.cache_data
def load_data(uploaded_file) -> pd.DataFrame:
    # 1. 文字コードの揺れに対応
    df_all = None
    for enc in ("utf-8-sig", "utf-8", "cp932"):
        try:
            uploaded_file.seek(0)
            df_all = pd.read_csv(uploaded_file, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df_all is None:
        raise ValueError("CSVの文字コードを判定できませんでした（UTF-8 / cp932）。")

    # 2. 列名のゆらぎ吸収
    df_all.columns = [str(c).strip() for c in df_all.columns]
    lower_map = {c.lower(): c for c in df_all.columns}
    for req in ("substance", "concentration"):
        if req not in lower_map:
            raise ValueError(f"必須列 '{req}' が見つかりません。現在の列: {list(df_all.columns)}")

    rename_map = {
        lower_map["substance"]: "substance",
        lower_map["concentration"]: "concentration",
    }
    if "year" in lower_map:
        rename_map[lower_map["year"]] = "year"
    if "detection_limit" in lower_map:
        rename_map[lower_map["detection_limit"]] = "detection_limit"
    df_all = df_all.rename(columns=rename_map)

    # 3. 値クリーニングと ND 代替（1/2）
    df_all["safe_substance"] = df_all["substance"].astype(str).apply(clean_name)
    df_all["concentration"] = df_all["concentration"].apply(clean_value_user)

    if "detection_limit" in df_all.columns:
        df_all["detection_limit"] = df_all["detection_limit"].apply(clean_value_user)
    else:
        df_all["detection_limit"] = np.nan

    has_dl = df_all["detection_limit"].notna()
    is_nondetect = has_dl & (df_all["concentration"] <= df_all["detection_limit"])
    df_all["concentration_sub"] = df_all["concentration"].copy()
    df_all.loc[is_nondetect, "concentration_sub"] = (
        df_all.loc[is_nondetect, "detection_limit"] / 2.0
    )

    df_all = df_all.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["concentration_sub", "concentration"]
    )
    return df_all

def clean_name(name):
    safe_name = re.sub(r'[\\/:"*?<>|,\'.]', '_', name)
    return safe_name

def clean_value_user(val):
    if isinstance(val, str):
        val = val.replace('tr(', '').replace(')', '')
        val = val.replace('---', '')
        val = val.replace('nd','0') #'ND' や 'N.D.' が混ざるCSVでは NaN になります。
    try:
        if val == '': return np.nan
        return float(val)
    except (ValueError, TypeError):
        return np.nan

#数値変換対応で追加

TRANSFORM_OPTIONS = ["log10", "none", "sqrt"]


def apply_transform(series: pd.Series, method: str) -> pd.Series:
  s = pd.to_numeric(series, errors="coerce")
  if method == "log10":
    s = s.where(s > 0, np.nan)
    return np.log10(s)
  elif method == "sqrt":
    s = s.where(s >= 0, np.nan)
    return np.sqrt(s)
  elif method == "none":
    return s
  else:
    raise ValueError(f"Unsupported transform method: {method}")


def prepare_substance_df(
    df_all: pd.DataFrame, substance: str, default_transform: str = "log10"
) -> pd.DataFrame:
  df = df_all[df_all["substance"] == substance].copy()
  df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
  
  transform_method = st.session_state.get("transform_map", {}).get(
      substance, default_transform
  )
  df["transform_method"] = transform_method
  df["log_conc"] = apply_transform(df["concentration_sub"], transform_method)
  #detection_limit が空欄のCSVを読み込むと、Tab 2 の解析段階で結局全行落ちます.load_data（84–133行目）参照
  df = df.replace([np.inf, -np.inf], np.nan).dropna(
      subset=["year", "log_conc", "detection_limit", "concentration"]
  )
  return df

def compute_distribution_diagnostics(data: np.ndarray, name: str) -> dict:
  """HV_MV.py 相当の1群・分布診断指標を計算して辞書で返す"""
  data = data[np.isfinite(data)]
  n = len(data)
  res = {
      "Substance": name,
      "N": n,
      "Mean": np.mean(data) if n > 0 else np.nan,
      "SD": np.std(data, ddof=1) if n > 1 else np.nan,
      "Median": np.median(data) if n > 0 else np.nan,
      "Min": np.min(data) if n > 0 else np.nan,
      "Max": np.max(data) if n > 0 else np.nan,
      "Skewness": stats.skew(data, bias=False) if n > 2 else np.nan,
      "Kurtosis": stats.kurtosis(data, bias=False) if n > 3 else np.nan,
  }

  # 正規性検定（Shapiro-Wilk / Anderson-Darling）
  if 3 <= n <= 5000:
    w, p_sw = stats.shapiro(data)
    res["Shapiro_W"] = w
    res["Shapiro_p"] = p_sw
  else:
    res["Shapiro_W"] = np.nan
    res["Shapiro_p"] = np.nan

  if n >= 8:
    ad_res = stats.anderson(data, dist="norm")
    res["AD_A2"] = ad_res.statistic
    res["AD_crit_5%"] = ad_res.critical_values[2]
  else:
    res["AD_A2"] = np.nan
    res["AD_crit_5%"] = np.nan

  # 対数正規性（正の値のみ対象で Log-Shapiro-Wilk と AIC 比較）
  pos_data = data[data > 0]
  if 3 <= len(pos_data) <= 5000:
    w_log, p_log = stats.shapiro(np.log(pos_data))
    res["Log_Shapiro_W"] = w_log
    res["Log_Shapiro_p"] = p_log
  else:
    res["Log_Shapiro_W"] = np.nan
    res["Log_Shapiro_p"] = np.nan

  if len(pos_data) >= 3 and np.std(pos_data, ddof=1) > 0:
    mu, std = stats.norm.fit(pos_data)
    aic_norm = 4 - 2 * np.sum(stats.norm.logpdf(pos_data, mu, std))
    s, loc, scale = stats.lognorm.fit(pos_data, floc=0)
    aic_lognorm = 4 - 2 * np.sum(stats.lognorm.logpdf(pos_data, s, loc, scale))
    res["AIC_Normal"] = aic_norm
    res["AIC_Lognormal"] = aic_lognorm
    res["Delta_AIC"] = abs(aic_norm - aic_lognorm)
    res["Better_Fit"] = (
        "Normal (none推奨)" if aic_norm < aic_lognorm else "Lognormal (log10推奨)"
    )
  else:
    res["AIC_Normal"] = np.nan
    res["AIC_Lognormal"] = np.nan
    res["Delta_AIC"] = np.nan
    res["Better_Fit"] = "N/A"

  return res


def compute_two_group_comparison(
    g1: np.ndarray, g2: np.ndarray, name1: str, name2: str
) -> pd.DataFrame:
  """HV_MV.py 相当の2群比較検定・効果量を計算する"""
  rows = []
  lev_stat, lev_p = stats.levene(g1, g2, center="median")
  rows.append({
      "Test / Metric": "Levene Test (等分散性)",
      "Statistic": lev_stat,
      "p-value": lev_p,
  })

  t_stat, t_p = stats.ttest_ind(g1, g2, equal_var=False)
  rows.append({
      "Test / Metric": "Welch's t-test (平均差)",
      "Statistic": t_stat,
      "p-value": t_p,
  })

  u_stat, u_p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
  rows.append({
      "Test / Metric": "Mann-Whitney U (中央値/順位)",
      "Statistic": u_stat,
      "p-value": u_p,
  })

  bm_stat, bm_p = stats.brunnermunzel(g1, g2)
  rows.append({
      "Test / Metric": "Brunner-Munzel Test",
      "Statistic": bm_stat,
      "p-value": bm_p,
  })

  n1, n2 = len(g1), len(g2)
  s1, s2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
  pooled_sd = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
  cohens_d = (
      (np.mean(g2) - np.mean(g1)) / pooled_sd if pooled_sd > 0 else np.nan
  )
  rows.append({
      "Test / Metric": f"Cohen's d ({name2} - {name1})",
      "Statistic": cohens_d,
      "p-value": np.nan,
  })

  greater = sum(1 for x in g1 for y in g2 if x > y)
  less = sum(1 for x in g1 for y in g2 if x < y)
  cliffs_delta = (greater - less) / (n1 * n2)
  rows.append({
      "Test / Metric": f"Cliff's Delta ({name1} vs {name2})",
      "Statistic": cliffs_delta,
      "p-value": np.nan,
  })

  return pd.DataFrame(rows)

def build_substance_stats_header_html(
    df_all: pd.DataFrame,
    substances_target: list,
    default_transform: str = "log10",
    report_title: str = "Batch Summary",
) -> str:
    rows = []
    for sub in substances_target:
        sub_df = df_all[df_all["substance"] == sub].copy()
        if sub_df.empty:
            continue

        val_col = "concentration_sub" if "concentration_sub" in sub_df.columns else "concentration"
        vals = pd.to_numeric(sub_df[val_col], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        nd_count = 0
        if "concentration" in sub_df.columns and "detection_limit" in sub_df.columns:
            c = pd.to_numeric(sub_df["concentration"], errors="coerce")
            dl = pd.to_numeric(sub_df["detection_limit"], errors="coerce")
            nd_count = int((dl.notna() & (c <= dl)).sum())

        diag = compute_distribution_diagnostics(vals, str(sub))
        t_method = st.session_state.get("transform_map", {}).get(sub, default_transform)

        rows.append({
            "Substance": str(sub),
            "Transform": t_method,
            "N": diag["N"],
            "ND": nd_count,
            "Mean": round(diag["Mean"], 4) if np.isfinite(diag["Mean"]) else np.nan,
            "SD": round(diag["SD"], 4) if np.isfinite(diag["SD"]) else np.nan,
            "Median": round(diag["Median"], 4) if np.isfinite(diag["Median"]) else np.nan,
            "Shapiro_p": f"{diag['Shapiro_p']:.2e}" if np.isfinite(diag["Shapiro_p"]) else "—",
            "AIC_Norm": round(diag["AIC_Normal"], 2) if np.isfinite(diag["AIC_Normal"]) else np.nan,
            "AIC_Log": round(diag["AIC_Lognormal"], 2) if np.isfinite(diag["AIC_Lognormal"]) else np.nan,
            "Better_Fit": diag["Better_Fit"],
        })

    if not rows:
        return ""

    table_html = pd.DataFrame(rows).to_html(index=False, escape=False)
    return (
        '<section id="substance-stats-summary" style="margin-bottom:24px;">'
        f"<h2>Individual Substance Statistics ({report_title})</h2>"
        f"{table_html}"
        "</section>"
    )

def build_tab4_single_substance_html(
    df_all: pd.DataFrame,
    substance: str,
    file_name: str = "",
) -> str:
    """1物質専用の Distribution & Statistical Diagnostics (Tab 4相当) HTMLを生成する"""
    import io
    import base64

    sub_df = df_all[df_all["substance"] == substance].copy()
    if sub_df.empty:
        return ""

    val_col = "concentration_sub" if "concentration_sub" in sub_df.columns else "concentration"
    vals = pd.to_numeric(sub_df[val_col], errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return ""

    diag = compute_distribution_diagnostics(vals, str(substance))

    # 1. Descriptive Statistics
    desc_df = pd.DataFrame([{
        "Substance": diag["Substance"],
        "N": diag["N"],
        "Mean": f"{diag['Mean']:.4f}" if np.isfinite(diag["Mean"]) else "—",
        "SD": f"{diag['SD']:.4f}" if np.isfinite(diag["SD"]) else "—",
        "Median": f"{diag['Median']:.4f}" if np.isfinite(diag["Median"]) else "—",
        "Min": f"{diag['Min']:.4f}" if np.isfinite(diag["Min"]) else "—",
        "Max": f"{diag['Max']:.4f}" if np.isfinite(diag["Max"]) else "—",
    }])

    # 2. Normality Tests & AIC
    norm_df = pd.DataFrame([{
        "Substance": diag["Substance"],
        "Skewness": f"{diag['Skewness']:.4f}" if np.isfinite(diag["Skewness"]) else "—",
        "Kurtosis": f"{diag['Kurtosis']:.4f}" if np.isfinite(diag["Kurtosis"]) else "—",
        "Shapiro_W": f"{diag['Shapiro_W']:.4f}" if np.isfinite(diag["Shapiro_W"]) else "—",
        "Shapiro_p": f"{diag['Shapiro_p']:.2e}" if np.isfinite(diag["Shapiro_p"]) else "—",
        "AD_A2": f"{diag['AD_A2']:.4f}" if np.isfinite(diag["AD_A2"]) else "—",
        "AD_crit_5%": f"{diag['AD_crit_5%']:.4f}" if np.isfinite(diag["AD_crit_5%"]) else "—",
        "Log_Shapiro_W": f"{diag['Log_Shapiro_W']:.4f}" if np.isfinite(diag["Log_Shapiro_W"]) else "—",
        "Log_Shapiro_p": f"{diag['Log_Shapiro_p']:.2e}" if np.isfinite(diag["Log_Shapiro_p"]) else "—",
        "AIC_Normal": f"{diag['AIC_Normal']:.2f}" if np.isfinite(diag["AIC_Normal"]) else "—",
        "AIC_Lognormal": f"{diag['AIC_Lognormal']:.2f}" if np.isfinite(diag["AIC_Lognormal"]) else "—",
        "Better_Fit": diag["Better_Fit"],
    }])

    def _fig_to_img_tag(fig) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f'<img src="data:image/png;base64,{b64}" style="max-width:100%; height:auto;" />'

    # 3. Distribution Overview Plots (Boxplot / Violin / Histogram)
    fig1, axes1 = plt.subplots(1, 3, figsize=(13, 3.8))
    axes1[0].boxplot(vals, labels=[str(substance)])
    axes1[0].set_title("Boxplot")
    axes1[0].set_ylabel("Concentration")

    axes1[1].violinplot(vals, showmeans=False, showmedians=True)
    axes1[1].set_xticks([1])
    axes1[1].set_xticklabels([str(substance)])
    axes1[1].set_title("Violin Plot")

    axes1[2].hist(vals, bins="auto", alpha=0.75, edgecolor="white")
    axes1[2].set_title("Histogram")
    axes1[2].set_xlabel("Concentration")
    axes1[2].set_ylabel("Count")
    fig1.tight_layout()
    img1_html = _fig_to_img_tag(fig1)

    # 4. QQ Plots (Raw vs Log) & ECDF
    fig2, axes2 = plt.subplots(1, 3, figsize=(13, 3.8))
    stats.probplot(vals, dist="norm", plot=axes2[0])
    axes2[0].set_title(f"QQ Plot (Raw): {substance}")

    pos_vals = vals[vals > 0]
    if len(pos_vals) >= 3:
        stats.probplot(np.log10(pos_vals), dist="norm", plot=axes2[1])
        axes2[1].set_title(f"QQ Plot (log10): {substance}")
    else:
        axes2[1].text(0.5, 0.5, "Insufficient positive data", ha="center", va="center")
        axes2[1].set_title(f"QQ Plot (log10): {substance}")

    sorted_v = np.sort(vals)
    ecdf_y = np.arange(1, len(sorted_v) + 1) / len(sorted_v)
    axes2[2].step(sorted_v, ecdf_y, where="post")
    axes2[2].set_title(f"ECDF: {substance}")
    axes2[2].set_xlabel("Concentration")
    axes2[2].set_ylabel("Cumulative Probability")
    fig2.tight_layout()
    img2_html = _fig_to_img_tag(fig2)

    table_style = 'style="border-collapse:collapse; width:100%; font-size:12px; margin:8px 0 16px 0;" border="1"'
    desc_html = desc_df.to_html(index=False, escape=False).replace('<table border="1" class="dataframe">', f"<table {table_style}>")
    norm_html = norm_df.to_html(index=False, escape=False).replace('<table border="1" class="dataframe">', f"<table {table_style}>")

    return (
        '<section id="tab4-diagnostics" style="margin-top:32px; padding-top:16px; border-top:2px solid #ccc;">'
        f"<h2>Distribution &amp; Statistical Diagnostics (Tab 4) — {substance}</h2>"
        "<h3>1. Descriptive Statistics (基本統計量)</h3>"
        f"{desc_html}"
        "<h3>2. Normality Tests &amp; Distribution Model Comparison (AIC)</h3>"
        f"{norm_html}"
        "<h3>3. Two-Group Comparison</h3>"
        "<p style='font-size:12px;color:#666;'>※ 個別物質モードのため、2群比較検定はスキップしています。</p>"
        "<h3>4. Distribution Overview Plots</h3>"
        f"{img1_html}"
        "<h3>5. QQ Plots (Raw vs Log) &amp; ECDF</h3>"
        f"{img2_html}"
        "</section>"
    )


def inject_tab4_and_stats_into_html(
    html_path: str,
    stats_header_html: str,
    tab4_html: str | None = None,
    expected_dataset_name: str | None = None,
) -> None:
    if not html_path or not os.path.exists(html_path):
        return

    with open(html_path, "r", encoding="utf-8") as f:
        html_text = f.read()

    html_text = re.sub(r"<!-- STATS_HEADER_START -->.*?<!-- STATS_HEADER_END -->\s*", "", html_text, flags=re.DOTALL)
    html_text = re.sub(r"<!-- TAB4_SECTION_START -->.*?<!-- TAB4_SECTION_END -->\s*", "", html_text, flags=re.DOTALL)

    header_block = (
        f"<!-- STATS_HEADER_START -->\n{stats_header_html}\n<!-- STATS_HEADER_END -->"
        if stats_header_html else ""
    )

    tab4_dataset = st.session_state.get("tab4_dataset_name")
    can_use_tab4 = bool(tab4_html) and (
        expected_dataset_name is None or tab4_dataset == expected_dataset_name
    )
    tab4_block = (
        f"<!-- TAB4_SECTION_START -->\n{tab4_html}\n<!-- TAB4_SECTION_END -->"
        if can_use_tab4 else ""
    )

    body_match = re.search(r"<body\b[^>]*>", html_text, flags=re.IGNORECASE)
    if body_match:
        pos = body_match.end()
        html_text = html_text[:pos] + (f"\n{header_block}\n" if header_block else "\n") + html_text[pos:]

    if tab4_block:
        if "</body>" in html_text:
            html_text = html_text.replace("</body>", f"{tab4_block}\n</body>", 1)
        else:
            html_text += f"\n{tab4_block}"

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_text)



# --- ページ設定 ---
st.set_page_config(
    page_title="Bayesian Trend Analysis",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 物質ごとの結果格納辞書を事前に初期化
for key in ["ols_results", "mle_results", "bayes_results", "ti_results"]:
    if key not in st.session_state:
        st.session_state[key] = {}

# キーが存在しない場合のみ初期化
if "substances" not in st.session_state:
    st.session_state["substances"] = []
if "transform_map" not in st.session_state:
    st.session_state["transform_map"] = {}
if "default_transform" not in st.session_state:
    st.session_state["default_transform"] = "log10"

# ==============================================================================
# 📁 左側サイドバー（元の Tab 1: Data Entry + 元の Tab 3: MCMC Settings）
# ==============================================================================
with st.sidebar:
    st.header("📁 Data Entry")
    uploaded = st.file_uploader("Select a CSV file", type=["csv"])
    if uploaded:
        file_name = uploaded.name if hasattr(uploaded, "name") else "uploaded_data.csv"
        file_name = file_name.rsplit(".", 1)[0]
        st.caption(f"**Loaded File:** {uploaded.name}")

        try:
            df_all = load_data(uploaded)
        except Exception as e:
            st.error(f"CSVの読み込みに失敗しました: {e}")
            st.stop()

        df_all["safe_f_substance"] = file_name + "_" + df_all["safe_substance"]

        # 他のタブでも使えるように Session State へ格納
        st.session_state["df_all"] = df_all
        st.session_state["substances"] = list(df_all["substance"].unique())
        st.session_state["file_name"] = file_name



        
        def sync_all_transforms_to_default():
            new_default = st.session_state["default_transform_select"]
            st.session_state["default_transform"] = new_default
            for sub in st.session_state.get("substances", []):
                st.session_state["transform_map"][sub] = new_default
                widget_key = f"transform_{clean_name(sub)}"
                st.session_state[widget_key] = new_default


        # 変換方式の選択UI（変更時に全物質を一斉に同じ値へ揃える）
        default_transform = st.selectbox(
            "Default value transformation",
            TRANSFORM_OPTIONS,
            index=TRANSFORM_OPTIONS.index(
                st.session_state.get("default_transform", "log10")
            ),
            key="default_transform_select",
            on_change=sync_all_transforms_to_default,
            help=(
                "変更すると、下の『物質ごとの変換方法』もすべてこの値に一斉に揃います"
            ),
        )
        st.session_state["default_transform"] = default_transform

        with st.expander("物質ごとの変換方法を指定（任意）", expanded=True):
            for sub in st.session_state["substances"]:
                current_choice = st.session_state["transform_map"].get(
                    sub, default_transform
                )
                idx = (
                    TRANSFORM_OPTIONS.index(current_choice)
                    if current_choice in TRANSFORM_OPTIONS
                    else 0
                )
                chosen = st.selectbox(
                    f"{sub}",
                    TRANSFORM_OPTIONS,
                    index=idx,
                    key=f"transform_{clean_name(sub)}",
                )
                st.session_state["transform_map"][sub] = chosen


        # 各物質の変換設定を反映したCSVを保存
        df_conv_list = [
            prepare_substance_df(df_all, sub, default_transform)
            for sub in st.session_state["substances"]
        ]
        df_conv = (
            pd.concat(df_conv_list, ignore_index=True)
            if df_conv_list
            else df_all.copy()
        )


        os.makedirs("data", exist_ok=True)
        output_path = f"data/{file_name}_conv.csv"
        df_conv.to_csv(output_path, index=False, encoding="utf-8-sig")

    else:
        st.info("Please upload a CSV file to proceed.")

    st.markdown("---")

    # 旧 Tab 3 の設定項目
    st.header("⚙️ MCMC settings (config.py)")
    n_walkers = st.number_input("n_walkers", 4, 256, 32)
    n_steps = st.number_input("n_steps", 100, 50000, 3000)
    burn_frac = st.slider("burn_frac", 0.1, 0.9, 0.5)
    bw_factor = st.number_input("bw_factor", 0.1, 5.0, 1.0)
    grid_size_lookup = st.selectbox("grid_size_lookup", [1024, 2048, 4096])
    mode_loo = st.checkbox("mode_loo (LOO)", value=True)
    beta_schedule = st.selectbox("Beta Schedule", [ "test", "recommended", "geometric", "default", "coarse", "fine", " ultra_fine"])

    cfg = BayesConfig(
        mode_loo=mode_loo,
        grid_size_lookup=grid_size_lookup,
        bw_factor=bw_factor,
        n_walkers=n_walkers,
        n_steps=n_steps,
        burn_frac=burn_frac,
        beta_schedule=beta_schedule
    )
    st.session_state["cfg"] = cfg
    st.success("Settings saved")


# ==============================================================================
# 📊 右側メイン画面（元の Tab 2 と Tab 4 のみで構成、プレビューもここに配置）
# ==============================================================================
st.title("Bayesian Trend Analysis GUI")

# メイン画面のタブを2つ（またはプレビュー用を含めて3つ）にする
main_tab1, main_tab2, main_tab3, main_tab4 = st.tabs(["📁 Data Preview", "📊 Run Analysis", "📈 Plot", " Distribution & Comparison"])

# -----------------------------
# 📁 Main Tab 1: Data Preview (サイドバーで読み込んだデータの確認)
# -----------------------------
   
with main_tab1:
    st.header("Data Preview")
    if "df_all" not in st.session_state:
        st.info("Please select and load a CSV file from the sidebar.")
    else:
        df_all = st.session_state["df_all"]
        file_name = st.session_state["file_name"]
        substances = st.session_state["substances"]
        
        st.write(f"**File name:** {file_name}")
        st.write(f"**Target Substances:** {list(substances)}")
        st.write("**Column Names:**", df_all.columns.tolist())
        st.write(f"**Number of lines:** {len(df_all)}")
        
        st.subheader("Preview Table")
        st.dataframe(df_all.head())
        
        st.subheader("Missing Values")
        st.write(df_all.isna().sum())


# -----------------------------
# 📊 Main Tab 2: Run Analysis
# -----------------------------
#import numpy as np

def make_bayes_light(result_bayes):
    keys_to_keep = ["safe_f_substance", "substance", "analysis_type", "a_mean", "b_mean", "ci_a","ci_b","Rhat","p_neg_slope","p_pos_slope","steps_completed","stopped_early","mcmc_summary","config"]
    light = {k: result_bayes[k] for k in keys_to_keep if k in result_bayes}
    return light


def to_serializable(obj):
    # NumPy 配列
    if isinstance(obj, np.ndarray):
        return obj.tolist()

    # NumPy 数値
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)

    # dict
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}

    # list / tuple
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]

    # dataclass / クラス → __dict__ に変換
    if hasattr(obj, "__dict__"):
        return {k: to_serializable(v) for k, v in obj.__dict__.items()}

    # その他はそのまま返す（str, int, float など）
    return obj


def save_result_to_file(result, safe_f_substance, method):
    os.makedirs("outputs/results", exist_ok=True)
    out_path = f"outputs/results/{safe_f_substance}_{method}.json"

    serializable_result = to_serializable(result)

    import json
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(serializable_result, f, ensure_ascii=False, indent=2)

    return out_path



with main_tab2:
    if st.button("Reset session"):
        for key in ["ols_results", "mle_results", "bayes_results", "ti_results"]:
            st.session_state[key] = {}
        st.rerun()
    st.header("Run Analysis")

    if "df_all" not in st.session_state:
        st.warning("Please load the data first.")
    else:
        df_all = st.session_state["df_all"]
        substances = st.session_state["substances"]
        file_name = st.session_state["file_name"]

        st.caption(f"ℹ️ 対象データセット: **{len(substances)} 物質** の全データを順次解析します。")

        # --- Section 1: 個別手法の実行（画面表示のみ / HTML出力なし） ---
        st.subheader("1. 全物質: 個別手法の実行 (Json保存 / HTMLなし)")
        st.caption("全物質について指定の解析手法のみを実行し、jsonファイルとして保存します。4. 個別物質: HTMLレポートの生成で保存できます")

        # 1. カラムを作成してボタンだけを横並びに配置
        col1, col2, col3 = st.columns(3)

        # 押されたアクションを記録する変数を初期化
        action = None

        with col1:
            if st.button("📊 OLS (最小二乗法)", use_container_width=True):
                action = "ols"

        with col2:
            if st.button("📈 MLE + AIC", use_container_width=True):
                action = "mle"

        with col3:
            if st.button("🧬 FFT-KDE Bayesian", use_container_width=True):
                action = "bayes"


        # 2. カラムブロック（with構文）を出た「外側」で表示処理を実行する
        if action == "ols":
            for substance in substances:
                safe_f_substance = file_name + "_" + clean_name(substance)
                st.write(f"==================== {substance} ====================")
                df = prepare_substance_df(
                df_all,
                substance,
                st.session_state.get('default_transform', 'log10'),
            )
                if len(df) < 24 or len(df["log_conc"].unique()) < 3:
                    st.write("Skip due to insufficient data or too many NDs.")
                    continue
                st.subheader("OLS Results")
                ols_result = run_ols_analysis(df)
                ols_df = pd.DataFrame([ols_result]).drop(columns=[c for c in ["summary_html", "df"] if c in ols_result])
                st.write(ols_df)
                st.session_state["ols_results"][safe_f_substance] = ols_result
                save_result_to_file(ols_result, safe_f_substance, "ols")

        elif action == "mle":
            for substance in substances:
                safe_f_substance = file_name + "_" + clean_name(substance)
                st.write(f"==================== {substance} ====================")
                df = prepare_substance_df(
                    df_all,
                    substance,
                    st.session_state.get('default_transform', 'log10'),
                )
                if len(df) < 24 or len(df["log_conc"].unique()) < 3:
                    st.write("Skip due to insufficient data or too many NDs.")
                    continue
                st.subheader("MLE Results (Based on the MOE Method)")
                mle_result = run_mle_and_aic(df)
                st.write(mle_result)
                st.session_state["mle_results"][safe_f_substance] = mle_result
                save_result_to_file(mle_result, safe_f_substance, "mle")

        elif action == "bayes":
            for substance in substances:
                safe_f_substance = file_name + "_" + clean_name(substance)
                st.write(f"==================== {substance} ====================")
                df = prepare_substance_df(
                df_all,
                substance,
                st.session_state.get('default_transform', 'log10'),
            )
                if len(df) < 24 or len(df["log_conc"].unique()) < 3:
                    st.write("Skip due to insufficient data or too many NDs.")
                    continue
                st.subheader("FFT-KDE Bayesian Results")
                cfg = st.session_state["cfg"]
                result_bayes = run_fft_bayes(df, cfg)
                st.write(result_bayes)
                st.session_state["bayes_results"][safe_f_substance] = result_bayes
                #save_result_to_file(result_bayes, safe_f_substance, "bayes")   #samplesを含めすべて保存する場合。
                save_result_to_file(make_bayes_light(result_bayes), safe_f_substance, "bayes")  #samplesを保存しない軽量版


        # --- Section 2: 全手法の一括実行 & レポート生成（HTML出力あり） ---
        st.subheader("2. 全物質: 全手法の一括解析 & HTMLレポート生成")
        st.caption("💡 全物質に対して OLS / MLE / ベイズ を一括実行し、解析結果を **HTMLファイル** として自動保存します。jsonファイルは作成しません。") #st.info




        if st.button("🚀 全手法を一括実行 ＋ HTMLレポート保存", type="tertiary", use_container_width=True):
            for substance in substances:
                safe_f_substance = file_name + "_" + clean_name(substance)
                st.write(f"\n==================== {substance} ====================")

                df = prepare_substance_df(
                    df_all,
                    substance,
                    st.session_state.get('default_transform', 'log10'),
                )

                if len(df) < 24 or len(df["log_conc"].unique()) < 3:
                    st.warning(f"{substance}: Skip due to insufficient data.")
                    continue
                st.caption("OLS is running...") 
                #st.subheader("OLS ")
                ols_result = run_ols_analysis(df)
                st.session_state["ols_results"][safe_f_substance] = ols_result

                st.caption("MLE is running...")
                #st.subheader("MLE (Based on the MOE Method)")
                mle_result = run_mle_and_aic(df)
                st.session_state["mle_results"][safe_f_substance] = mle_result

                st.caption("FFT-KDE ベイズ is running...")
                cfg = st.session_state["cfg"]
                bayes_result = run_fft_bayes(df, cfg)
                st.session_state["bayes_results"][safe_f_substance] = bayes_result

                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

                os.makedirs("outputs/plots_regression", exist_ok=True)    
                plot_path = f"plots_regression/{safe_f_substance}_regression_{timestamp}.png"
                out_path = f"outputs/{safe_f_substance}_report_{timestamp}.html"

                fig, plot_path = plot_regression_results2(df, substance, file_name, safe_f_substance, ols_result, mle_result, bayes_result)
                fig.savefig(f"outputs/{plot_path}", dpi=150, bbox_inches="tight")



                path = generate_html_report(
                    df, ols_result, mle_result, bayes_result, None, plot_path, out_path, safe_f_substance
                )

                target_list = list(substances)


                stats_header_html = build_substance_stats_header_html(
                    df_all=df_all,
                    substances_target=[substance],
                    default_transform=st.session_state.get("default_transform", "log10"),
                    report_title=f"{file_name} - {substance}",
                )

                # 解析対象物質 (substance) の1群用 Tab 4 HTML をその場で生成
                tab4_html_for_sub = build_tab4_single_substance_html(
                    df_all=df_all,
                    substance=substance,
                    file_name=file_name,
                )

                inject_tab4_and_stats_into_html(
                    html_path=path,
                    stats_header_html=stats_header_html,
                    tab4_html=tab4_html_for_sub,
                    expected_dataset_name=None,  # ← その場で生成するので tab4_dataset_name チェックは不要
                )


                st.success(f"📄 {substance}: HTMLレポートを保存しました: {out_path}")
                #表示の調整
                abs_path = os.path.abspath(path)

                if os.path.exists(path):

                    # Streamlit 内で表示
                    with open(path, "r", encoding="utf-8") as f:
                        html_content = f.read()
                    st.components.v1.html(html_content, height=800, scrolling=True)

                else:
                    st.error(f"ファイルが見つかりません: {path}")
    #st.write("---")
    st.markdown(
    '<hr style="border: none; height: 4px; background-color: #333; margin: 20px 0;">',
    unsafe_allow_html=True,
)
    # --- 5. TI を含む全手法実行 ---
    st.subheader("3. 個別物質: Thermodynamic Integral (TI) & 全手法の一括解析 & HTMLレポート生成")
    st.caption("💡 選択された物質に対して Thermodynamic Integral (TI) を含む全手法を一括実行し、解析結果を **HTMLファイル** として自動保存します。")
    st.info("ℹ️ $\hat{R}$ (R-hat) の発散・不収束、$E[\log L]$（対数尤度の期待値）の対数爆発・異常値、$Var[\log L]$（尤度分散）の極端な巨大化がある場合、長時間の計算やパラメータの調整は避け、別の評価指標（AICやBayesian MCMC単体）にフォールバックすることを推奨します。")
    if st.session_state["substances"] is None or len(st.session_state["substances"]) == 0:
        st.warning("Please load the data first.")
    else:
        options = ["All"] + list(st.session_state["substances"])
        selected_substances = st.multiselect("Select the chemical to run thermodynamic integral (TI)", options, default=["All"], key="ti_run_button_out")

    if st.button("TIを含めた全行程（ OLS, MLE, Bayesian and TI ）の実行 ＋ HTMLレポート保存", key="ti_run_button",   type="primary", use_container_width=True):
        start_time = datetime.datetime.now()
        st.write(start_time.strftime("%Y-%m-%d %H:%M:%S") + " The TI script has started. Please wait...")
        cfg = st.session_state["cfg"]

        target_list = substances if "All" in selected_substances else selected_substances

        for substance in target_list:
            safe_f_substance = file_name + "_" + clean_name(substance)
            st.write(f"\n==================== {substance} ====================")

            df = prepare_substance_df(
                df_all,
                substance,
                st.session_state.get('default_transform', 'log10'),
            )

            if len(df) < 24 or len(df["log_conc"].unique()) < 3:
                st.warning(f"{substance}: Skip due to insufficient data.")
                continue

            ols_result = run_ols_analysis(df)
            st.session_state["ols_results"][safe_f_substance] = ols_result

            mle_result = run_mle_and_aic(df)
            st.session_state["mle_results"][safe_f_substance] = mle_result

            bayes_result = run_fft_bayes(df, cfg)
            st.session_state["bayes_results"][safe_f_substance] = bayes_result

            progress_box = st.empty()
            table_box = st.empty()
            progress_bar = st.progress(0)
            ti_result = run_ti(df, cfg, safe_f_substance, progress_box=progress_box, table_box=table_box, progress_bar=progress_bar)
            print("DEBUG run_ti keys:", ti_result.keys())

            st.session_state["ti_results"][safe_f_substance] = ti_result           

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = f"plots_regression/{safe_f_substance}_regression_{timestamp}.png"
            out_path = f"outputs/{file_name}_{clean_name(substance)}_loo_{str(cfg.mode_loo)}_{cfg.beta_schedule}_report_{timestamp}.html"

            fig, plot_path = plot_regression_results2(df, substance, file_name, safe_f_substance, ols_result, mle_result, bayes_result)
            fig.savefig(f"outputs/{plot_path}", dpi=150, bbox_inches="tight")
            
            #print("DEBUG before HTML keys:", ti_result.keys())
            #st.write("DEBUG before HTML keys:", ti_result.keys())

            path = generate_html_report(df, ols_result, mle_result, bayes_result, ti_result, plot_path, out_path, safe_f_substance)
            #path = generate_html_report(df, ols_result, mle_result, bayes_result, None, plot_path, out_path, safe_f_substance)

            # ループ内: generate_html_report 実行後（861行目の直後）

            stats_header_html = build_substance_stats_header_html(
                df_all=df_all,
                substances_target=[substance],
                default_transform=st.session_state.get("default_transform", "log10"),
                report_title=f"{file_name} - {substance}",
            )

            # 解析対象物質 (substance) の1群用 Tab 4 HTML をその場で生成
            tab4_html_for_sub = build_tab4_single_substance_html(
                df_all=df_all,
                substance=substance,
                file_name=file_name,
            )

            inject_tab4_and_stats_into_html(
                html_path=path,
                stats_header_html=stats_header_html,
                tab4_html=tab4_html_for_sub,
                expected_dataset_name=None,  # ← その場で生成するので tab4_dataset_name チェックは不要
            )

            st.success(f"{substance}: The HTML report has been saved: {path}")

        end_time = datetime.datetime.now()
        st.success(f"{(end_time - start_time).total_seconds()/60:.2f} min for n={len(target_list)} substance TI execution")

    # --- 6. HTML再生成 ---
    st.markdown(
    '<hr style="border: none; height: 4px; background-color: #333; margin: 20px 0;">',
    unsafe_allow_html=True,
    )

    st.subheader("4. 個別物質: HTMLレポートの生成")
    st.caption("💡 既に実行された OLS / MLE / ベイズ  / TI の解析結果を **HTMLファイル** として保存します。")
    html_options = set()
    for d in [st.session_state["ols_results"], st.session_state["mle_results"], st.session_state["bayes_results"], st.session_state["ti_results"]]:
        for k, v in d.items():
            if "substance" in v:
                html_options.add(v["substance"])
    
    html_options = ["All"] + sorted(list(html_options))
    selected_html_substances = st.multiselect("Select the material for creating HTML", html_options, default=["All"], key="html_run_button_out")
    
    if st.button("Generate HTML for the selected substance", key="html_run_button", type="secondary", use_container_width=True):          
        target_list = substances if "All" in selected_html_substances else selected_html_substances

        for substance in target_list:
            safe_f_substance = file_name + "_" + clean_name(substance)
            
            ols_result = st.session_state["ols_results"].get(safe_f_substance)
            mle_result = st.session_state["mle_results"].get(safe_f_substance)
            bayes_result = st.session_state["bayes_results"].get(safe_f_substance)
            ti_res = st.session_state["ti_results"].get(safe_f_substance)

            if not any([ols_result, mle_result, bayes_result]):
                st.warning(f"No analysis results found for {substance}. Please run analysis first.")
                continue

            df = prepare_substance_df(
                df_all,
                substance,
                st.session_state.get('default_transform', 'log10'),
            )
            df = df.dropna(subset=['year'])

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = f"plots_regression/{safe_f_substance}_regression_{timestamp}.png" 
            out_path = f"outputs/{safe_f_substance}_after_report_{timestamp}.html"

            fig, plot_path = plot_regression_results2(df, substance, file_name, safe_f_substance, ols_result, mle_result, bayes_result)
            fig.savefig(f"outputs/{plot_path}", dpi=150, bbox_inches="tight")

            path = generate_html_report(df, ols_result, mle_result, bayes_result, ti_res, plot_path, out_path, safe_f_substance)           
            st.success(f"HTML generated for {substance}: {path}")

            # ─── 自動でブラウザで開く処理 ───
            import webbrowser
            # 相対パスを絶対パスに変換して開く
            abs_path = os.path.abspath(path)
            webbrowser.open(f"file://{abs_path}")



# -----------------------------
# 📈 Main Tab 3: Plots
# -----------------------------
import io

# --- Streamlit UI メイン処理 ---
with main_tab3:
    st.header("Bayesian posterior distribution (slope a)")

    if (
        "bayes_results" not in st.session_state
        or len(st.session_state["bayes_results"]) == 0
    ):
        st.info("Please run FFT-KDE Bayes first.")
    else:
        bayes_keys = list(st.session_state["bayes_results"].keys())
        display_options = {
            st.session_state["bayes_results"][k]["substance"]: k
            for k in bayes_keys
        }


        selected_substance_name = st.selectbox(
        "Select substance tab3",
        ["-- Select substance --"] + list(display_options.keys()),
        key="select_substance_tab3",  # ← 他のselectboxと重複しないキー（任意の文字列）を指定
    )

        if selected_substance_name != "-- Select substance --":
            target_key = display_options[selected_substance_name]
            result = st.session_state["bayes_results"][target_key]
            samples = result["samples"]

            st.subheader("Bayes settings used for this analysis")
            cfg = result.get("config", None)

            if cfg is None:
                st.info("No configuration was saved for this run.")
            else:
                st.write(cfg)

            # --------------------------------------------------
            # 1. Corner plot
            # --------------------------------------------------
            figure = corner.corner(samples, labels=["a", "b"])
            st.pyplot(figure)

            buf_corner = io.BytesIO()
            figure.savefig(buf_corner, format="png", bbox_inches="tight")
            st.download_button(
                label="Download Corner Plot (PNG)",
                data=buf_corner.getvalue(),
                file_name=f"corner_plot_{selected_substance_name}.png",
                mime="image/png",
            )
            plt.close(figure)

            # --------------------------------------------------
            # 2. Posterior of slope a
            # --------------------------------------------------
            a_samps = samples[:, 0]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(a_samps, bins=40, density=True, alpha=0.7, color="skyblue")
            ax.axvline(
                result["a_mean"], color="red", linestyle="--", label="mean"
            )
            ax.axvline(
                result["ci_a"][0], color="green", linestyle=":", label="2.5%"
            )
            ax.axvline(
                result["ci_a"][1], color="green", linestyle=":", label="97.5%"
            )
            ax.set_title(f"Posterior of slope a ({selected_substance_name})")
            ax.legend()
            st.pyplot(fig)

            buf_a = io.BytesIO()
            fig.savefig(buf_a, format="png", bbox_inches="tight")
            st.download_button(
                label="Download Slope a Plot (PNG)",
                data=buf_a.getvalue(),
                file_name=f"posterior_slope_a_{selected_substance_name}.png",
                mime="image/png",
            )
            plt.close(fig)

            # --------------------------------------------------
            # 3. Joint posterior
            # --------------------------------------------------
            st.header("Joint posterior (a vs b)")
            a_mean = result["a_mean"]
            b_mean = result["b_mean"]

            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(
                samples[:, 0], samples[:, 1], s=5, alpha=0.3, label="samples"
            )

            sns.kdeplot(
                x=samples[:, 0],
                y=samples[:, 1],
                fill=True,
                cmap="Blues",
                alpha=0.4,
                ax=ax,
            )

            ax.scatter(
                a_mean, b_mean, color="red", s=50, label="posterior mean"
            )
            ax.set_xlabel("slope a")
            ax.set_ylabel("intercept b")
            ax.set_title(
                f"Joint posterior samples ({selected_substance_name})"
            )
            ax.legend()

            st.pyplot(fig)

            buf_joint = io.BytesIO()
            fig.savefig(buf_joint, format="png", bbox_inches="tight")
            st.download_button(
                label="Download Joint Posterior Plot (PNG)",
                data=buf_joint.getvalue(),
                file_name=f"joint_posterior_{selected_substance_name}.png",
                mime="image/png",
            )
            plt.close(fig)

            # --------------------------------------------------
            # 4. 回帰直線比較プロット (新規追加・整合部分)
            # --------------------------------------------------
            st.header("Regression Fits Comparison")

            # データとパラメータの準備
            df_all = st.session_state.get("df_all")

            if df_all is not None:
                # 変更前: df_substance = df_all[df_all["substance"] == selected_substance_name].copy()
                df_substance = prepare_substance_df(
                    df_all,
                    selected_substance_name,
                    st.session_state.get("default_transform", "log10"),
                )
                # 安定したファイル名・安全な物質名の生成
                file_name = st.session_state.get("file_name", "dataset")
                safe_f_substance = re.sub(
                    r'[\\/*?:"<>|]', "_", selected_substance_name
                )

                # OLS/MLE 参照 (result 辞書に含まれていなければ st.session_state 等から取得)
                ols_res = result.get("ols_result") or st.session_state.get(
                    "ols_results", {}
                ).get(target_key)
                mle_res = result.get("mle_result") or st.session_state.get(
                    "mle_results", {}
                ).get(target_key)

                # 回帰プロット関数の呼び出し
                fig_reg, plot_path = plot_regression_results2(
                    df=df_substance,
                    substance=selected_substance_name,
                    file_name=file_name,
                    safe_f_substance=safe_f_substance,
                    ols_result=ols_res,
                    mle_result=mle_res,
                    bayes_result=result,  # ここに result を渡す
                )

                st.pyplot(fig_reg)

                # ダウンロードボタンの設定
                buf_reg = io.BytesIO()
                fig_reg.savefig(
                    buf_reg, format="png", dpi=150, bbox_inches="tight"
                )
                st.download_button(
                    label="Download Regression Plot (PNG)",
                    data=buf_reg.getvalue(),
                    file_name=os.path.basename(plot_path),
                    mime="image/png",
                )
                plt.close(fig_reg)

# =====================================================================
# Main Tab 4: Distribution & Comparison (HV_MV.py 相当の分布・統計診断)
# =====================================================================

import base64
import io

def fig_to_base64_img(fig) -> str:
    """Matplotlib の Figure を Base64 エンコードされた <img> タグに変換"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    return f'<img src="data:image/png;base64,{b64}" style="max-width:100%; height:auto; margin:10px 0;">'


def build_tab4_html_section(desc_show, norm_show, cmp_show, fig_ov_html, fig_sub_html_list) -> str:
    """Tab 4 の表とグラフを HTML セクションとして組み立てる"""
    table_style = 'style="border-collapse:collapse; width:100%; font-size:12px; margin-bottom:16px;" border="1"'
    parts = [
        '<hr style="margin:30px 0;">',
        '<h2>Distribution &amp; Statistical Diagnostics (Tab 4)</h2>',
        '<h3>1. Descriptive Statistics（基本統計量）</h3>',
        desc_show.to_html(index=False, escape=False).replace('<table border="1" class="dataframe">', f'<table {table_style}>'),
        '<h3>2. Normality Tests &amp; Distribution Model Comparison (AIC)</h3>',
        norm_show.to_html(index=False, escape=False).replace('<table border="1" class="dataframe">', f'<table {table_style}>'),
    ]
    if cmp_show is not None:
        parts.extend([
            '<h3>3. Two-Group Comparison（2群間の差・等分散性・効果量）</h3>',
            cmp_show.to_html(index=False, escape=False).replace('<table border="1" class="dataframe">', f'<table {table_style}>'),
        ])
    parts.extend([
        '<h3>4. Distribution Overview Plots</h3>',
        fig_ov_html,
        '<h3>5. QQ Plots (Raw vs Log) &amp; ECDF Comparison</h3>',
        *fig_sub_html_list,
    ])
    return "\n".join(parts)

def build_substance_stats_header_html(
    df_all: pd.DataFrame,
    substances_target: list,
    default_transform: str = "log10",
    report_title: str = "Batch Summary",
) -> str:
    """All/複数物質バッチ処理時に、対象物質ごとの統計値をHTML先頭用テーブルとして生成"""
    rows = []
    for sub in substances_target:
        sub_df = df_all[df_all["substance"] == sub].copy()
        if sub_df.empty:
            continue

        val_col = "concentration_sub" if "concentration_sub" in sub_df.columns else "concentration"
        vals = pd.to_numeric(sub_df[val_col], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        nd_count = 0
        if "concentration" in sub_df.columns and "detection_limit" in sub_df.columns:
            c = pd.to_numeric(sub_df["concentration"], errors="coerce")
            dl = pd.to_numeric(sub_df["detection_limit"], errors="coerce")
            nd_count = int((dl.notna() & (c <= dl)).sum())

        diag = compute_distribution_diagnostics(vals, str(sub))
        t_method = st.session_state.get("transform_map", {}).get(sub, default_transform)

        rows.append({
            "Substance": str(sub),
            "Transform": t_method,
            "N": diag["N"],
            "ND": nd_count,
            "Mean": round(diag["Mean"], 4) if np.isfinite(diag["Mean"]) else np.nan,
            "SD": round(diag["SD"], 4) if np.isfinite(diag["SD"]) else np.nan,
            "Median": round(diag["Median"], 4) if np.isfinite(diag["Median"]) else np.nan,
            "Min": round(diag["Min"], 4) if np.isfinite(diag["Min"]) else np.nan,
            "Max": round(diag["Max"], 4) if np.isfinite(diag["Max"]) else np.nan,
            "Shapiro_p": f"{diag['Shapiro_p']:.2e}" if np.isfinite(diag["Shapiro_p"]) else "—",
            "AIC_Norm": round(diag["AIC_Normal"], 2) if np.isfinite(diag["AIC_Normal"]) else np.nan,
            "AIC_Log": round(diag["AIC_Lognormal"], 2) if np.isfinite(diag["AIC_Lognormal"]) else np.nan,
            "Better_Fit": diag["Better_Fit"],
        })

    if not rows:
        return ""

    stats_df = pd.DataFrame(rows)
    table_style = (
        'style="border-collapse:collapse; width:100%; font-size:12px; margin:12px 0 20px 0;" border="1"'
    )
    table_html = stats_df.to_html(index=False, escape=False).replace(
        '<table border="1" class="dataframe">', f"<table {table_style}>"
    )
    return (
        '<section id="substance-stats-summary" style="margin-bottom:24px;">'
        f"<h2>Individual Substance Statistics ({report_title})</h2>"
        "<p style='font-size:12px;color:#555;'>"
        "Tab 4 の分布診断指標（concentration_sub 基準）と整合させた物質別サマリーです。"
        "</p>"
        f"{table_html}"
        "</section>"
    )


def inject_tab4_and_stats_into_html_old(
    html_path: str,
    stats_header_html: str,
    tab4_html: str | None = None,
    expected_dataset_name: str | None = None,
) -> None:
    """HTML先頭に個別物質統計値を挿入し、整合性が取れたTab 4セクションを追記する"""
    if not os.path.exists(html_path):
        return

    with open(html_path, "r", encoding="utf-8") as f:
        html_text = f.read()

    # 同一ファイルへの二重挿入防止
    html_text = re.sub(
        r"<!-- STATS_HEADER_START -->.*?<!-- STATS_HEADER_END -->\s*",
        "",
        html_text,
        flags=re.DOTALL,
    )
    html_text = re.sub(
        r"<!-- TAB4_SECTION_START -->.*?<!-- TAB4_SECTION_END -->\s*",
        "",
        html_text,
        flags=re.DOTALL,
    )

    header_block = (
        f"<!-- STATS_HEADER_START -->\n{stats_header_html}\n<!-- STATS_HEADER_END -->"
        if stats_header_html
        else ""
    )

    # データセット名が一致する場合のみ Tab 4 全体HTMLを差し込む（ズレ防止）
    tab4_dataset = st.session_state.get("tab4_dataset_name")
    can_use_tab4 = bool(tab4_html) and (
        expected_dataset_name is None or tab4_dataset == expected_dataset_name
    )
    tab4_block = (
        f"<!-- TAB4_SECTION_START -->\n{tab4_html}\n<!-- TAB4_SECTION_END -->"
        if can_use_tab4
        else ""
    )

    body_match = re.search(r"<body\b[^>]*>", html_text, flags=re.IGNORECASE)
    if body_match:
        insert_pos = body_match.end()
        html_text = (
            html_text[:insert_pos]
            + (f"\n{header_block}\n" if header_block else "\n")
            + html_text[insert_pos:]
        )
    if tab4_block:
        if "</body>" in html_text:
            html_text = html_text.replace("</body>", f"{tab4_block}\n</body>", 1)
        else:
            html_text += f"\n{tab4_block}"

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_text)

with main_tab4:
  def format_p_val(v):
    if pd.isna(v):
        return "—"
    if v < 1e-4:
        return f"{v:.2e}"  # 例: 6.12e-32
    return f"{v:.4f}"
  
  st.header("Distribution & Statistical Diagnostics")
  st.caption(
      "代替値適用後の実測スケール（concentration_sub）の分布特性を確認し、log10変換と無変換（none）のどちらが適切かを判定します。"
  )

  if (
      st.session_state.get("df_all") is not None
      and len(st.session_state.get("substances", [])) > 0
  ):
    df_all_dist = st.session_state["df_all"]
    all_subs = list(st.session_state["substances"])

    selected_subs = st.multiselect(
        "評価する物質（サンプラー区分）を選択（1つで分布診断、2つ以上で群間比較も表示）",
        options=all_subs,
        default=all_subs[: min(2, len(all_subs))],
        key="dist_diag_substances",
    )

    if len(selected_subs) == 0:
      st.info("少なくとも1つの物質を選択してください。")
    else:
      group_data = {}
      diag_rows = []
      for sub in selected_subs:
        vals = (
            pd.to_numeric(
                df_all_dist.loc[
                    df_all_dist["substance"] == sub, "concentration_sub"
                ],
                errors="coerce",
            )
            .dropna()
            .to_numpy(dtype=float)
        )
        if len(vals) > 0:
          group_data[sub] = vals
          diag_rows.append(compute_distribution_diagnostics(vals, sub))

      if len(diag_rows) > 0:
        diag_df = pd.DataFrame(diag_rows)
        #--------------------------------------------------------------
        st.subheader("1. Descriptive Statistics（基本統計量）")
        desc_show = diag_df[
            ["Substance", "N", "Mean", "SD", "Median", "Min", "Max"]
        ].copy()
        for col in ["Mean", "SD", "Median", "Min", "Max"]:
          desc_show[col] = desc_show[col].map(
              lambda x: f"{x:.4f}" if pd.notna(x) else "—"
          )
        st.dataframe(desc_show, use_container_width=True, hide_index=True)
        #--------------------------------------------------------------
        st.subheader(
            "2. Normality Tests & Distribution Model Comparison (AIC)"
        )
        norm_show = diag_df[[
            "Substance",
            "Skewness",
            "Kurtosis",
            "Shapiro_W",
            "Shapiro_p",
            "AD_A2",
            "AD_crit_5%",
            "Log_Shapiro_W",
            "Log_Shapiro_p",
            "AIC_Normal",
            "AIC_Lognormal",
            "Delta_AIC",
            "Better_Fit",
        ]].copy()
        for col in [
            "Skewness",
            "Kurtosis",
            "Shapiro_W",
            "AD_A2",
            "AD_crit_5%",
            "Log_Shapiro_W",
        ]:
          norm_show[col] = norm_show[col].map(
              lambda x: f"{x:.4f}" if pd.notna(x) else "—"
          )
        for col in ["Shapiro_p", "Log_Shapiro_p"]:
          norm_show[col] = norm_show[col].map(format_p_val)
        for col in ["AIC_Normal", "AIC_Lognormal", "Delta_AIC"]:
          norm_show[col] = norm_show[col].map(
              lambda x: f"{x:.2f}" if pd.notna(x) else "—"
          )
        st.dataframe(norm_show, use_container_width=True, hide_index=True)

        # 3. 2群以上選ばれている場合の群間比較検定 の前に初期化
        cmp_show = None

        # 3. 2群以上選ばれている場合の群間比較検定
        
        if len(group_data) >= 2:
          st.subheader("3. Two-Group Comparison（2群間の差・等分散性・効果量）")
          names = list(group_data.keys())
          if len(names) > 2:
            col_g1, col_g2 = st.columns(2)
            with col_g1:
              g1_name = st.selectbox("Group 1", names, index=0, key="cmp_g1")
            with col_g2:
              g2_name = st.selectbox("Group 2", names, index=1, key="cmp_g2")
          else:
            g1_name, g2_name = names[0], names[1]

          if g1_name != g2_name:

            cmp_df = compute_two_group_comparison(
                group_data[g1_name], group_data[g2_name], g1_name, g2_name
            )
            cmp_show = cmp_df.copy()
            cmp_show["Statistic"] = cmp_show["Statistic"].map(
                lambda x: f"{x:.4f}" if pd.notna(x) else "—"
            )
            cmp_show["p-value"] = cmp_show["p-value"].map(format_p_val)
            st.dataframe(cmp_show, use_container_width=True, hide_index=True)


        # 4. 分布の可視化（Boxplot / Violin / Histogram）
        st.subheader("4. Distribution Overview Plots")
        fig_ov, axes_ov = plt.subplots(1, 3, figsize=(14, 4.2))
        labels_list = list(group_data.keys())
        arrays_list = [group_data[k] for k in labels_list]

        axes_ov[0].boxplot(arrays_list, tick_labels=labels_list)
        axes_ov[0].set_title("Boxplot")
        axes_ov[0].set_ylabel("Concentration")
        axes_ov[0].tick_params(axis="x", rotation=15)

        axes_ov[1].violinplot(arrays_list, showmeans=True)
        axes_ov[1].set_xticks(range(1, len(labels_list) + 1))
        axes_ov[1].set_xticklabels(labels_list, rotation=15)
        axes_ov[1].set_title("Violin Plot")

        for k, arr in group_data.items():
          axes_ov[2].hist(arr, bins=10, alpha=0.5, label=k)
        axes_ov[2].set_title("Histogram")
        axes_ov[2].legend()

        plt.tight_layout()
        st.pyplot(fig_ov)
        fig_ov_html = fig_to_base64_img(fig_ov) # 4. Distribution Overview Plots の st.pyplot(fig_ov) の直後に追加
        plt.close(fig_ov)

        # 5. 物質ごとの QQ Plot (Raw vs Log) & ECDF 比較
        st.subheader("5. QQ Plots (Raw vs Log) & ECDF Comparison")
        fig_sub_html_list = []      # 5. QQ Plots & ECDF Comparison のループ前でリストを初期化
        for sub, arr in group_data.items():
          fig_sub, axes_sub = plt.subplots(1, 3, figsize=(14, 4.0))

          # QQ Plot (Raw)
          stats.probplot(arr, dist="norm", plot=axes_sub[0])
          axes_sub[0].set_title(f"QQ Plot (Raw): {sub}")

          # QQ Plot (Log)
          pos_arr = arr[arr > 0]
          if len(pos_arr) >= 3:
            stats.probplot(np.log10(pos_arr), dist="norm", plot=axes_sub[1])
            axes_sub[1].set_title(f"QQ Plot (log10): {sub}")
          else:
            axes_sub[1].text(
                0.5, 0.5, "Insufficient positive values", ha="center"
            )

          # ECDF vs Normal / Lognormal CDF
          x_sorted = np.sort(arr)
          ecdf = np.arange(1, len(arr) + 1) / len(arr)
          x_grid = np.linspace(
              max(1e-9, arr.min() * 0.8), arr.max() * 1.1, 200
          )
          norm_cdf = stats.norm.cdf(x_grid, np.mean(arr), np.std(arr, ddof=1))
          axes_sub[2].step(
              x_sorted,
              ecdf,
              where="post",
              label="Empirical CDF",
              color="black",
              linewidth=2,
          )
          axes_sub[2].plot(
              x_grid, norm_cdf, "--", label="Normal CDF", color="tab:red"
          )
          if len(pos_arr) >= 3 and np.std(pos_arr, ddof=1) > 0:
            s_fit, loc_fit, scale_fit = stats.lognorm.fit(pos_arr, floc=0)
            lognorm_cdf = stats.lognorm.cdf(x_grid, s_fit, loc_fit, scale_fit)
            axes_sub[2].plot(
                x_grid,
                lognorm_cdf,
                ":",
                label="Lognormal CDF",
                color="tab:blue",
                linewidth=2,
            )
          axes_sub[2].set_title(f"ECDF Comparison: {sub}")
          axes_sub[2].set_xlabel("Concentration")
          axes_sub[2].set_ylabel("Cumulative Probability")
          axes_sub[2].legend()
          axes_sub[2].grid(alpha=0.3)

          plt.tight_layout()
          st.pyplot(fig_sub)
          fig_sub_html_list.append(f"<h4>{sub}</h4>\n" + fig_to_base64_img(fig_sub))
          plt.close(fig_sub)

        # Tab 4 の HTML セクションを組み立てて session_state に保持
        tab4_html = build_tab4_html_section(
            desc_show, norm_show, cmp_show, fig_ov_html, fig_sub_html_list
        )
        st.session_state["tab4_html"] = tab4_html
        #st.session_state["tab4_dataset_name"] = st.session_state.get("file_name")   #追加


        # Tab 4 側で tab4_html を保存している箇所の直後に追加
        if "tab4_html_map" not in st.session_state:
            st.session_state["tab4_html_map"] = {}

        # selected_subs が1物質のとき、または選択中物質ごとに紐づけ
        for _sub in selected_subs:
            st.session_state["tab4_html_map"][_sub] = tab4_html

        st.session_state["tab4_html"] = tab4_html
        st.session_state["tab4_dataset_name"] = st.session_state.get("file_name")





        # Tab 4 単体の HTML ダウンロードボタン
        standalone_html = f"""<!DOCTYPE html>
        <html lang="ja">
        <head><meta charset="utf-8"><title>Distribution & Diagnostics</title></head>
        <body style="font-family:sans-serif; margin:20px;">
        {tab4_html}
        </body>
        </html>"""
        st.download_button(
            label="📄 Tab 4 の結果を HTML でダウンロード",
            data=standalone_html.encode("utf-8"),
            file_name="tab4_distribution_diagnostics.html",
            mime="text/html",
        )

    
  else:
    st.info("Please upload a CSV file in the sidebar first.")
