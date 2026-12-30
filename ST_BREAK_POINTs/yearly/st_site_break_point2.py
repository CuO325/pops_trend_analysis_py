#st_site_break_point.py  Hiroaki Shiraishi 

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ST_MOE_Bayesian6.py から共有する場合は以下のように import
# from ST_MOE_Bayesian6 import load_data_shared, apply_transform, TRANSFORM_OPTIONS
import re
import matplotlib.pyplot as plt
from matplotlib import font_manager
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, Predictive
import arviz as az


def configure_japanese_font() -> str | None:
    """Windows / macOS / Linux で利用可能な日本語フォントを自動設定する。"""
    candidates = [
        # Windows
        "Meiryo",
        "Yu Gothic",
        "MS Gothic",
        # macOS
        "Hiragino Sans",
        "Hiragino Maru Gothic ProN",
        # Linux / pip packages
        "IPAexGothic",
        "IPAGothic",
        "Noto Sans CJK JP",
        "TakaoGothic",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in candidates if name in installed), None)

    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    else:
        # フォントが見つからない場合のフォールバック（japanize_matplotlib が入っていれば利用）
        try:
            import japanize_matplotlib  # noqa: F401
            chosen = "japanize_matplotlib"
        except ImportError:
            chosen = None

    # マイナス記号（-）が豆腐になるのを防止
    plt.rcParams["axes.unicode_minus"] = False
    return chosen

JP_FONT_USED = configure_japanese_font()

TRANSFORM_OPTIONS = ["log10", "none", "sqrt"]

def clean_name(name):
    return re.sub(r'[\\/:"*?<>|,\'.]', "_", str(name))

def clean_value_user(val):
    if isinstance(val, str):
        val = val.replace("tr(", "").replace(")", "").replace("---", "").replace("nd", "0")
        try:
            return np.nan if val == "" else float(val)
        except (ValueError, TypeError):
            return np.nan
    return val

def apply_transform(series: pd.Series, method: str) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if method == "log10":
        return np.log10(s.where(s > 0, np.nan))
    if method == "sqrt":
        return np.sqrt(s.where(s >= 0, np.nan))
    if method == "none":
        return s
    raise ValueError(f"Unsupported transform method: {method}")

@st.cache_data
def load_data_shared(uploaded_file, default_site: str = "SingleSite") -> pd.DataFrame:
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

    # 多地点対応：site / location / station などの列名を吸収（無ければ単一地点扱い）
    for site_alias in ("site", "station", "location", "地点"):
        if site_alias in lower_map:
            rename_map[lower_map[site_alias]] = "site"
            break

    df_all = df_all.rename(columns=rename_map)
    if "site" not in df_all.columns:
        df_all["site"] = default_site

    df_all["site"] = df_all["site"].astype(str).str.strip()
    df_all["safe_site"] = df_all["site"].apply(clean_name)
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

def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def _build_posterior_curves_csv_df(curves_df: pd.DataFrame, substance: str, transform: str) -> pd.DataFrame:
    out = curves_df.copy()
    out.insert(0, "transform", transform)
    out.insert(0, "substance", substance)
    return out


def _build_forest_csv_df(site_summary_df: pd.DataFrame, global_summary: dict, substance: str) -> pd.DataFrame:
    df_f = site_summary_df.sort_values("tau_year_median").reset_index(drop=True).copy()
    df_f["substance"] = substance
    df_f["global_mu_tau_mean"] = global_summary.get("mu_tau_year_mean", np.nan)
    df_f["global_mu_tau_q025"] = global_summary.get("mu_tau_year_q025", np.nan)
    df_f["global_mu_tau_q975"] = global_summary.get("mu_tau_year_q975", np.nan)
    df_f["ci95_width"] = df_f["tau_year_q975"] - df_f["tau_year_q025"]
    return df_f


def _build_pareto_k_csv_df(cmp_res: dict, substance: str) -> pd.DataFrame:
    data = cmp_res.get("idata", {}).get("hierarchical_tau_i")
    pk_info = cmp_res.get("pareto_k", {})
    rows = []
    for model_name, info in pk_info.items():
        vals = np.asarray(info.get("values", []), dtype=float)
        for idx, val in enumerate(vals):
            rows.append({
                "substance": substance,
                "model": model_name,
                "obs_index": idx,
                "pareto_k": float(val),
                "gt_05": bool(val > 0.5),
                "gt_07": bool(val > 0.7),
            })
    return pd.DataFrame(rows)

def hierarchical_linear_model(site_idx, x, y=None, n_sites: int = 1):
    mu_alpha = numpyro.sample("mu_alpha", dist.Normal(jnp.mean(y) if y is not None else 0.0, 5.0))
    sigma_alpha = numpyro.sample("sigma_alpha", dist.HalfNormal(2.0))
    mu_beta1 = numpyro.sample("mu_beta1", dist.Normal(0.0, 1.0))
    sigma_beta1 = numpyro.sample("sigma_beta1", dist.HalfNormal(0.5))
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(1.0))

    with numpyro.plate("site", n_sites):
        alpha_raw = numpyro.sample("alpha_raw", dist.Normal(0.0, 1.0))
        beta1_raw = numpyro.sample("beta1_raw", dist.Normal(0.0, 1.0))

    alpha = numpyro.deterministic("alpha", mu_alpha + sigma_alpha * alpha_raw)
    beta1 = numpyro.deterministic("beta1", mu_beta1 + sigma_beta1 * beta1_raw)

    mu = alpha[site_idx] + beta1[site_idx] * x
    with numpyro.plate("obs", len(x)):
        numpyro.sample("y", dist.Normal(mu, sigma_y), obs=y)
        
from numpyro.infer import log_likelihood

def make_idata_with_ll(mcmc, model_fn, model_kwargs: dict):
    # チェーン構造 (chains, draws, ...) を保持
    post_samples = mcmc.get_samples(group_by_chain=True)
    # 対数尤度を計算（観測値 y を含む model_kwargs を渡す）
    flat_samples = mcmc.get_samples(group_by_chain=False)
    ll = log_likelihood(model_fn, flat_samples, **model_kwargs)

    n_chains = next(iter(post_samples.values())).shape[0]
    n_draws = next(iter(post_samples.values())).shape[1]
    ll_dict = {
        k: np.asarray(v).reshape(n_chains, n_draws, -1)
        for k, v in ll.items()
    }

    return az.from_dict(
    posterior={k: np.asarray(v) for k, v in post_samples.items()},
    log_likelihood=ll_dict,
    observed_data={"y": np.asarray(model_kwargs["y"])},
    )
    """
    return az.from_dict(
        posterior={k: np.asarray(v) for k, v in post_samples.items()},
        log_likelihood=ll_dict,
    )
    """  
def compute_convergence_summary(mcmc, num_chains_expected: int = 1, var_names=None) -> dict:
    """
    MCMC 結果から r_hat / ESS (bulk, tail) を確実に算出する。
    Chains=1 の場合は R-hat が定義できないため、その旨も返す。
    """
    chain_samples = mcmc.get_samples(group_by_chain=True)
    if not chain_samples:
        return {
            "max_rhat": np.nan,
            "min_ess_bulk": np.nan,
            "n_rhat_gt_105": 0,
            "n_chains": 0,
            "reason": "事後サンプルが取得できませんでした。",
            "df": pd.DataFrame(),
        }

    posterior_dict = {}
    n_chains = 0
    for k, v in chain_samples.items():
        if k in ("alpha_raw", "beta1_raw", "delta_raw", "tau_raw"):
            continue
        arr = np.asarray(v)
        # (chains, draws, ...) の形を保証
        if arr.ndim == 1:
            arr = arr.reshape(num_chains_expected, -1)
        n_chains = max(n_chains, arr.shape[0])
        posterior_dict[k] = arr

    if not posterior_dict:
        return {
            "max_rhat": np.nan,
            "min_ess_bulk": np.nan,
            "n_rhat_gt_105": 0,
            "n_chains": n_chains,
            "reason": "診断対象パラメータがありません。",
            "df": pd.DataFrame(),
        }

    if n_chains < 2:
        return {
            "max_rhat": np.nan,
            "min_ess_bulk": np.nan,
            "n_rhat_gt_105": 0,
            "n_chains": n_chains,
            "reason": "Chains=1 のためチェーン間 R-hat は計算されません（Chains=2 以上で実行してください）。",
            "df": pd.DataFrame(),
        }

    idata = az.from_dict(posterior=posterior_dict)

    # var_names は存在するものだけ渡す（存在しない名前があると az.summary が失敗するため）
    if var_names:
        target_vars = [v for v in var_names if v in idata.posterior.data_vars]
    else:
        preferred = [
            "mu_tau", "sigma_tau",
            "mu_alpha", "sigma_alpha",
            "mu_beta1", "sigma_beta1",
            "mu_delta", "sigma_delta",
            "sigma_y", "tau",
        ]
        target_vars = [v for v in preferred if v in idata.posterior.data_vars] or list(idata.posterior.data_vars)

    summary_df = az.summary(idata, var_names=target_vars, round_to=4)
    summary_df = summary_df.reset_index()
    if "index" in summary_df.columns:
        summary_df = summary_df.rename(columns={"index": "param"})
    elif summary_df.columns[0] != "param":
        summary_df = summary_df.rename(columns={summary_df.columns[0]: "param"})

    # ArviZ バージョン差を吸収（r_hat / rhat）
    rhat_col = next((c for c in ("r_hat", "rhat") if c in summary_df.columns), None)
    ess_bulk_col = next((c for c in ("ess_bulk", "ess_mean") if c in summary_df.columns), None)

    rhat_vals = pd.to_numeric(summary_df[rhat_col], errors="coerce") if rhat_col else pd.Series(dtype=float)
    ess_vals = pd.to_numeric(summary_df[ess_bulk_col], errors="coerce") if ess_bulk_col else pd.Series(dtype=float)

    max_rhat = float(rhat_vals.max()) if rhat_vals.notna().any() else np.nan
    min_ess_bulk = float(ess_vals.min()) if ess_vals.notna().any() else np.nan
    n_rhat_gt_105 = int((rhat_vals > 1.05).sum()) if rhat_vals.notna().any() else 0

    return {
        "max_rhat": max_rhat,
        "min_ess_bulk": min_ess_bulk,
        "n_rhat_gt_105": n_rhat_gt_105,
        "n_chains": n_chains,
        "rhat_col": rhat_col,
        "reason": "",
        "df": summary_df,
    }


st.set_page_config(page_title="Multi-Site Annual BreakPoint", layout="wide")
st.title("Multi-Site Annual BreakPoint Analysis (Shared Loader)")

uploaded = st.sidebar.file_uploader("CSV (substance, site, year, concentration)", type=["csv"])
if not uploaded:
    st.info("左サイドバーからCSVを読み込んでください。")
    st.stop()

df_all = load_data_shared(uploaded)

# 1. 物質・変換・年次集計ルール
substances = sorted(df_all["substance"].dropna().unique().tolist())
substance = st.sidebar.selectbox("対象物質", substances)
transform = st.sidebar.selectbox("変換方法", TRANSFORM_OPTIONS, index=0)
agg_method = st.sidebar.selectbox("同一年・同一地点の集約", ["median", "mean", "geomean"])
min_years = st.sidebar.slider("地点ごとの最低年数", min_value=5, max_value=30, value=10)

sub_df = df_all[df_all["substance"] == substance].copy()
sub_df["year"] = pd.to_numeric(sub_df["year"], errors="coerce")
sub_df = sub_df.dropna(subset=["year", "concentration_sub"])
sub_df["year"] = sub_df["year"].astype(int)

if agg_method == "geomean":
    pos = sub_df[sub_df["concentration_sub"] > 0].copy()
    pos["log_val"] = np.log(pos["concentration_sub"])
    annual_df = (
        pos.groupby(["site", "year"], as_index=False)["log_val"]
        .mean()
        .assign(conc_annual=lambda d: np.exp(d["log_val"]))
        .drop(columns=["log_val"])
    )
else:
    annual_df = (
        sub_df.groupby(["site", "year"], as_index=False)["concentration_sub"]
        .agg(agg_method)
        .rename(columns={"concentration_sub": "conc_annual"})
    )

annual_df["y_trans"] = apply_transform(annual_df["conc_annual"], transform)
annual_df = annual_df.dropna(subset=["y_trans"])

# 地点ごとの年数フィルタ
site_counts = annual_df.groupby("site")["year"].nunique()
valid_sites = site_counts[site_counts >= min_years].index.tolist()

selected_sites = st.multiselect(
    "解析対象地点（最低年数を満たす地点）",
    options=sorted(annual_df["site"].unique().tolist()),
    default=valid_sites,
)

work_df = annual_df[annual_df["site"].isin(selected_sites)].copy()
if work_df.empty:
    st.warning("条件を満たすデータがありません。")
    st.stop()

# 2. 1-Break 点推定（最小二乗グリッド探索：依存追加なしで即動作確認用）
def fit_single_breakpoint(years: np.ndarray, y: np.ndarray, min_seg: int = 3):
    order = np.argsort(years)
    x = years[order].astype(float)
    y = y[order].astype(float)
    n = len(x)
    if n < min_seg * 2:
        return None

    best = None
    # 候補点は実際の観測年（両端の min_seg 点は除外）
    candidates = x[min_seg : n - min_seg]
    for bp in candidates:
        hinge = np.maximum(0.0, x - bp)
        X = np.column_stack([np.ones(n), x, hinge])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ beta
        rss = float(np.sum((y - pred) ** 2))
        if best is None or rss < best["rss"]:
            best = {
                "bp_year": int(bp),
                "rss": rss,
                "intercept": float(beta[0]),
                "slope1": float(beta[1]),
                "slope2_diff": float(beta[1] + beta[2]),
                "x": x,
                "pred": pred,
            }
    return best



# NumPyro での階層ベイズ 1-Break モデル用のデータ整形関数

def build_annual_panel_arrays(annual_df: pd.DataFrame):
    """
    annual_df: columns = ['site', 'year', 'y_trans']
    年次パネルデータ（不均衡・欠測あり可）を NumPyro 用の long-format 配列へ変換する。
    """
    df = annual_df.dropna(subset=["site", "year", "y_trans"]).copy()
    df["site"] = df["site"].astype(str)
    df["year"] = df["year"].astype(int)

    sites = sorted(df["site"].unique().tolist())
    site_to_idx = {s: i for i, s in enumerate(sites)}

    year_min = int(df["year"].min())
    year_max = int(df["year"].max())

    site_idx = df["site"].map(site_to_idx).to_numpy(dtype=np.int32)
    # 基準年からの経過年数（数値安定化のためスケーリングしてもよい）
    x = (df["year"] - year_min).to_numpy(dtype=np.float32)
    y = df["y_trans"].to_numpy(dtype=np.float32)

    return {
        "site_idx": jnp.asarray(site_idx),
        "x": jnp.asarray(x),
        "y": jnp.asarray(y),
        "n_sites": len(sites),
        "sites": sites,
        "year_min": year_min,
        "year_max": year_max,
    }

#   
def normalize_site_id(val) -> str:
    """14.0 / '14.0' / ' 14 ' などを '14' に正規化する。欠損は 'UnknownSite'。"""
    if pd.isna(val):
        return "UnknownSite"
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return "UnknownSite"
    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except (ValueError, TypeError):
        pass
    return s

def load_site_master(master_file) -> pd.DataFrame:
    """地点マスタCSV（site_id, site_name, water_area）を読み込み正規化する。"""
    master = None
    for enc in ("utf-8-sig", "utf-8", "cp932"):
        try:
            master_file.seek(0)
            master = pd.read_csv(master_file, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if master is None:
        raise ValueError("地点マスタCSVの文字コードを判定できませんでした。")

    master.columns = [str(c).strip() for c in master.columns]
    lower_map = {c.lower(): c for c in master.columns}

    id_col = next((lower_map[k] for k in ("site_id", "site", "id", "地点id", "地点コード") if k in lower_map), None)
    if id_col is None:
        raise ValueError(f"地点ID列が見つかりません: {list(master.columns)}")

    rename_map = {id_col: "site_id"}
    for alias, target in [
        ("site_name", "site_name"), ("地点名", "site_name"), ("名称", "site_name"),
        ("water_area", "water_area"), ("水域名", "water_area"), ("海域", "water_area"), ("水域", "water_area"),
    ]:
        if alias in lower_map and target not in rename_map.values():
            rename_map[lower_map[alias]] = target

    master = master.rename(columns=rename_map).copy()
    master["site_id"] = master["site_id"].apply(normalize_site_id)
    if "site_name" not in master.columns:
        master["site_name"] = master["site_id"]
    if "water_area" not in master.columns:
        master["water_area"] = ""

    return master[["site_id", "site_name", "water_area"]].drop_duplicates(subset=["site_id"])


def attach_site_metadata(
    df: pd.DataFrame,
    master_df: pd.DataFrame | None = None,
    fallback_map: dict[str, dict[str, str]] | None = None,
    label_style: str = "area_name_id",
) -> pd.DataFrame:
    """
    df の site 列を正規化し、地点名・水域名・描画ラベルを付与する。
    label_style: 'area_name_id' | 'name_only' | 'id_name'
    """
    out = df.copy()
    out["site_id"] = out["site"].apply(normalize_site_id)

    if master_df is not None and not master_df.empty:
        out = out.merge(master_df, on="site_id", how="left")
    else:
        out["site_name"] = np.nan
        out["water_area"] = np.nan

    if fallback_map:
        fb_id = out["site_id"].map(lambda k: (fallback_map.get(k) or {}).get("site_name"))
        fb_area = out["site_id"].map(lambda k: (fallback_map.get(k) or {}).get("water_area"))
        out["site_name"] = out["site_name"].fillna(fb_id)
        out["water_area"] = out["water_area"].fillna(fb_area)

    out["site_name"] = out["site_name"].fillna(out["site_id"]).astype(str).str.strip()
    out["water_area"] = out["water_area"].fillna("").astype(str).str.strip()

    def _make_label(row):
        sid, sname, area = row["site_id"], row["site_name"], row["water_area"]
        if label_style == "name_only":
            return sname
        if label_style == "id_name":
            return f"{sid}: {sname}" if sname != sid else sid
        if area and sname != sid:
            return f"[{area}] {sname} ({sid})"
        if area:
            return f"[{area}] {sid}"
        return f"{sname} ({sid})" if sname != sid else sid

    out["site_label"] = out.apply(_make_label, axis=1)
    return out



# 暫定のフォールバック辞書（マスタ未読込時や一部ID欠損時の保険）
DEFAULT_SITE_MAP = {
    # "14": {"site_name": "東京湾奥", "water_area": "東京湾"},
    # "16": {"site_name": "大阪湾", "water_area": "瀬戸内海"},
}

master_upload = st.sidebar.file_uploader("地点マスタCSV (site_id, site_name, water_area)", type=["csv"])
master_df = load_site_master(master_upload) if master_upload else None

label_style = st.sidebar.selectbox(
    "グラフ・表の地点表示",
    options=["area_name_id", "id_name", "name_only"],
    index=0,
)

df_all = attach_site_metadata(df_all, master_df=master_df, fallback_map=DEFAULT_SITE_MAP, label_style=label_style)

# マスタ未登録のIDを警告表示（紐づけ漏れを即発見）
unmapped_ids = sorted(
    df_all.loc[df_all["site_name"] == df_all["site_id"], "site_id"].unique().tolist()
)
if unmapped_ids:
    st.sidebar.warning(f"マスタ未登録の地点ID: {', '.join(unmapped_ids[:10])}")

# 以降の集計・描画・session_state キーは site_id（一意キー）を軸にし、表示に site_label を使う
# 階層ベイズ 1-Break モデル（多地点・年次データ向け）

def hierarchical_breakpoint_model(
    site_idx,
    x,
    y=None,
    n_sites: int = 1,
    x_min: float = 0.0,
    x_max: float = 20.0,
    margin: float = 2.0,
    use_soft_hinge: bool = False,
    softness: float = 2.0,
):
    """
    多地点・年次データ向け 階層ベイズ 1-Break モデル
    - 各地点 i に切片 alpha_i, 傾き1 beta1_i, 傾き変化量 delta_beta_i, 変化点 tau_i を付与
    - tau_i は全体平均 mu_tau と地点間ばらつき sigma_tau の階層事前分布に従う
    """
    # 1. 全体（ハイパー）事前分布
    mu_alpha = numpyro.sample("mu_alpha", dist.Normal(jnp.mean(y) if y is not None else 0.0, 5.0))
    sigma_alpha = numpyro.sample("sigma_alpha", dist.HalfNormal(2.0))

    mu_beta1 = numpyro.sample("mu_beta1", dist.Normal(0.0, 1.0))
    sigma_beta1 = numpyro.sample("sigma_beta1", dist.HalfNormal(0.5))

    mu_delta = numpyro.sample("mu_delta", dist.Normal(0.0, 1.0))
    sigma_delta = numpyro.sample("sigma_delta", dist.HalfNormal(0.5))

    # 変化点 τ の階層構造（端から margin 年は除外して識別性を確保）
    low_tau = float(x_min + margin)
    high_tau = float(x_max - margin)
    mid_tau = 0.5 * (low_tau + high_tau)
    span_tau = max(1.0, 0.25 * (high_tau - low_tau))

    mu_tau = numpyro.sample("mu_tau", dist.TruncatedNormal(mid_tau, span_tau, low=low_tau, high=high_tau))
    sigma_tau = numpyro.sample("sigma_tau", dist.HalfNormal(max(1.0, 0.15 * (high_tau - low_tau))))

    # 観測ノイズ（地点共通 or 地点別にしたければ plate("site", n_sites) 内に移動）
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(1.0))

    # 2. 地点レベルのパラメータ（非中心化）
    with numpyro.plate("site", n_sites):
        alpha_raw = numpyro.sample("alpha_raw", dist.Normal(0.0, 1.0))
        beta1_raw = numpyro.sample("beta1_raw", dist.Normal(0.0, 1.0))
        delta_raw = numpyro.sample("delta_raw", dist.Normal(0.0, 1.0))
        tau_raw = numpyro.sample("tau_raw", dist.Normal(0.0, 1.0))

        alpha = numpyro.deterministic("alpha", mu_alpha + sigma_alpha * alpha_raw)
        beta1 = numpyro.deterministic("beta1", mu_beta1 + sigma_beta1 * beta1_raw)
        delta_beta = numpyro.deterministic("delta_beta", mu_delta + sigma_delta * delta_raw)
        beta2 = numpyro.deterministic("beta2", beta1 + delta_beta)

        tau = numpyro.deterministic(
            "tau",
            jnp.clip(mu_tau + sigma_tau * tau_raw, low_tau, high_tau),
        )

    # 3. 観測モデル（折れ線回帰）
    tau_obs = tau[site_idx]
    diff = x - tau_obs
    if use_soft_hinge:
        hinge = jax.nn.softplus(softness * diff) / softness
    else:
        hinge = jnp.maximum(0.0, diff)

    mu = alpha[site_idx] + beta1[site_idx] * x + delta_beta[site_idx] * hinge

    with numpyro.plate("obs", len(x)):
        numpyro.sample("y", dist.Normal(mu, sigma_y), obs=y)


def fit_hierarchical_breakpoint(
    annual_df: pd.DataFrame,
    num_warmup: int = 1000,
    num_samples: int = 1500,
    num_chains: int = 2,
    seed: int = 42,
    margin_years: float = 2.0,
    use_soft_hinge: bool = False,
):
    data = build_annual_panel_arrays(annual_df)
    x_min = float(data["x"].min())
    x_max = float(data["x"].max())

    kernel = NUTS(hierarchical_breakpoint_model, target_accept_prob=0.9)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    rng_key = jax.random.PRNGKey(seed)
    mcmc.run(
        rng_key,
        site_idx=data["site_idx"],
        x=data["x"],
        y=data["y"],
        n_sites=data["n_sites"],
        x_min=x_min,
        x_max=x_max,
        margin=margin_years,
        use_soft_hinge=use_soft_hinge,
    )

    #conv = compute_convergence_summary(mcmc)
    conv = compute_convergence_summary(mcmc, num_chains_expected=int(num_chains))
    """
    st.session_state["bayes_fit_result"] = {
        "samples": samples,
        "data": data_panel,
        "global_summary": global_summary,
        "site_summary_df": pd.DataFrame(site_rows),
        "divergences": divergences,
        "convergence": conv,
    }
    """



    ########################################
    
    samples = mcmc.get_samples()
    year_min = data["year_min"]

    # 全体 τ のサマリー（西暦換算）
    mu_tau_year = year_min + np.asarray(samples["mu_tau"])
    global_summary = {
        "mu_tau_year_mean": float(np.mean(mu_tau_year)),
        "mu_tau_year_q025": float(np.quantile(mu_tau_year, 0.025)),
        "mu_tau_year_q975": float(np.quantile(mu_tau_year, 0.975)),
        "sigma_tau_years": float(np.mean(samples["sigma_tau"])),
        "sigma_y": float(np.mean(samples["sigma_y"])),
    }

    # 地点別 τi, 傾き1, 傾き2 のサマリー
    tau_samples = np.asarray(samples["tau"])         # (draws, n_sites)
    b1_samples = np.asarray(samples["beta1"])        # (draws, n_sites)
    b2_samples = np.asarray(samples["beta2"])        # (draws, n_sites)

    site_rows = []
    for i, site in enumerate(data["sites"]):
        t_yr = year_min + tau_samples[:, i]
        site_rows.append({
            "site": site,
            "tau_year_mean": float(np.mean(t_yr)),
            "tau_year_q025": float(np.quantile(t_yr, 0.025)),
            "tau_year_median": float(np.quantile(t_yr, 0.50)),
            "tau_year_q975": float(np.quantile(t_yr, 0.975)),
            "slope1_mean": float(np.mean(b1_samples[:, i])),
            "slope2_mean": float(np.mean(b2_samples[:, i])),
            "delta_slope_mean": float(np.mean(b2_samples[:, i] - b1_samples[:, i])),
            "prob_slope_decreased": float(np.mean(b2_samples[:, i] < b1_samples[:, i])),
            "prob_slope2_negative": float(np.mean(b2_samples[:, i] < 0.0)),
            "prob_slope_flattened_or_up": float(np.mean(b2_samples[:, i] > b1_samples[:, i])),
        })

    site_summary_df = pd.DataFrame(site_rows)
    return {
        "mcmc": mcmc,
        "samples": samples,
        "data": data,
        "global_summary": global_summary,
        "site_summary_df": site_summary_df,
    }

#def compute_site_posterior_curves(fit_result: dict, grid_step: float = 0.5) -> pd.DataFrame:
def compute_site_posterior_curves(
    fit_result: dict,
    grid_step: float = 0.5,
    use_soft_hinge: bool = False,
    softness: float = 2.0,
) -> pd.DataFrame:
    samples = fit_result["samples"]
    data = fit_result["data"]
    year_min = data["year_min"]
    year_max = data["year_max"]

    x_grid = np.arange(0.0, float(year_max - year_min) + 1e-9, grid_step, dtype=np.float32)
    years_grid = year_min + x_grid

    alpha = np.asarray(samples["alpha"])       # (draws, n_sites)
    beta1 = np.asarray(samples["beta1"])       # (draws, n_sites)
    delta = np.asarray(samples["delta_beta"])  # (draws, n_sites)
    tau = np.asarray(samples["tau"])           # (draws, n_sites)

    out = []
    for i, site in enumerate(data["sites"]):
        # (draws, 1) - (draws, 1) -> broadcast over (grid,)
        #hinge = np.maximum(0.0, x_grid[None, :] - tau[:, i : i + 1])
        diff = x_grid[None, :] - tau[:, i:i+1]

        if use_soft_hinge:
            hinge = np.logaddexp(0.0, softness * diff) / softness
        else:
            hinge = np.maximum(0.0, diff)


        mu_draws = (
            alpha[:, i : i + 1]
            + beta1[:, i : i + 1] * x_grid[None, :]
            + delta[:, i : i + 1] * hinge
        )
        out.append(pd.DataFrame({
            "site": site,
            "year": years_grid,
            "mu_mean": np.mean(mu_draws, axis=0),
            "mu_q025": np.quantile(mu_draws, 0.025, axis=0),
            "mu_q975": np.quantile(mu_draws, 0.975, axis=0),
        }))
    return pd.concat(out, ignore_index=True)

rows = []
fig, ax = plt.subplots(figsize=(10, 5))

for site, g in work_df.groupby("site"):
    yrs = g["year"].to_numpy()
    vals = g["y_trans"].to_numpy()
    ax.plot(yrs, vals, marker="o", alpha=0.65, label=f"{site} (n={len(g)})")

    fit = fit_single_breakpoint(yrs, vals, min_seg=3)
    if fit is not None:
        ax.plot(fit["x"], fit["pred"], linestyle="--", linewidth=1.5)
        rows.append({
            "site": site,
            "n_years": len(g),
            "year_min": int(yrs.min()),
            "year_max": int(yrs.max()),
            "bp_year": fit["bp_year"],
            "slope_before": round(fit["slope1"], 4),
            "slope_after": round(fit["slope2_diff"], 4),
            "rss": round(fit["rss"], 4),
        })

ax.set_title(f"{substance} — Multi-Site Annual Trend & 1-Break Fit ({transform})")
ax.set_xlabel("Year")
ax.set_ylabel(f"{transform}(concentration)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
st.pyplot(fig)

st.subheader("地点別 BreakPoint 推定サマリー")
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

ols_df = pd.DataFrame(rows)
ols_pred_rows = []
for site, g in work_df.groupby("site"):
    yrs = g["year"].to_numpy()
    vals = g["y_trans"].to_numpy()
    fit = fit_single_breakpoint(yrs, vals, min_seg=3)
    if fit is not None:
        for x_val, p_val in zip(fit["x"], fit["pred"]):
            ols_pred_rows.append({
                "substance": substance,
                "transform": transform,
                "site": site,
                "year": int(x_val),
                "ols_pred": float(p_val),
                "bp_year": int(fit["bp_year"]),
            })

c1, c2 = st.columns(2)
with c1:
    st.download_button(
        "OLSサマリーをCSV保存",
        data=_to_csv_bytes(ols_df),
        file_name=f"ols_summary_{clean_name(substance)}_{transform}.csv",
        mime="text/csv",
        key=f"dl_ols_sum_{clean_name(substance)}_{transform}",
    )
with c2:
    if ols_pred_rows:
        st.download_button(
            "OLS折れ線図データをCSV保存",
            data=_to_csv_bytes(pd.DataFrame(ols_pred_rows)),
            file_name=f"ols_curve_{clean_name(substance)}_{transform}.csv",
            mime="text/csv",
            key=f"dl_ols_curve_{clean_name(substance)}_{transform}",
        )

# --- 3. 階層ベイズ（NumPyro）実行セクション ---
st.divider()
st.subheader("階層ベイズ 1-Break モデル（多地点・年次）")

if "bayes_fit_result" not in st.session_state:
    st.session_state["bayes_fit_result"] = None
if "bayes_fit_key" not in st.session_state:
    st.session_state["bayes_fit_key"] = None

col_b1, col_b2, col_b3, col_b4 = st.columns(4)
with col_b1:
    num_warmup = st.number_input("Warmup", min_value=200, max_value=3000, value=600, step=100, key="bayes_warmup")
with col_b2:
    num_samples = st.number_input("Samples", min_value=300, max_value=5000, value=800, step=100, key="bayes_samples")
with col_b3:
    num_chains = st.selectbox("Chains", options=[1, 2, 4], index=0, key="bayes_chains")
with col_b4:
    use_soft_hinge = st.checkbox("Soft Hinge (収束安定化)", value=True, key="bayes_soft_hinge")

current_key = (
    substance,
    transform,
    agg_method,
    tuple(sorted(selected_sites)),
    int(num_warmup),
    int(num_samples),
    int(num_chains),
    bool(use_soft_hinge),
)

run_bayes = st.button("階層ベイズを実行", type="primary", key="run_bayes_btn")

if run_bayes:
    if len(selected_sites) < 2:
        st.warning("階層ベイズは 2 地点以上を選択すると効果が分かりやすいです。")
    with st.spinner("NumPyro NUTS でサンプリング中..."):
        # Windows環境での安定化: num_chains=1 は sequential、複数時は環境に合わせて調整
        chain_method = "sequential" if int(num_chains) > 1 else "vectorized"
        mcmc_kernel = NUTS(hierarchical_breakpoint_model, target_accept_prob=0.9)
        data_panel = build_annual_panel_arrays(work_df)
        x_min_p = float(data_panel["x"].min())
        x_max_p = float(data_panel["x"].max())

        mcmc = MCMC(
            mcmc_kernel,
            num_warmup=int(num_warmup),
            num_samples=int(num_samples),
            num_chains=int(num_chains),
            chain_method=chain_method,
            progress_bar=False,
        )
        mcmc.run(
            jax.random.PRNGKey(42),
            site_idx=data_panel["site_idx"],
            x=data_panel["x"],
            y=data_panel["y"],
            n_sites=data_panel["n_sites"],
            x_min=x_min_p,
            x_max=x_max_p,
            margin=2.0,
            use_soft_hinge=bool(use_soft_hinge),
        )

        samples = mcmc.get_samples()
        year_min = data_panel["year_min"]
        mu_tau_year = year_min + np.asarray(samples["mu_tau"])
        global_summary = {
            "mu_tau_year_mean": float(np.mean(mu_tau_year)),
            "mu_tau_year_q025": float(np.quantile(mu_tau_year, 0.025)),
            "mu_tau_year_q975": float(np.quantile(mu_tau_year, 0.975)),
            "sigma_tau_years": float(np.mean(samples["sigma_tau"])),
            "sigma_y": float(np.mean(samples["sigma_y"])),
        }

        tau_samples = np.asarray(samples["tau"])
        b1_samples = np.asarray(samples["beta1"])
        b2_samples = np.asarray(samples["beta2"])
        site_rows = []
        for i, s in enumerate(data_panel["sites"]):
            t_yr = year_min + tau_samples[:, i]
            site_rows.append({
                "site": s,
                "tau_year_mean": float(np.mean(t_yr)),
                "tau_year_q025": float(np.quantile(t_yr, 0.025)),
                "tau_year_median": float(np.quantile(t_yr, 0.50)),
                "tau_year_q975": float(np.quantile(t_yr, 0.975)),
                "slope1_mean": float(np.mean(b1_samples[:, i])),
                "slope2_mean": float(np.mean(b2_samples[:, i])),
                "delta_slope_mean": float(np.mean(b2_samples[:, i] - b1_samples[:, i])),
                "prob_slope_decreased": float(np.mean(b2_samples[:, i] < b1_samples[:, i])),
                "prob_slope2_negative": float(np.mean(b2_samples[:, i] < 0.0)),
                "prob_slope_flattened_or_up": float(np.mean(b2_samples[:, i] > b1_samples[:, i])),
            })

        # 収束診断（divergences）
        extra = mcmc.get_extra_fields()
        divergences = int(np.sum(extra.get("diverging", np.zeros(1))))

        #conv = compute_convergence_summary(mcmc)
        conv = compute_convergence_summary(mcmc, num_chains_expected=int(num_chains))

        # 1-Break モデルの InferenceData（log_likelihood付き）を作成
        break_kwargs = dict(
            site_idx=data_panel["site_idx"],
            x=data_panel["x"],
            y=data_panel["y"],
            n_sites=data_panel["n_sites"],
            x_min=x_min_p,
            x_max=x_max_p,
            margin=2.0,
            use_soft_hinge=bool(use_soft_hinge),
        )
        idata_break = make_idata_with_ll(mcmc, hierarchical_breakpoint_model, break_kwargs)

        st.session_state["bayes_fit_result"] = {
            "samples": samples,
            "data": data_panel,
            "global_summary": global_summary,
            "site_summary_df": pd.DataFrame(site_rows),
            "divergences": divergences,
            "convergence": conv,
            "use_soft_hinge": bool(use_soft_hinge),
            "softness": 2.0,
            "idata_break": idata_break,  # ← 追加
        }

        st.session_state["bayes_fit_key"] = current_key


res = st.session_state.get("bayes_fit_result")
is_stale = (res is not None) and (st.session_state.get("bayes_fit_key") != current_key)

if is_stale:
    st.warning("選択条件が変更されています。最新の条件で反映するには「階層ベイズを実行」を再押下してください。")


if res is not None:
    st.divider()
    st.markdown("**モデル比較：1-Break（変化点あり） vs Linear（変化点なし）**")

    if st.button("線形モデルと比較（LOO / WAIC）", key="run_linear_cmp_btn", disabled=is_stale):
        with st.spinner("階層線形モデルをサンプリングし、LOO/WAIC を計算中..."):
            data_panel = res["data"]
            chain_method = "sequential" if int(num_chains) > 1 else "vectorized"

            # 線形モデルの MCMC 実行
            linear_kernel = NUTS(hierarchical_linear_model, target_accept_prob=0.9)
            mcmc_linear = MCMC(
                linear_kernel,
                num_warmup=int(num_warmup),
                num_samples=int(num_samples),
                num_chains=int(num_chains),
                chain_method=chain_method,
                progress_bar=False,
            )
            linear_kwargs = dict(
                site_idx=data_panel["site_idx"],
                x=data_panel["x"],
                y=data_panel["y"],
                n_sites=data_panel["n_sites"],
            )
            mcmc_linear.run(jax.random.PRNGKey(42), **linear_kwargs)

            # mcmc_linear.run(...) の直後
            lin_samples = mcmc_linear.get_samples()
            mu_b1 = np.asarray(lin_samples["mu_beta1"])
            q025, q50, q975 = np.quantile(mu_b1, [0.025, 0.50, 0.975])
            prob_dec = float(np.mean(mu_b1 < 0.0))

            st.markdown("**線形モデルの全体傾き (`mu_beta1`)**")
            l1, l2, l3 = st.columns(3)
            l1.metric("全体傾き mean", f"{float(np.mean(mu_b1)):.4f}")
            l2.metric("95% CI", f"{q025:.4f} – {q975:.4f}")
            l3.metric("P(傾き < 0)", f"{prob_dec:.1%}")

            # ここで idata_break と idata_linear が定義される
            idata_break = res["idata_break"]
            idata_linear = make_idata_with_ll(mcmc_linear, hierarchical_linear_model, linear_kwargs)

            cmp_loo = az.compare(
                {
                    "1-Break (hierarchical)": idata_break,
                    "Linear (hierarchical)": idata_linear,
                },
                ic="loo",
            )
            st.session_state["bayes_cmp_loo"] = cmp_loo

    cmp_loo = st.session_state.get("bayes_cmp_loo")
    if cmp_loo is not None:
        st.dataframe(cmp_loo, use_container_width=True)

    if st.session_state.get("bayes_fit_key") != current_key:
        st.info("選択条件が変更されています。最新の条件で反映するには「階層ベイズを実行」を再押下してください。")

    g = res["global_summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("全体 μ_τ (年)", f"{g['mu_tau_year_mean']:.1f}")
    m2.metric("95% CI", f"{g['mu_tau_year_q025']:.1f}–{g['mu_tau_year_q975']:.1f}")
    m3.metric("地点間 σ_τ (年)", f"{g['sigma_tau_years']:.2f}")
    m4.metric("Divergences", f"{res['divergences']}")


    conv = res.get("convergence") or {}
    conv_df = conv.get("df", pd.DataFrame())
    conv_reason = conv.get("reason", "")

    st.markdown("**MCMC 収束診断（R-hat / ESS）**")
    if conv_reason:
        st.caption(conv_reason)

    if conv_df is not None and not conv_df.empty:
        c1, c2, c3 = st.columns(3)
        max_rhat = conv.get("max_rhat", np.nan)
        min_ess = conv.get("min_ess_bulk", np.nan)
        n_bad = conv.get("n_rhat_gt_105", 0)

        c1.metric("Max R-hat", f"{max_rhat:.4f}" if np.isfinite(max_rhat) else "N/A")
        c2.metric("Min ESS (bulk)", f"{min_ess:.0f}" if np.isfinite(min_ess) else "N/A")
        c3.metric("R-hat > 1.05 件数", f"{n_bad}")

        if np.isfinite(max_rhat) and n_bad > 0:
            st.warning("R-hat > 1.05 のパラメータがあります。Warmup/Samples の増加や `Soft Hinge` 有効化を検討してください。")

        with st.expander("パラメータ別 R-hat / ESS 詳細表", expanded=True):
            st.dataframe(conv_df, use_container_width=True, hide_index=True)
            st.download_button(
                "収束診断CSVを保存",
                data=conv_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"mcmc_convergence_{clean_name(substance)}_{transform}.csv",
                mime="text/csv",
                key=f"dl_conv_{clean_name(substance)}_{transform}",
            )
    else:
        st.info("R-hat / ESS 表が未生成です。`Chains >= 2` で「階層ベイズを実行」を押し直してください。")

    # 事後予測曲線（95% CI）
    #curves_df = compute_site_posterior_curves(res, grid_step=0.5)
    curves_df = compute_site_posterior_curves(
    res,
    grid_step=0.5,
    use_soft_hinge=bool(res.get("use_soft_hinge", use_soft_hinge)),
    softness=float(res.get("softness", 2.0)),
    )
    fig_b, ax_b = plt.subplots(figsize=(10.5, 5.0))
    for s, g_curve in curves_df.groupby("site"):
        obs_s = work_df[work_df["site"] == s].sort_values("year")
        ax_b.scatter(obs_s["year"], obs_s["y_trans"], s=25, alpha=0.7, label=f"{s} (obs)")
        ax_b.plot(g_curve["year"], g_curve["mu_mean"], linewidth=1.8)
        ax_b.fill_between(g_curve["year"], g_curve["mu_q025"], g_curve["mu_q975"], alpha=0.14)

    ax_b.axvline(g["mu_tau_year_mean"], color="crimson", linestyle="--", linewidth=1.5, label="Global μ_τ")
    ax_b.set_title(f"{substance} — Hierarchical Bayesian 1-Break ({transform})")
    ax_b.set_xlabel("Year")
    ax_b.set_ylabel(f"{transform}(concentration)")
    ax_b.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax_b.grid(alpha=0.3)
    fig_b.tight_layout()
    st.pyplot(fig_b)

    # 地点別 τ_i フォレストプロット
    df_s = res["site_summary_df"].sort_values("tau_year_median").reset_index(drop=True)
    fig_f, ax_f = plt.subplots(figsize=(8.5, max(3.0, 0.45 * len(df_s) + 1.2)))
    y_pos = np.arange(len(df_s))
    xerr_low = df_s["tau_year_median"] - df_s["tau_year_q025"]
    xerr_high = df_s["tau_year_q975"] - df_s["tau_year_median"]
    ax_f.errorbar(
        df_s["tau_year_median"],
        y_pos,
        xerr=[xerr_low, xerr_high],
        fmt="o",
        capsize=4,
        linewidth=1.5,
    )
    ax_f.axvspan(g["mu_tau_year_q025"], g["mu_tau_year_q975"], color="crimson", alpha=0.12, label="Global μ_τ 95% CI")
    ax_f.axvline(g["mu_tau_year_mean"], color="crimson", linestyle="--", linewidth=1.2)
    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels(df_s["site"])
    ax_f.set_xlabel("BreakPoint Year (τ_i, 95% CI)")
    ax_f.set_title(f"{substance} — Site-Level BreakPoint Forest Plot")
    ax_f.legend(loc="best", fontsize=8)
    ax_f.grid(axis="x", alpha=0.3)
    fig_f.tight_layout()
    st.pyplot(fig_f)

    st.dataframe(res["site_summary_df"], use_container_width=True, hide_index=True)

    curves_csv_df = _build_posterior_curves_csv_df(curves_df, substance, transform)
    forest_csv_df = _build_forest_csv_df(res["site_summary_df"], g, substance)
    obs_csv_df = work_df[["site", "year", "conc_annual", "y_trans"]].copy()
    obs_csv_df.insert(0, "transform", transform)
    obs_csv_df.insert(0, "substance", substance)

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.download_button(
            "事後曲線CSV",
            data=_to_csv_bytes(curves_csv_df),
            file_name=f"bayes_curves_{clean_name(substance)}_{transform}.csv",
            mime="text/csv",
            key=f"dl_bayes_curves_{clean_name(substance)}_{transform}",
        )
    with b2:
        st.download_button(
            "観測値CSV",
            data=_to_csv_bytes(obs_csv_df),
            file_name=f"obs_annual_{clean_name(substance)}_{transform}.csv",
            mime="text/csv",
            key=f"dl_obs_annual_{clean_name(substance)}_{transform}",
        )
    with b3:
        st.download_button(
            "フォレスト図CSV",
            data=_to_csv_bytes(forest_csv_df),
            file_name=f"bayes_forest_{clean_name(substance)}_{transform}.csv",
            mime="text/csv",
            key=f"dl_bayes_forest_{clean_name(substance)}_{transform}",
        )
    with b4:
        st.download_button(
            "地点別サマリーCSV",
            data=_to_csv_bytes(res["site_summary_df"]),
            file_name=f"bayes_site_summary_{clean_name(substance)}_{transform}.csv",
            mime="text/csv",
            key=f"dl_bayes_site_{clean_name(substance)}_{transform}",
        )



## 1-Break モデルのヘルパー関数
def _hinge(x, tau, use_soft_hinge: bool = True, softness: float = 2.0):
    diff = x - tau
    if use_soft_hinge:
        return jax.nn.softplus(softness * diff) / softness
    return jnp.maximum(0.0, diff)

def shared_tau_breakpoint_model(
    site_idx,
    x,
    y=None,
    n_sites: int = 1,
    x_min: float = 0.0,
    x_max: float = 20.0,
    margin: float = 2.0,
    use_soft_hinge: bool = True,
    softness: float = 2.0,
):
    """モデルA: 全地点で共通の変化点 tau を持つ 1-Break モデル（切片・傾きは地点別）"""
    mu_alpha = numpyro.sample(
        "mu_alpha", dist.Normal(jnp.mean(y) if y is not None else 0.0, 5.0)
    )
    sigma_alpha = numpyro.sample("sigma_alpha", dist.HalfNormal(2.0))

    mu_beta1 = numpyro.sample("mu_beta1", dist.Normal(0.0, 1.0))
    sigma_beta1 = numpyro.sample("sigma_beta1", dist.HalfNormal(0.5))

    mu_delta = numpyro.sample("mu_delta", dist.Normal(0.0, 1.0))
    sigma_delta = numpyro.sample("sigma_delta", dist.HalfNormal(0.5))

    low_tau = float(x_min + margin)
    high_tau = float(x_max - margin)
    mid_tau = 0.5 * (low_tau + high_tau)
    span_tau = max(1.0, 0.25 * (high_tau - low_tau))

    # 全地点共通の tau
    tau = numpyro.sample(
        "tau", dist.TruncatedNormal(mid_tau, span_tau, low=low_tau, high=high_tau)
    )
    sigma_y = numpyro.sample("sigma_y", dist.HalfNormal(1.0))

    with numpyro.plate("site", n_sites):
        alpha_raw = numpyro.sample("alpha_raw", dist.Normal(0.0, 1.0))
        beta1_raw = numpyro.sample("beta1_raw", dist.Normal(0.0, 1.0))
        delta_raw = numpyro.sample("delta_raw", dist.Normal(0.0, 1.0))

        alpha = numpyro.deterministic("alpha", mu_alpha + sigma_alpha * alpha_raw)
        beta1 = numpyro.deterministic("beta1", mu_beta1 + sigma_beta1 * beta1_raw)
        delta_beta = numpyro.deterministic("delta_beta", mu_delta + sigma_delta * delta_raw)

    hinge = _hinge(x, tau, use_soft_hinge=use_soft_hinge, softness=softness)
    mu = alpha[site_idx] + beta1[site_idx] * x + delta_beta[site_idx] * hinge

    with numpyro.plate("obs", len(x)):
        numpyro.sample("y", dist.Normal(mu, sigma_y), obs=y)


def _run_mcmc_and_idata(
    model_fn,
    data: dict,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    seed: int,
    margin_years: float,
    use_soft_hinge: bool,
):
    x_min = float(data["x"].min())
    x_max = float(data["x"].max())
    chain_method = "sequential" if num_chains > 1 else "vectorized"

    kernel = NUTS(model_fn, target_accept_prob=0.9)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=False,
    )
    rng_key = jax.random.PRNGKey(seed)
    mcmc.run(
        rng_key,
        site_idx=data["site_idx"],
        x=data["x"],
        y=data["y"],
        n_sites=data["n_sites"],
        x_min=x_min,
        x_max=x_max,
        margin=margin_years,
        use_soft_hinge=use_soft_hinge,
    )

    # 従来の処理との互換性のため、結合済みサンプルも保持
    samples = mcmc.get_samples()

    # ArviZ 用にはチェーン構造を保持
    chain_samples = mcmc.get_samples(group_by_chain=True)

    n_chains = int(num_chains)
    n_draws = int(num_samples)

    # 観測ごとの log_likelihood
    from numpyro.infer import log_likelihood as np_log_likelihood

    ll = np_log_likelihood(
        model_fn,
        samples,
        site_idx=data["site_idx"],
        x=data["x"],
        y=data["y"],
        n_sites=data["n_sites"],
        x_min=x_min,
        x_max=x_max,
        margin=margin_years,
        use_soft_hinge=use_soft_hinge,
    )

    # (chains, draws, observations)
    log_lik_arr = np.asarray(ll["y"]).reshape(
        n_chains, n_draws, -1
    )

    # (chains, draws, ...)
    posterior_dict = {
        k: np.asarray(v)
        for k, v in chain_samples.items()
        if k not in (
            "alpha_raw",
            "beta1_raw",
            "delta_raw",
            "tau_raw",
        )
    }

    observed_dict = {
        "y": np.asarray(data["y"])
    }

    idata = az.from_dict(
        posterior=posterior_dict,
        log_likelihood={"y": log_lik_arr},
        observed_data=observed_dict,
    )
    ################################



    divergences = int(np.sum(mcmc.get_extra_fields().get("diverging", np.zeros(1))))
    return mcmc, samples, idata, divergences

def _select_compare_cols(comp_df: pd.DataFrame, ic_name: str) -> pd.DataFrame:
    preferred = [
        "rank",
        f"elpd_{ic_name}",
        f"p_{ic_name}",
        "elpd_diff",
        f"d_{ic_name}",
        "weight",
        "se",
        "dse",
        "warning",
        "scale",
    ]
    existing = [c for c in preferred if c in comp_df.columns]
    return comp_df[existing].copy()

def _extract_pareto_k_summary(idata, scale: str = "deviance") -> dict:
    """az.loo(idata, pointwise=True) から Pareto k の診断指標を抽出する。"""
    loo_res = az.loo(idata, pointwise=True, scale=scale)
    pk_da = getattr(loo_res, "pareto_k", None)
    if pk_da is None and hasattr(loo_res, "loo_i"):
        pk_da = getattr(loo_res.loo_i, "pareto_k", None)

    if pk_da is None:
        return {
            "max_k": float("nan"),
            "n_gt_05": 0,
            "n_gt_07": 0,
            "n_obs": 0,
            "values": np.array([], dtype=float),
            "warning": bool(getattr(loo_res, "warning", False)),
        }

    pk = np.asarray(pk_da.values if hasattr(pk_da, "values") else pk_da, dtype=float).ravel()
    valid = pk[np.isfinite(pk)]
    return {
        "max_k": float(np.max(valid)) if valid.size else float("nan"),
        "n_gt_05": int(np.sum(valid > 0.5)),
        "n_gt_07": int(np.sum(valid > 0.7)),
        "n_obs": int(valid.size),
        "values": pk,
        "warning": bool(getattr(loo_res, "warning", False) or np.any(valid > 0.7)),
    }

def compare_shared_vs_hierarchical_tau(
    annual_df: pd.DataFrame,
    build_panel_fn,
    hierarchical_model_fn,
    num_warmup: int = 800,
    num_samples: int = 1200,
    num_chains: int = 1,
    seed: int = 42,
    margin_years: float = 2.0,
    use_soft_hinge: bool = True,
):
    """
    同一データに対して「全地点共通 τ」と「階層 τ_i」を推定し、ELPD-LOO / WAIC で比較する。
    """
    data = build_panel_fn(annual_df)

    mcmc_shared, samples_shared, idata_shared, div_shared = _run_mcmc_and_idata(
        shared_tau_breakpoint_model,
        data=data,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        seed=seed,
        margin_years=margin_years,
        use_soft_hinge=use_soft_hinge,
    )

    mcmc_hier, samples_hier, idata_hier, div_hier = _run_mcmc_and_idata(
        hierarchical_model_fn,
        data=data,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        seed=seed + 1,
        margin_years=margin_years,
        use_soft_hinge=use_soft_hinge,
    )

    comp_loo = az.compare(
        {"shared_tau": idata_shared, "hierarchical_tau_i": idata_hier},
        ic="loo",
        scale="deviance",
    )
    comp_waic = az.compare(
        {"shared_tau": idata_shared, "hierarchical_tau_i": idata_hier},
        ic="waic",
        scale="deviance",
    )

    # 事後分布からの補助指標（西暦換算）
    year_min = data["year_min"]
    shared_tau_yr = year_min + np.asarray(samples_shared["tau"])
    hier_mu_tau_yr = year_min + np.asarray(samples_hier["mu_tau"])
    hier_sigma_tau = np.asarray(samples_hier["sigma_tau"])

    # LOO差（elpd_diff の符号に注意：az.compare の上位モデルが基準=0）
    best_model = str(comp_loo.index[0])
    loo_summary = _select_compare_cols(comp_loo, "loo")
    waic_summary = _select_compare_cols(comp_waic, "waic")
    
    #loo_summary = comp_loo[["rank", "elpd_loo", "p_loo", "d_loo", "weight", "se", "dse"]].copy()
    #waic_summary = comp_waic[["rank", "elpd_waic", "p_waic", "d_waic", "weight", "se", "dse"]].copy()
    pareto_k_diag = {
        "shared_tau": _extract_pareto_k_summary(idata_shared, scale="deviance"),
        "hierarchical_tau_i": _extract_pareto_k_summary(idata_hier, scale="deviance"),
    }
    # 追加: 2モデルの R-hat / ESS 収束診断を計算
    conv_diag = {
        "shared_tau": compute_convergence_summary(mcmc_shared, num_chains_expected=int(num_chains)),
        "hierarchical_tau_i": compute_convergence_summary(mcmc_hier, num_chains_expected=int(num_chains)),
    }
    return {
        "best_model_by_loo": best_model,
        "comp_loo": loo_summary,
        "comp_waic": waic_summary,
        "pareto_k": pareto_k_diag,
        "divergences": {"shared_tau": div_shared, "hierarchical_tau_i": div_hier},
        "convergence": conv_diag,
        "best_model_by_loo": best_model,
        "comp_loo": loo_summary,
        "comp_waic": waic_summary,
        "divergences": {"shared_tau": div_shared, "hierarchical_tau_i": div_hier},
        "shared_tau_year": {
            "mean": float(np.mean(shared_tau_yr)),
            "q025": float(np.quantile(shared_tau_yr, 0.025)),
            "q975": float(np.quantile(shared_tau_yr, 0.975)),
        },
        "hierarchical_tau_year": {
            "mu_mean": float(np.mean(hier_mu_tau_yr)),
            "mu_q025": float(np.quantile(hier_mu_tau_yr, 0.025)),
            "mu_q975": float(np.quantile(hier_mu_tau_yr, 0.975)),
            "sigma_tau_mean": float(np.mean(hier_sigma_tau)),
            "sigma_tau_q975": float(np.quantile(hier_sigma_tau, 0.975)),
        },
        "idata": {"shared_tau": idata_shared, "hierarchical_tau_i": idata_hier},
    }

if st.button("共通τ vs 階層τ_i を比較", key="compare_tau_btn"):
    with st.spinner("2モデルを推定して LOO/WAIC で比較中..."):
        cmp_res = compare_shared_vs_hierarchical_tau(
            annual_df=work_df,
            build_panel_fn=build_annual_panel_arrays,
            hierarchical_model_fn=hierarchical_breakpoint_model,
            num_warmup=int(num_warmup),
            num_samples=int(num_samples),
            num_chains=int(num_chains),
            use_soft_hinge=bool(use_soft_hinge),
        )

        # 2モデルの R-hat / ESS 表示
        conv_models = cmp_res.get("convergence", {})
        if conv_models:
            st.markdown("**2モデルの MCMC 収束診断（R-hat / ESS）**")
            c_cols = st.columns(len(conv_models))
            for col, (model_name, c_info) in zip(c_cols, conv_models.items()):
                with col:
                    st.caption(f"**{model_name}**")
                    c_reason = c_info.get("reason", "")
                    if c_reason:
                        st.info(c_reason)
                    else:
                        max_r = c_info.get("max_rhat", np.nan)
                        min_e = c_info.get("min_ess_bulk", np.nan)
                        n_bad = c_info.get("n_rhat_gt_105", 0)
                        st.metric(
                            label="Max R-hat",
                            value=f"{max_r:.4f}" if np.isfinite(max_r) else "N/A",
                            delta=f"R-hat > 1.05: {n_bad} 件",
                            delta_color="inverse" if n_bad > 0 else "off",
                        )
                        st.caption(f"Min ESS (bulk): {min_e:.0f}" if np.isfinite(min_e) else "Min ESS (bulk): N/A")
                        c_df = c_info.get("df", pd.DataFrame())
                        if not c_df.empty:
                            with st.expander(f"{model_name} 詳細表"):
                                st.dataframe(c_df, use_container_width=True, hide_index=True)

    st.success(f"LOO 基準で妥当なモデル: **{cmp_res['best_model_by_loo']}**")
    st.caption(f"Divergences — shared_tau: {cmp_res['divergences']['shared_tau']}, hierarchical_tau_i: {cmp_res['divergences']['hierarchical_tau_i']}")




    st.markdown("**PSIS-LOO 比較（deviance スケール：小さいほど良い）**")
    st.dataframe(cmp_res["comp_loo"], use_container_width=True)

    st.markdown("**WAIC 比較（deviance スケール：小さいほど良い）**")
    st.dataframe(cmp_res["comp_waic"], use_container_width=True)

    pk_diag = cmp_res.get("pareto_k", {})

        
    #### 各数値の読み方（Vehtari らの一般的な目安）
        #k < 0.5：良好。PSIS-LOO の重要度サンプリングが安定している。
        #0.5 <= k <= 0.7：やや注意（中程度）。極端な外れ値や変化点付近の折れ曲がりが効いている可能性があるが、実用上は許容範囲。
        #k > 0.7：要警戒。LOO の分散が大きくなり、近似精度が低下する。
        #k > 1.0：不適格。厳密な Leave-One-Out 再推定やロバスト化（StudentT 尤度など）が必要。

    comp_loo_export = cmp_res["comp_loo"].reset_index().rename(columns={"index": "model"})
    comp_waic_export = cmp_res["comp_waic"].reset_index().rename(columns={"index": "model"})
    pk_export = _build_pareto_k_csv_df(cmp_res, substance)

    k1, k2, k3 = st.columns(3)
    with k1:
        st.download_button(
            "LOO比較CSV",
            data=_to_csv_bytes(comp_loo_export),
            file_name=f"compare_loo_{clean_name(substance)}_{transform}.csv",
            mime="text/csv",
            key=f"dl_cmp_loo_{clean_name(substance)}_{transform}",
        )
    with k2:
        st.download_button(
            "WAIC比較CSV",
            data=_to_csv_bytes(comp_waic_export),
            file_name=f"compare_waic_{clean_name(substance)}_{transform}.csv",
            mime="text/csv",
            key=f"dl_cmp_waic_{clean_name(substance)}_{transform}",
        )
    with k3:
        if not pk_export.empty:
            st.download_button(
                "Pareto k CSV",
                data=_to_csv_bytes(pk_export),
                file_name=f"pareto_k_{clean_name(substance)}_{transform}.csv",
                mime="text/csv",
                key=f"dl_pk_{clean_name(substance)}_{transform}",
            )

    if pk_diag:
        st.markdown("**PSIS-LOO Pareto k 診断**")
        cols = st.columns(len(pk_diag))
        for col, (model_name, info) in zip(cols, pk_diag.items()):
            max_k = info["max_k"]
            n_gt_07 = info["n_gt_07"]
            n_gt_05 = info["n_gt_05"]
            n_obs = info["n_obs"]
            max_k_str = f"{max_k:.3f}" if np.isfinite(max_k) else "N/A"
            with col:
                st.metric(
                    label=f"{model_name} (max k)",
                    value=max_k_str,
                    delta=f">0.7: {n_gt_07} / {n_obs}点",
                    delta_color="inverse" if n_gt_07 > 0 else "off",
                )
                st.caption(f">0.5: {n_gt_05}点 / warning: {info['warning']}")

        if any(v["n_gt_07"] > 0 for v in pk_diag.values()):
            st.warning(
                "pareto_k > 0.7 の観測点があります。外れ値や変化点付近の折れ曲がりが LOO 近似に影響しているため、"
                "StudentT 尤度や地点別ノイズへの変更も検討してください。"
            )
