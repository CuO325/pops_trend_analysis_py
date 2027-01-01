#app.py
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from src.config import TRANSFORM_OPTIONS, AGG_METHODS, DEFAULT_SITE_MAP
from src.data_loader import (
    load_data,
    load_site_master,
    attach_site_metadata,
)
from src.aggregation import create_annual_data
from src.breakpoint_ols import run_ols_analysis
from src.bayes_fit import fit_hierarchical
from src.bayes_fit import (
    fit_hierarchical,
    posterior_curves,
)

from src.model_compare import compare_shared_vs_hierarchical_tau

from src.bayes_models import (
    hierarchical_breakpoint_model,
    shared_tau_breakpoint_model,
)

from src.panel import build_panel


import matplotlib.pyplot as plt
from matplotlib import font_manager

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


st.set_page_config(
    page_title="Multi-Site BreakPoint Analysis",
    layout="wide",
)

st.title("Multi-Site Annual BreakPoint Analysis")





# -----------------------------
# ファイル読み込み
# -----------------------------
data_file = st.sidebar.file_uploader(
    "測定データCSV",
    type=["csv"],
)

master_file = st.sidebar.file_uploader(
    "地点マスタCSV（任意）",
    type=["csv"],
)

if data_file is None:
    st.info("左側から測定データCSVを読み込んでください。")
    st.stop()

try:
    df = load_data(data_file)

    master_df = (
        load_site_master(master_file)
        if master_file is not None
        else None
    )

    df = attach_site_metadata(
        df,
        master_df=master_df,
        fallback_map=DEFAULT_SITE_MAP,
    )

except Exception as error:
    st.error(f"データ読み込みエラー: {error}")
    st.stop()

# -----------------------------
# 解析条件
# -----------------------------
substances = sorted(df["substance"].unique())

substance = st.sidebar.selectbox(
    "対象物質",
    substances,
)

transform = st.sidebar.selectbox(
    "変換方法",
    TRANSFORM_OPTIONS,
)

agg_method = st.sidebar.selectbox(
    "同一年・同一地点の集約方法",
    AGG_METHODS,
)

min_years = st.sidebar.slider(
    "地点ごとの最低年数",
    min_value=5,
    max_value=30,
    value=10,
)

annual_df = create_annual_data(
    df,
    substance=substance,
    transform=transform,
    agg_method=agg_method,
)

site_counts = annual_df.groupby("site")["year"].nunique()
valid_sites = site_counts[site_counts >= min_years].index.tolist()

selected_sites = st.multiselect(
    "解析対象地点",
    options=sorted(annual_df["site"].unique()),
    default=valid_sites,
    format_func=lambda site: (
        df.loc[df["site"] == site, "site_label"].iloc[0]
        if not df.loc[df["site"] == site].empty
        else site
    ),
)

work_df = annual_df[
    annual_df["site"].isin(selected_sites)
].copy()

if work_df.empty:
    st.warning("解析対象データがありません。")
    st.stop()

# -----------------------------
# OLS変化点分析
# -----------------------------
st.header("1. 通常の1変化点回帰")

ols_summary, ols_curve = run_ols_analysis(work_df)

fig, ax = plt.subplots(figsize=(10, 5))

for site, group in work_df.groupby("site"):
    ax.plot(
        group["year"],
        group["y_trans"],
        marker="o",
        label=site,
    )

    curve = ols_curve[ols_curve["site"] == site]
    if not curve.empty:
        ax.plot(
            curve["year"],
            curve["ols_pred"],
            linestyle="--",
        )

ax.set_title(f"{substance} - OLS BreakPoint")
ax.set_xlabel("Year")
ax.set_ylabel(transform)
ax.grid(alpha=0.3)
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()

st.pyplot(fig)
st.dataframe(ols_summary, use_container_width=True, hide_index=True)

# -----------------------------
# OLS解析結果のCSV出力
# -----------------------------
st.subheader("OLS解析結果のダウンロード")

col1, col2 = st.columns(2)

with col1:
    st.download_button(
        label="OLS推定結果CSV",
        data=ols_summary.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"ols_summary_{substance}_{transform}.csv",
        mime="text/csv",
        key="download_ols_summary",
    )

with col2:
    st.download_button(
        label="OLS推定曲線CSV",
        data=ols_curve.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"ols_curve_{substance}_{transform}.csv",
        mime="text/csv",
        key="download_ols_curve",
    )

# -----------------------------
# 階層ベイズ分析
# -----------------------------
st.header("2. 階層ベイズ1変化点モデル")

warmup = st.number_input(
    "Warmup",
    min_value=200,
    value=600,
    step=100,
)

samples = st.number_input(
    "Samples",
    min_value=300,
    value=800,
    step=100,
)

chains = st.selectbox(
    "Chains",
    options=[1, 2, 4],
    index=1,
)

if st.button("階層ベイズを実行", type="primary"):
    if len(selected_sites) < 2:
        st.warning(
            "階層モデルは2地点以上での実行を推奨します。"
        )

    with st.spinner("MCMCを実行しています。"):
        try:

            result = fit_hierarchical(
                work_df,
                warmup=int(warmup),
                samples=int(samples),
                chains=int(chains),
            )

            # MCMC実行時の解析条件
            analysis_config = {
                "substance": substance,
                "transform": transform,
                "agg_method": agg_method,
                "min_years": int(min_years),
                "warmup": int(warmup),
                "samples": int(samples),
                "chains": int(chains),
                "n_sites": len(selected_sites),
                "selected_sites": ",".join(map(str, selected_sites)),
                "n_observations": len(work_df),
                "year_min": int(work_df["year"].min()),
                "year_max": int(work_df["year"].max()),
            }

            st.session_state["bayes_result"] = result
            st.session_state["bayes_config"] = analysis_config

        except Exception as error:
            st.error(f"ベイズ推定エラー: {error}")

result = st.session_state.get("bayes_result")

if result is not None:
    summary = result["global_summary"]
    site_summary = pd.DataFrame(
        result["site_summary_df"]
    )

    st.subheader("全体変化点")

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "μτ 平均",
        f'{summary["mu_tau_year_mean"]:.1f}',
    )
    c2.metric(
        "95%区間",
        f'{summary["mu_tau_year_q025"]:.1f}–'
        f'{summary["mu_tau_year_q975"]:.1f}',
    )
    c3.metric(
        "地点間σ",
        f'{summary["sigma_tau_years"]:.2f}',
    )

    st.subheader("地点別推定")
    st.dataframe(
        site_summary,
        use_container_width=True,
        hide_index=True,
    )

    conv = result["convergence"]
    if conv["df"] is not None:
        st.subheader("MCMC収束診断")
        st.write(
            f'Max R-hat: {conv["max_rhat"]:.4f} / '
            f'Min ESS: {conv["min_ess_bulk"]:.0f}'
        )
        st.dataframe(
            conv["df"],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(conv["reason"])

    st.metric(
        "Divergences",
        result["divergences"],
    )

    # -----------------------------
    # 事後予測曲線
    # -----------------------------
    st.subheader("事後予測曲線")

    curves = posterior_curves(result)

    fig, ax = plt.subplots(figsize=(10, 7))

    for site in selected_sites:
        observed = work_df[work_df["site"] == site]
        predicted = curves[curves["site"] == site]

        ax.scatter(
            observed["year"],
            observed["y_trans"],
            s=25,
            alpha=0.7,
            label=f"{site} 観測値",
        )

        ax.plot(
            predicted["year"],
            predicted["mu_mean"],
            linewidth=1.8,
            label=f"{site} 推定値",
        )

        ax.fill_between(
            predicted["year"].to_numpy(),
            predicted["mu_q025"].to_numpy(),
            predicted["mu_q975"].to_numpy(),
            alpha=0.15,
        )

    ax.axvline(
        summary["mu_tau_year_mean"],
        color="crimson",
        linestyle="--",
        label="全体変化点",
    )

    ax.set_title(
        f"{substance} - 階層ベイズ事後予測曲線"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(f"{transform}(concentration)")
    ax.grid(alpha=0.3)
    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # -----------------------------
    # 地点別フォレストプロット
    # -----------------------------
    st.subheader("地点別変化点フォレストプロット")

    forest = site_summary.sort_values(
        "tau_year_median"
    ).reset_index(drop=True)

    y_position = np.arange(len(forest))

    lower_error = (
        forest["tau_year_median"]
        - forest["tau_year_q025"]
    )
    upper_error = (
        forest["tau_year_q975"]
        - forest["tau_year_median"]
    )

    fig, ax = plt.subplots(
        figsize=(9, max(3, len(forest) * 0.45 + 1))
    )

    ax.errorbar(
        forest["tau_year_median"],
        y_position,
        xerr=[lower_error, upper_error],
        fmt="o",
        capsize=4,
    )

    ax.axvspan(
        summary["mu_tau_year_q025"],
        summary["mu_tau_year_q975"],
        color="crimson",
        alpha=0.12,
        label="全体変化点95%区間",
    )

    ax.axvline(
        summary["mu_tau_year_mean"],
        color="crimson",
        linestyle="--",
    )

    ax.set_yticks(y_position)
    ax.set_yticklabels(forest["site"])
    ax.set_xlabel("変化点の年")
    ax.set_title("地点別変化点推定")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)



        # -----------------------------
    # CSVダウンロード
    # -----------------------------
    st.subheader("結果のダウンロード")

    # 解析実行時の条件
    analysis_config = st.session_state.get("bayes_config") or {}

    # -----------------------------
    # 出力データの準備
    # -----------------------------

    # 全体パラメータ + 解析条件
    global_df = pd.DataFrame([{
        **analysis_config,
        **summary,
    }])

    # MCMC診断概要 + 解析条件
    diagnostics_df = pd.DataFrame([{
        **analysis_config,
        "max_rhat": conv.get("max_rhat"),
        "min_ess_bulk": conv.get("min_ess_bulk"),
        "divergences": result["divergences"],
        "convergence_reason": conv.get("reason"),
    }])

    # 解析条件
    config_df = pd.DataFrame([analysis_config])

    # MCMC収束診断
    convergence_df = (
        pd.DataFrame(conv["df"]).copy()
        if conv["df"] is not None
        else None
    )

    # -----------------------------
    # 出力ファイル一覧
    # -----------------------------
    export_data = {
        "事後予測曲線": (
            curves,
            "bayes_curves",
        ),
        "地点別変化点": (
            forest,
            "bayes_forest",
        ),
        "全体パラメータ": (
            global_df,
            "bayes_global",
        ),
        "MCMC診断概要": (
            diagnostics_df,
            "bayes_diagnostics",
        ),
        "MCMC解析条件": (
            config_df,
            "bayes_config",
        ),
    }

    if convergence_df is not None:
        export_data["MCMC収束診断"] = (
            convergence_df,
            "bayes_convergence",
        )

    # -----------------------------
    # ダウンロードボタン
    # -----------------------------
    cols = st.columns(2)

    export_substance = analysis_config.get("substance", substance)
    export_transform = analysis_config.get("transform", transform)

    for i, (label, (dataframe, filename)) in enumerate(
        export_data.items()
    ):
        with cols[i % 2]:
            st.download_button(
                label=f"{label} CSV",
                data=dataframe.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name=(
                    f"{filename}_{export_substance}_{export_transform}.csv"
                ),
                mime="text/csv",
                key=f"download_{filename}",
            )

    if convergence_df is None:
        st.info("MCMC収束診断の詳細データはありません。")

    """
    # -----------------------------
    # CSVダウンロード
    # -----------------------------
    st.subheader("結果のダウンロード")

    # 既存の出力
    curves_csv = curves.to_csv(
        index=False
    ).encode("utf-8-sig")

    forest_csv = forest.to_csv(
        index=False
    ).encode("utf-8-sig")

    # -----------------------------
    # 解析条件の取得
    # -----------------------------
    analysis_config = st.session_state.get("bayes_config")

    if analysis_config is None:
        analysis_config = {}

    # -----------------------------
    # 全体パラメータ + 解析条件
    # -----------------------------
    global_df = pd.DataFrame([{
        **analysis_config,
        **summary,
    }])

    global_csv = global_df.to_csv(
        index=False
    ).encode("utf-8-sig")


    # MCMC収束診断
    if conv["df"] is not None:
        convergence_df = pd.DataFrame(conv["df"]).copy()

        convergence_csv = convergence_df.to_csv(
            index=False
        ).encode("utf-8-sig")

    # MCMC診断概要 + 解析条件
    diagnostics_df = pd.DataFrame([{
        **analysis_config,
        "max_rhat": conv.get("max_rhat"),
        "min_ess_bulk": conv.get("min_ess_bulk"),
        "divergences": result["divergences"],
        "convergence_reason": conv.get("reason"),
    }])

    diagnostics_csv = diagnostics_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    # -----------------------------
    # 解析条件CSV
    # -----------------------------
    config_df = pd.DataFrame([analysis_config])

    config_csv = config_df.to_csv(
        index=False
    ).encode("utf-8-sig")


    # -----------------------------
    # ダウンロードボタン
    # -----------------------------

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "事後予測曲線CSV",
            data=curves_csv,
            file_name=f"bayes_curves_{substance}_{transform}.csv",
            mime="text/csv",
        )

    with col2:
        st.download_button(
            "地点別変化点CSV",
            data=forest_csv,
            file_name=f"bayes_forest_{substance}_{transform}.csv",
            mime="text/csv",
        )

    col3, col4 = st.columns(2)

    with col3:
        st.download_button(
            "全体パラメータCSV",
            data=global_csv,
            file_name=f"bayes_global_{substance}_{transform}.csv",
            mime="text/csv",
        )

    with col4:
        if conv["df"] is not None:
            st.download_button(
                "MCMC収束診断CSV",
                data=convergence_csv,
                file_name=f"bayes_convergence_{substance}_{transform}.csv",
                mime="text/csv",
            )
        else:
            st.info("MCMC収束診断の詳細データはありません。")

    st.download_button(
        "MCMC診断概要CSV",
        data=diagnostics_csv,
        file_name=f"bayes_diagnostics_{substance}_{transform}.csv",
        mime="text/csv",
    )

    st.download_button(
    "MCMC解析条件CSV",
    data=config_csv,
    file_name=f"bayes_config_{substance}_{transform}.csv",
    mime="text/csv",
    )

"""
st.divider()
st.header("3. 共通τと階層τ_iのモデル比較")

if st.button(
    "共通τ vs 階層τ_i を比較",
    key="compare_tau_btn",
):
    if len(selected_sites) < 2:
        st.warning("2地点以上を選択してください。")
    else:
        with st.spinner(
            "2モデルを推定してLOOとWAICを計算しています..."
        ):
            try:
                cmp_res = compare_shared_vs_hierarchical_tau(
                    annual_df=work_df,
                    build_panel_fn=build_panel,
                    shared_model_fn=shared_tau_breakpoint_model,
                    hierarchical_model_fn=hierarchical_breakpoint_model,
                    num_warmup=int(warmup),
                    num_samples=int(samples),
                    num_chains=int(chains),
                    use_soft_hinge=True,
                )
            except Exception as error:
                st.error(f"モデル比較エラー: {error}")
                st.stop()

        st.success(
            "LOO基準で妥当なモデル: "
            f"**{cmp_res['best_model_by_loo']}**"
        )

        div = cmp_res["divergences"]
        st.caption(
            f"Divergences — shared_tau: {div['shared_tau']}, "
            f"hierarchical_tau_i: {div['hierarchical_tau_i']}"
        )

        st.subheader("PSIS-LOO比較")
        st.dataframe(
            cmp_res["comp_loo"],
            use_container_width=True,
        )

        st.subheader("WAIC比較")
        st.dataframe(
            cmp_res["comp_waic"],
            use_container_width=True,
        )

        st.subheader("Pareto k診断")

        pk_diag = cmp_res["pareto_k"]
        columns = st.columns(len(pk_diag))

        for column, (name, info) in zip(
            columns,
            pk_diag.items(),
        ):
            with column:
                max_k = info["max_k"]

                st.metric(
                    f"{name} 最大Pareto k",
                    f"{max_k:.3f}"
                    if np.isfinite(max_k)
                    else "N/A",
                )

                st.caption(
                    f"k > 0.5: {info['n_gt_05']}件 / "
                    f"k > 0.7: {info['n_gt_07']}件 / "
                    f"全{info['n_obs']}件"
                )

        if any(
            item["n_gt_07"] > 0
            for item in pk_diag.values()
        ):
            st.warning(
                "Pareto k > 0.7の観測値があります。"
                "LOO近似の信頼性に注意してください。"
            )

        st.download_button(
            "LOO比較CSV",
            cmp_res["comp_loo"]
            .reset_index()
            .rename(columns={"index": "model"})
            .to_csv(index=False)
            .encode("utf-8-sig"),
            file_name="compare_loo.csv",
            mime="text/csv",
        )

        st.download_button(
            "WAIC比較CSV",
            cmp_res["comp_waic"]
            .reset_index()
            .rename(columns={"index": "model"})
            .to_csv(index=False)
            .encode("utf-8-sig"),
            file_name="compare_waic.csv",
            mime="text/csv",
        )


###### streamlit run app.py
#project/
#├── app.py
#└── src/
#    ├── __init__.py
#    ├── config.py
#    ├── data_loader.py
#    ├── aggregation.py
#    ├── breakpoint_ols.py
#    ├── bayes_models.py
#    ├── panel.py
#    └── bayes_fit.py
