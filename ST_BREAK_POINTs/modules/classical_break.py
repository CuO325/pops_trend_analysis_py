import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.optimize import differential_evolution


def _clean_series(series):
    """Series から NaN / inf を除外し、float 型の有効な Series を返す"""
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    s = series.dropna()
    mask = np.isfinite(s.values.astype(float))
    return s[mask].astype(float)


class _PiecewiseLinearModel:
    """
    pwlf.PiecewiseLinFit と互換のインターフェースを持つ折れ線回帰クラス。
    NumPy 2.x / Python 3.13 における pwlf 内部の lstsq IndexError (ssr[0]) を回避する。
    """

    def __init__(self, x, y):
        self.x_data = np.asarray(x, dtype=float)
        self.y_data = np.asarray(y, dtype=float)
        self.fit_breaks = None
        self.beta = None
        self.slopes = None
        self.ssr = None

    def _design_matrix(self, x, breaks):
        # 連続折れ線の基底行列: [1, x - b0, max(0, x - b1), ..., max(0, x - b_{k-1})]
        cols = [np.ones_like(x), x - breaks[0]]
        for b in breaks[1:-1]:
            cols.append(np.maximum(0.0, x - b))
        return np.column_stack(cols)

    def fit_with_breaks(self, breaks):
        breaks = np.sort(np.asarray(breaks, dtype=float))
        A = self._design_matrix(self.x_data, breaks)
        beta, _, _, _ = np.linalg.lstsq(A, self.y_data, rcond=None)
        y_hat = A @ beta
        ssr = float(np.sum((self.y_data - y_hat) ** 2))

        self.fit_breaks = breaks
        self.beta = beta
        # 各区間の傾きは基底係数の累積和
        self.slopes = np.cumsum(beta[1:])
        self.ssr = ssr
        return ssr

    def fit(self, n_segments, seed=42, popsize=15, maxiter=500):
        n_segments = int(n_segments)
        x_min, x_max = float(self.x_data[0]), float(self.x_data[-1])

        if n_segments <= 1:
            breaks = np.array([x_min, x_max], dtype=float)
            self.fit_with_breaks(breaks)
            return breaks

        n_breaks = n_segments - 1
        # 端点に近すぎる変化点を防ぐためマージンを確保
        margin = max((x_max - x_min) / (len(self.x_data) * 2.0), 1e-3)
        bounds = [(x_min + margin, x_max - margin)] * n_breaks

        def objective(inner_breaks):
            sorted_b = np.sort(inner_breaks)
            # 変化点同士が近すぎる場合はペナルティ
            if np.min(np.diff(np.concatenate(([x_min], sorted_b, [x_max])))) < margin:
                return 1e18
            full_breaks = np.concatenate(([x_min], sorted_b, [x_max]))
            return self.fit_with_breaks(full_breaks)

        res = differential_evolution(
            objective,
            bounds=bounds,
            seed=seed,
            popsize=popsize,
            maxiter=maxiter,
            tol=1e-5,
            atol=1e-5,
            polish=True,
        )
        best_inner = np.sort(res.x)
        best_breaks = np.concatenate(([x_min], best_inner, [x_max]))
        self.fit_with_breaks(best_breaks)
        return best_breaks

    def predict(self, x):
        x_arr = np.asarray(x, dtype=float)
        A = self._design_matrix(x_arr, self.fit_breaks)
        return A @ self.beta


def piecewise_fit(trend, n_segments=3):
    """
    折れ線回帰を実行し、(model, break_dates, slopes) を返す。
    """
    trend_clean = _clean_series(trend)
    n_points = len(trend_clean)

    min_points = max(2, int(n_segments) + 1)
    if n_points < min_points:
        raise ValueError(
            f"有効なデータ点が不足しています（有効点数: {n_points} / 必要: {min_points} 以上）。"
            "「Filter data from」の開始日を早めるか、Number of segments を減らしてください。"
        )

    if np.allclose(trend_clean.values, trend_clean.values[0]):
        raise ValueError("データの値がすべて一定のため、折れ線回帰を実行できません。")

    x = np.arange(n_points, dtype=float)
    y = trend_clean.values.astype(float)

    model = _PiecewiseLinearModel(x, y)
    breaks = model.fit(n_segments)
    slopes = model.slopes
    break_dates = [
        trend_clean.index[int(np.clip(round(b), 0, n_points - 1))]
        for b in breaks[1:-1]
    ]
    return model, break_dates, slopes


def linear_regression(trend):
    trend_clean = _clean_series(trend)
    X = np.arange(len(trend_clean))
    X = sm.add_constant(X)
    model = sm.OLS(trend_clean.values, X).fit()
    return model


def calc_moving_slope(series, window=12):
    series_clean = _clean_series(series)
    slopes = []
    dates = []

    for i in range(len(series_clean) - window):
        segment = series_clean.iloc[i:i + window]
        X = np.arange(window)
        X = sm.add_constant(X)
        y = segment.values
        model = sm.OLS(y, X).fit()
        slopes.append(model.params[1])
        dates.append(segment.index[-1])

    return pd.Series(slopes, index=dates)


def prepare_trend_local(trend_global, ts_log, yaxis_mode, calc_moving_slope):
    """Tab3 の yaxis_mode に応じて欠損のない trend_local を生成"""
    if yaxis_mode == "STL":
        return _clean_series(trend_global)
    elif yaxis_mode == "RAW":
        return _clean_series(ts_log)
    elif yaxis_mode == "Normalized":
        s = _clean_series(trend_global)
        if len(s) == 0:
            return s
        return s - s.iloc[0]
    elif yaxis_mode == "Moving slope":
        return _clean_series(calc_moving_slope(trend_global))
    else:
        raise ValueError(f"Unknown yaxis_mode: {yaxis_mode}")


def extract_break_dates(pwlf_model, trend_local):
    """breakpoints を日付に変換"""
    break_dates = []
    for bp in pwlf_model.fit_breaks[1:-1]:
        idx = int(np.clip(round(bp), 0, len(trend_local) - 1))
        break_dates.append(trend_local.index[idx])
    return break_dates


def compute_interval_ols(trend_local, break_dates):
    """区間ごとに OLS を実行し、回帰線と統計テーブルを返す"""
    break_indices = [0]
    for bd in break_dates:
        idx = trend_local.index.get_indexer([bd], method="nearest")[0]
        break_indices.append(idx)
    break_indices.append(len(trend_local))

    table_data = []
    ols_segments = []

    for i in range(len(break_indices) - 1):
        start = break_indices[i]
        end = break_indices[i + 1]
        segment = trend_local.iloc[start:end]

        if len(segment) < 12:
            continue

        X = np.arange(len(segment))
        X2 = sm.add_constant(X)
        model_seg = sm.OLS(segment.values, X2).fit()

        intercept = model_seg.params[0]
        slope = model_seg.params[1]
        y_reg = intercept + slope * X

        ols_segments.append((segment.index, y_reg, intercept, slope))

        table_data.append({
            "Section": i + 1,
            "Start": segment.index[0].strftime("%Y-%m"),
            "End": segment.index[-1].strftime("%Y-%m"),
            "Slope": round(slope, 5),
            "P-value": round(model_seg.pvalues[1], 5),
            "R²": round(model_seg.rsquared, 4),
        })

    return ols_segments, pd.DataFrame(table_data)


def plot_classical_break(
    trend_local,
    pwlf_model,
    break_dates,
    ols_segments,
    yaxis_mode,
    substance,
    pops_year,
    add_regulation_lines,
):
    """Classical Breakpoint Analysis のメイングラフを生成して fig を返す"""
    fig, ax = plt.subplots(figsize=(12, 6))

    # 元系列
    ax.plot(
        trend_local.index,
        trend_local.values,
        "o-",
        alpha=0.6,
        color="gray",
        label=f"Trend ({yaxis_mode})",
    )

    # フィット線（インデックス位置を実際のタイムスタンプへ線形補間してなめらかに描画）
    n_pts = len(trend_local)
    x_hat = np.linspace(0, n_pts - 1, 300)
    y_hat = pwlf_model.predict(x_hat)

    if isinstance(trend_local.index, pd.DatetimeIndex):
        ts_num = trend_local.index.asi8.astype(float)
        interp_ns = np.interp(x_hat, np.arange(n_pts, dtype=float), ts_num)
        date_hat = pd.to_datetime(interp_ns)
    else:
        date_hat = x_hat

    ax.plot(date_hat, y_hat, "r-", linewidth=3, label="Piecewise Regression")

    # 区間 OLS
    for idx, (x_index, y_reg, intercept, slope) in enumerate(ols_segments, start=1):
        ax.plot(x_index, y_reg, linewidth=3, linestyle="--", label=f"Segment {idx}")
        text_pos_x = x_index[len(x_index) // 2]
        ax.text(
            text_pos_x,
            np.mean(y_reg),
            f"y={intercept:.1f}+{slope:.4f}x",
            fontsize=9,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
        )

    # 変曲点
    for bd in break_dates:
        ax.axvline(
            bd,
            color="green",
            linestyle="--",
            alpha=0.8,
            label=f"Break: {bd.strftime('%Y-%m')}",
        )

    # 規制年
    if pops_year:
        add_regulation_lines(ax)

    ax.set_title(f"{substance} — Classical Breakpoint Analysis ({yaxis_mode})")
    ax.set_xlabel("Month/Year")
    ax.set_ylabel(f"{yaxis_mode}")
    ax.grid(True, linestyle="--", alpha=0.5)

    # 凡例整理
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(),
        by_label.keys(),
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )

    return fig


def run_classical_break_analysis(
    trend_global,
    ts_log,
    yaxis_mode,
    n_segments,
    piecewise_fit,
    calc_moving_slope,
    pops_year,
    add_regulation_lines,
    substance,
):
    """
    Classical Breakpoint Analysis の一連の処理を実行し、
    fig と table と pwlf_model を返す。
    """
    # 1) 表示用系列の生成（NaN/inf 除去済み）
    trend_local = prepare_trend_local(
        trend_global, ts_log, yaxis_mode, calc_moving_slope
    )

    if len(trend_local) < 2:
        raise ValueError(
            f"{substance}: 有効なデータが不足しているため Classical Breakpoint Analysis を実行できません（点数: {len(trend_local)}）。"
        )

    # 2) 折れ線フィット
    raw_result = piecewise_fit(trend_local, n_segments=n_segments)

    if hasattr(raw_result, "predict"):
        pwlf_model = raw_result
    else:
        pwlf_model = raw_result[0]

    # 3) breakpoints の日付変換
    break_dates = extract_break_dates(pwlf_model, trend_local)

    # 4) 区間 OLS
    ols_segments, df_table = compute_interval_ols(trend_local, break_dates)

    # 5) 図の生成
    fig = plot_classical_break(
        trend_local,
        pwlf_model,
        break_dates,
        ols_segments,
        yaxis_mode,
        substance,
        pops_year,
        add_regulation_lines,
    )

    return fig, df_table, pwlf_model