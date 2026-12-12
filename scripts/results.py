"""Produces figures from the results of previous scripts"""

import math
import random
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import seaborn as sns
import pandas as pd
from scipy.stats import norm


BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "out"


METRIC_ROWS = [("R2", "R²"), ("mean_error", "Mean error"), ("hit_rate", "Hit rate"), ("hit_rate±05", "Hit Rate ±0.5"), ("hit_rate±1", "Hit Rate ±1.0"),("std_diff", "std_diff")]

CHARACTERISTIC_ROWS = [("rated_movies", "Rated movies"), ("observations", "Observations")]

BROOK1 = (
    "#df3d3a",
    "#d9bb01",
    "#e0902e",
    "#92a1c6",
    "#757877",
    "#563c2a",
    "#babfb4",
)
BROOK1_RED = BROOK1[0]
BROOK1_MUSTARD = BROOK1[1]
BROOK1_ORANGE = BROOK1[2]
BROOK1_BLUE = BROOK1[3]


def fmt_float(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.{digits}f}"


def fmt_percent(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.1f}%"


def fmt_count(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{int(round(value)):,}"


def weighted_mean(series: pd.Series, weights: pd.Series) -> float:
    mask = series.notna() & weights.notna()
    if not mask.any():
        return float("nan")
    return (series[mask] * weights[mask]).sum() / weights[mask].sum()


def summarize(df: pd.DataFrame, column: str, weights: pd.Series | None = None) -> dict[str, float]:
    series = pd.to_numeric(df[column], errors="coerce")
    summary = {
        "mean": series.mean() if weights is None else weighted_mean(series, weights),
        "median": series.median(),
        "std": series.std(),
        "min": series.min(),
        "max": series.max(),
    }
    return summary


def print_metric_block(stats_df: pd.DataFrame, weighted: bool = False) -> None:
    mean_header = "Weighted mean" if weighted else "Mean"
    print(f"{'':<20}{mean_header:>12}{'Median':>12}{'Std':>12}{'Min':>12}{'Max':>12}")
    for column, label in METRIC_ROWS:
        row = stats_df.loc[column]
        if column in {"hit_rate", "hit_rate±05", "hit_rate±1"}:
            mean = fmt_percent(row["mean"])
            median = fmt_percent(row["median"])
            std = fmt_percent(row["std"])
            min_ = fmt_percent(row["min"])
            max_ = fmt_percent(row["max"])
        else:
            mean = fmt_float(row["mean"])
            median = fmt_float(row["median"])
            std = fmt_float(row["std"])
            min_ = fmt_float(row["min"])
            max_ = fmt_float(row["max"])
        print(f"{label:<20}{mean:>12}{median:>12}{std:>12}{min_:>12}{max_:>12}")
    print()


def print_characteristics_block(stats_df: pd.DataFrame) -> None:
    print(f"{'':<20}{'Total':>12}{'Mean':>12}{'Median':>12}{'Std':>12}{'Min':>12}{'Max':>12}")
    for column, label in CHARACTERISTIC_ROWS:
        row = stats_df.loc[column]
        print(
            f"{label:<20}"
            f"{fmt_count(row['total']):>12}"
            f"{fmt_float(row['mean']):>12}"
            f"{fmt_float(row['median']):>12}"
            f"{fmt_float(row['std']):>12}"
            f"{fmt_count(row['min']):>12}"
            f"{fmt_count(row['max']):>12}"
        )


def build_metric_stats(df: pd.DataFrame, weights: pd.Series | None = None) -> pd.DataFrame:
    stats = {}
    for column, _ in METRIC_ROWS:
        stats[column] = summarize(df, column, weights=weights)
    return pd.DataFrame.from_dict(stats, orient="index")


def build_characteristic_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = {}
    for column, _ in CHARACTERISTIC_ROWS:
        series = pd.to_numeric(df[column], errors="coerce")
        stats[column] = {
            "total": series.sum(),
            "mean": series.mean(),
            "median": series.median(),
            "std": series.std(),
            "min": series.min(),
            "max": series.max(),
        }
    return pd.DataFrame.from_dict(stats, orient="index")


FIGURE_DIR = OUT_DIR / "figures"


def set_stata_like_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "0.2",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "0.88",
        "grid.linewidth": 0.7,
        "grid.alpha": 1.0,
        "grid.linestyle": "-",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    })


def format_integer_ticks(value: float, _pos: int) -> str:
    return f"{int(value):,}"


def format_metric_ticks(value: float, _pos: int) -> str:
    return f"{value:.2f}"


def _style_single_axis(ax) -> None:
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _add_figure_header(ax, title: str, count: int) -> None:
    common = {
        "xy": (0, 1),
        "xycoords": "axes fraction",
        "textcoords": "offset points",
        "ha": "left",
        "va": "bottom",
    }
    ax.annotate(
        title,
        xytext=(0, 37),
        fontsize=14,
        fontweight="bold",
        **common,
    )
    ax.annotate(
        f"n={count:,}",
        xytext=(0, 20),
        fontsize=12,
        fontweight="normal",
        **common,
    )


def _save_figure(fig, filename: str) -> Path:
    output_path = FIGURE_DIR / filename
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_r2_hit_rate(
    df: pd.DataFrame,
    *,
    x_column: str,
    x_label: str,
    x_tick_formatter: Callable[[float, int], str],
    title: str,
    output_name: str,
    frame_legend: bool = False,
) -> Path:
    data = df.copy()
    data[x_column] = pd.to_numeric(data[x_column], errors="coerce")
    data["R2"] = pd.to_numeric(data["R2"], errors="coerce")
    data["hit_rate"] = pd.to_numeric(data["hit_rate"], errors="coerce")
    data = data.dropna(subset=[x_column, "R2", "hit_rate"]).sort_values(x_column)

    set_stata_like_style()
    fig, ax_left = plt.subplots(figsize=(8.6, 5.2))
    ax_right = ax_left.twinx()

    left_color = "0.28"
    right_color = "0.08"

    ax_right.scatter(
        data[x_column],
        data["hit_rate"],
        marker="o",
        s=36,
        linewidths=0.6,
        facecolors=BROOK1_MUSTARD,
        edgecolors="white",
        label="Hit rate",
        zorder=3,
    )
    ax_left.scatter(
        data[x_column],
        data["R2"],
        marker="o",
        s=36,
        facecolors=BROOK1_RED,
        edgecolors="white",
        linewidths=0.4,
        label="R2",
        zorder=4,
    )
    sns.regplot(
        data=data,
        x=x_column,
        y="R2",
        ax=ax_left,
        scatter=False,
        truncate=True,
        ci=None,
        line_kws={"color": BROOK1_RED, "linewidth": 1.2},
    )
    ax_left.lines[-1].set_label("_nolegend_")
    sns.regplot(
        data=data,
        x=x_column,
        y="hit_rate",
        ax=ax_right,
        scatter=False,
        truncate=True,
        ci=None,
        line_kws={"color": BROOK1_MUSTARD, "linewidth": 1.2},
    )
    ax_right.lines[-1].set_label("_nolegend_")

    ax_left.set_xlabel(x_label)
    ax_left.set_ylabel("R2", color=right_color)
    ax_right.set_ylabel("Hit rate", color=left_color)
    ax_left.tick_params(axis="y", colors=right_color)
    ax_right.tick_params(axis="y", colors=left_color)
    ax_left.tick_params(axis="x", colors="0.2")

    ax_left.yaxis.set_major_formatter(FuncFormatter(format_metric_ticks))
    ax_right.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:.1f}%"))
    ax_left.xaxis.set_major_formatter(FuncFormatter(x_tick_formatter))

    _style_single_axis(ax_left)
    ax_right.grid(False)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["left"].set_visible(False)

    ax_left.set_title(title, loc="left", pad=20, weight="bold", fontsize=14)

    handles_left, labels_left = ax_left.get_legend_handles_labels()
    handles_right, labels_right = ax_right.get_legend_handles_labels()
    legend_style = (
        {
            "frameon": True,
            "facecolor": "white",
            "edgecolor": "white",
            "framealpha": 1,
        }
        if frame_legend
        else {"frameon": False}
    )
    legend = ax_left.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="upper right",
        **legend_style,
    )
    if frame_legend:
        legend.get_frame().set_linewidth(0)

    return _save_figure(fig, output_name)


def prepare_observations_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["observed_rating"] = pd.to_numeric(data["observed_rating"], errors="coerce")
    data["predicted_rating"] = pd.to_numeric(data["predicted_rating"], errors="coerce")
    data = data.dropna(subset=["observed_rating", "predicted_rating"]).copy()
    data["residual"] = data["predicted_rating"] - data["observed_rating"]
    data["abs_residual"] = data["residual"].abs()
    return data


def _normalized_entropy(series: pd.Series, categories: list[float]) -> float:
    counts = series.value_counts().reindex(categories, fill_value=0).astype(float)
    total = counts.sum()
    if total <= 0:
        return float("nan")
    probs = counts / total
    probs = probs[probs > 0]
    if probs.empty:
        return float("nan")
    entropy = -(probs * probs.map(math.log)).sum()
    return float(entropy / math.log(len(categories)))


def build_user_distribution_metrics(df: pd.DataFrame) -> pd.DataFrame:
    data = prepare_observations_frame(df)
    categories = [0.5 + 0.5 * i for i in range(10)]

    rows = []
    for pseudo, group in data.groupby("pseudo", sort=False):
        ratings = group["observed_rating"].astype(float)
        counts = ratings.value_counts()
        total = len(ratings)
        extreme_frequency = (counts.get(0.5, 0) + counts.get(5.0, 0)) / total if total else float("nan")
        rows.append({
            "pseudo": pseudo,
            "skewness": ratings.skew(),
            "kurtosis": ratings.kurtosis(),
            "extreme_frequency": extreme_frequency,
            "entropy": _normalized_entropy(ratings, categories),
        })

    return pd.DataFrame(rows)


def plot_user_distribution_metrics_vs_r2(obs_df: pd.DataFrame, perf_df: pd.DataFrame) -> Path:
    metrics_df = build_user_distribution_metrics(obs_df)
    data = perf_df[["pseudo", "R2"]].copy()
    data["R2"] = pd.to_numeric(data["R2"], errors="coerce")
    data = data.merge(metrics_df, on="pseudo", how="inner").dropna(subset=["R2", "skewness", "kurtosis", "extreme_frequency", "entropy"])
    data = data[data["R2"] >= 0.10].copy()
    # This almost binary profile dominates the OLS fit.
    data = data[data["pseudo"].str.casefold() != "murielcampos"]

    panels = [
        ("skewness", "Skewness", "Skewness", BROOK1_RED),
        ("kurtosis", "Excess kurtosis", "Kurtosis", BROOK1_MUSTARD),
        ("extreme_frequency", "Extreme frequency", "Extreme frequency", BROOK1_ORANGE),
        ("entropy", "Normalized entropy", "Entropy", BROOK1_BLUE),
    ]

    set_stata_like_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.8))
    axes = axes.flatten()

    for ax, (column, xlabel, title, color) in zip(axes, panels):
        panel = data[[column, "R2"]].dropna()
        sns.regplot(
            data=panel,
            x=column,
            y="R2",
            ax=ax,
            scatter_kws={
                "s": 28,
                "color": color,
                "edgecolor": "white",
                "linewidths": 0.3,
                "alpha": 0.9,
            },
            line_kws={"color": color, "linewidth": 1.0},
            ci=None,
            color=color,
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("R²")
        ax.set_title(title, loc="left", pad=8, weight="bold")
        ax.tick_params(axis="both", colors="0.2")
        _style_single_axis(ax)
        ax.yaxis.set_major_formatter(FuncFormatter(format_metric_ticks))

    fig.suptitle("Figure 5: User rating distribution characteristics against performance", x=0.07, y=0.970, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save_figure(fig, "FIG5.svg")


def plot_sampled_rating_scatter(
    df: pd.DataFrame,
    *,
    value_column: str,
    y_label: str,
    y_tick_formatter: Callable[[float, int], str],
    title: str,
    output_name: str,
    figsize: tuple[float, float],
    reference: float | None,
    ylim: tuple[float, float] | None = None,
) -> Path:
    """One sampled point represents about 50 observations."""
    data = prepare_observations_frame(df)
    data["observed_label"] = data["observed_rating"].map(lambda value: f"{value:.1f}")
    ordered_labels = [f"{value:.1f}" for value in sorted(data["observed_rating"].unique())]

    set_stata_like_style()
    fig, ax = plt.subplots(figsize=figsize)

    rng = random.Random(42)
    point_x = []
    point_y = []
    for position, label in enumerate(ordered_labels):
        values = data.loc[data["observed_label"] == label, value_column].to_numpy()
        count = max(1, math.ceil(len(values) / 50))
        point_x.extend(
            position + rng.uniform(-0.18, 0.18) for _ in range(count)
        )
        point_y.extend(rng.sample(values.tolist(), count))

    ax.scatter(
        point_x,
        point_y,
        facecolors="none",
        edgecolors=BROOK1_BLUE,
        s=20,
        linewidths=0.7,
        alpha=0.8,
        label="1 point ≈ 50 observations",
        zorder=3,
    )
    if reference is None:
        ax.plot(
            range(len(ordered_labels)),
            [float(label) for label in ordered_labels],
            color="0.05",
            linewidth=1.0,
            linestyle="--",
            label="Perfect fit",
        )
    else:
        ax.axhline(
            reference,
            color="0.05",
            linewidth=1.0,
            linestyle="--",
            label="Zero residual",
        )

    ax.set_xticks(range(len(ordered_labels)), ordered_labels)
    ax.set_xlim(-0.5, len(ordered_labels) - 0.5)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Observed rating")
    ax.set_ylabel(y_label)
    ax.yaxis.set_major_formatter(FuncFormatter(y_tick_formatter))
    _style_single_axis(ax)
    _add_figure_header(ax, title, len(data))
    ax.legend(loc="upper left")

    return _save_figure(fig, output_name)


def plot_residual_distribution(df: pd.DataFrame) -> Path:
    data = prepare_observations_frame(df)

    set_stata_like_style()
    fig, ax = plt.subplots(figsize=(9.0, 4.5))

    sns.histplot(
        data=data,
        x="residual",
        bins=80,
        stat="density",
        color=BROOK1_BLUE,
        alpha=0.45,
        edgecolor="white",
        linewidth=0.2,
        ax=ax,
    )
    mean = data["residual"].mean()
    std = data["residual"].std()
    x = np.linspace(mean - 4 * std, mean + 4 * std, 300)
    ax.plot(
        x,
        norm.pdf(x, loc=mean, scale=std),
        color=BROOK1_RED,
        linewidth=1.4,
        label="Normal fit",
    )

    ax.set_xlabel("Residual (predicted - observed)")
    ax.set_ylabel("Density")
    _style_single_axis(ax)
    _add_figure_header(ax, "Figure 9: Residual distribution", len(data))
    ax.legend(loc="upper right")

    return _save_figure(fig, "FIG9.svg")


def plot_observed_predicted_histogram(df: pd.DataFrame) -> Path:
    data = prepare_observations_frame(df)

    set_stata_like_style()
    fig, ax = plt.subplots(figsize=(9.0, 4.5))

    sns.histplot(
        data=data,
        x="observed_rating",
        bins=10,
        binrange=(0.4, 5.1),
        stat="count",
        color=BROOK1_BLUE,
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )

    ax.set_xlim(0.4, 5.1)
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.xaxis.set_major_formatter(FuncFormatter(format_metric_ticks))
    _style_single_axis(ax)
    _add_figure_header(ax, "Figure 7: Empirical rating distribution", len(data))

    return _save_figure(fig, "FIG7.svg")


if __name__ == "__main__":
    df_obs = pd.read_csv(OUT_DIR / "predictions.csv", sep=";")
    df_perf = pd.read_csv(OUT_DIR / "performance.csv", sep=";")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    total_users = len(df_perf)
    total_observations = int(df_perf["observations"].sum())
    observation_weights = df_perf["observations"]

    user_stats = build_metric_stats(df_perf)
    observation_stats = build_metric_stats(df_perf, weights=observation_weights)
    characteristic_stats = build_characteristic_stats(df_perf)
    characteristic_stats.loc["observations", "total"] = total_observations

    print(f"\nPerformance aggregate weighted by user (N={total_users} users, {total_observations} observations)\n")
    print_metric_block(user_stats, weighted=False)

    print(f"Performance aggregate weighted by observations (N={total_users} users, {total_observations} observations)\n")
    print_metric_block(observation_stats, weighted=True)

    print(f"Sample characteristics (N={total_users} users, {total_observations} observations)\n")
    print_characteristics_block(characteristic_stats)

    figure_path = plot_r2_hit_rate(
        df_perf,
        x_column="observations",
        x_label="Observations",
        x_tick_formatter=format_integer_ticks,
        title="Figure 4: Performance by sample size",
        output_name="FIG4.svg",
        frame_legend=True,
    )
    print(f"\nSaved figure: {figure_path}")

    std_diff_path = plot_r2_hit_rate(
        df_perf,
        x_column="std_diff",
        x_label="std_diff",
        x_tick_formatter=lambda value, _pos: f"{value:.3f}",
        title="Figure 3: Performance by standard deviation gap",
        output_name="FIG3.svg",
    )
    print(f"Saved figure: {std_diff_path}")

    parity_path = plot_sampled_rating_scatter(
        df_obs,
        value_column="predicted_rating",
        y_label="Predicted rating",
        y_tick_formatter=format_metric_ticks,
        title="Figure 6: Predictions against observed ratings",
        output_name="FIG6.svg",
        figsize=(9.0, 4.5),
        reference=None,
        ylim=(0.4, 5.1),
    )
    print(f"Saved figure: {parity_path}")

    residuals_path = plot_sampled_rating_scatter(
        df_obs,
        value_column="residual",
        y_label="Residual (predicted - observed)",
        y_tick_formatter=lambda value, _pos: f"{value:.1f}",
        title="Figure 8: Residuals by observed rating",
        output_name="FIG8.svg",
        figsize=(9.0, 4.5),
        reference=0,
    )
    print(f"Saved figure: {residuals_path}")

    residual_dist_path = plot_residual_distribution(df_obs)
    print(f"Saved figure: {residual_dist_path}")

    histogram_path = plot_observed_predicted_histogram(df_obs)
    print(f"Saved figure: {histogram_path}")

    dist_r2_path = plot_user_distribution_metrics_vs_r2(df_obs, df_perf)
    print(f"Saved figure: {dist_r2_path}")
