from __future__ import annotations

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .model import pump_rate_at_time
from .params import SimulationParams


POPULATION_COLUMNS = ("N1", "N2", "N3", "N4")
VISIBLE_RELATIVE_POPULATION_COLUMNS = ("N2", "N3", "N4")
DEFAULT_MAX_PLOT_POINTS = 3000
REGIME_LABELS = {
    "below": "Ниже порога",
    "threshold": "Граница порога",
    "above": "Выше порога",
    "transient_gain": "Кратковременное усиление",
    "stimulated_pulse": "Стимулированный импульс",
    "invalid": "Недопустимый режим",
    "failed": "Ошибка расчета",
}
REGIME_COLORS = {
    "below": "#dbeafe",
    "threshold": "#f0cf69",
    "above": "#159773",
    "transient_gain": "#f0cf69",
    "stimulated_pulse": "#159773",
    "invalid": "#9ca3af",
    "failed": "#bf4354",
}


def _format_n_label(n_total: float) -> str:
    return f"N_total={n_total:.3g}"


def _format_series_label(column: str, value: float) -> str:
    if column == "G0":
        return f"G0={value:.3g}"
    return _format_n_label(value)


def _positive_or_nan(values: pd.Series) -> pd.Series:
    return values.where(values > 0)


def _apply_log_y_if_requested(ax, use_log_y: bool) -> None:
    if use_log_y:
        ax.set_yscale("log")


def _downsample_frame(df: pd.DataFrame, max_points: int | None = DEFAULT_MAX_PLOT_POINTS) -> pd.DataFrame:
    if max_points is None or max_points <= 0 or len(df) <= max_points:
        return df
    indices = np.unique(np.linspace(0, len(df) - 1, int(max_points), dtype=int))
    return df.iloc[indices]


def build_pump_plot_times(params: SimulationParams, max_points: int | None = DEFAULT_MAX_PLOT_POINTS) -> np.ndarray:
    base_points = params.num_points if max_points is None or max_points <= 0 else min(params.num_points, int(max_points))
    t_values = np.linspace(params.t_start, params.t_end, max(2, base_points))
    pulse_window = params.gaussian_pulse_window()
    if pulse_window is None:
        return t_values

    pulse_start, pulse_end = pulse_window
    pulse_values = np.linspace(pulse_start, pulse_end, 401)
    center = np.clip(params.pump_center, pulse_start, pulse_end)
    return np.unique(np.concatenate([t_values, pulse_values, np.array([center])]))


def plot_N3_vs_time(
    df: pd.DataFrame,
    use_log_y: bool = False,
    series_column: str = "N_total",
    max_points_per_series: int | None = DEFAULT_MAX_PLOT_POINTS,
) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    for series_value, group in df.groupby(series_column, sort=True):
        plot_group = _downsample_frame(group, max_points_per_series)
        y_values = _positive_or_nan(plot_group["N3"]) if use_log_y else plot_group["N3"]
        ax.plot(plot_group["t"], y_values, label=_format_series_label(series_column, float(series_value)))
    _apply_log_y_if_requested(ax, use_log_y)
    ax.set_title("N3(t) для разных значений параметра перебора")
    ax.set_xlabel("Время")
    ax.set_ylabel("N3")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_inversion_vs_time(
    df: pd.DataFrame,
    use_log_y: bool = False,
    series_column: str = "N_total",
    max_points_per_series: int | None = DEFAULT_MAX_PLOT_POINTS,
    threshold_inversion: float | None = None,
) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    for series_value, group in df.groupby(series_column, sort=True):
        plot_group = _downsample_frame(group, max_points_per_series)
        ax.plot(plot_group["t"], plot_group["N3_minus_N2"], label=_format_series_label(series_column, float(series_value)))
    if threshold_inversion is not None:
        ax.axhline(threshold_inversion, color="#8f5311", linestyle="--", label="Пороговая инверсия")
    if use_log_y:
        ax.set_yscale("symlog")
    ax.set_title("Инверсия населенностей N3 - N2 во времени")
    ax.set_xlabel("Время")
    ax.set_ylabel("N3 - N2")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_cavity_dynamics(
    df: pd.DataFrame, series_column: str, max_points: int = DEFAULT_MAX_PLOT_POINTS,
) -> Figure:
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    metrics = [
        ("output_power_w", "Мощность, Вт"),
        ("photon_density", "Фотоны, см⁻³"),
        ("net_gain", "Усиление − потери, с⁻¹"),
    ]
    for series_value, group in df.groupby(series_column, sort=True):
        label = _format_series_label(series_column, float(series_value))
        base = _downsample_frame(group, max_points)
        for ax, (column, axis_label) in zip(axes, metrics):
            valid = group[column].dropna()
            extrema = group.loc[[valid.idxmin(), valid.idxmax()]] if not valid.empty else group.iloc[:0]
            samples = pd.concat([base, extrema]).sort_values("t").drop_duplicates("t")
            ax.plot(samples["t"], samples[column], label=label)
            ax.set_ylabel(axis_label)
            ax.grid(True, alpha=0.25)
    axes[0].legend()
    axes[-1].axhline(0, color="#8f5311", linestyle="--", linewidth=1)
    axes[-1].set_xlabel("Время, с")
    return fig


def plot_regime_map(df: pd.DataFrame, gaussian: bool) -> Figure:
    matrix = df.pivot(index="loss_rate", columns="G0", values="regime")
    categories = ["below", "transient_gain", "stimulated_pulse"] if gaussian else ["below", "threshold", "above"]
    categories += ["invalid", "failed"]
    codes = {category: index for index, category in enumerate(categories)}
    colors = ListedColormap([REGIME_COLORS[category] for category in categories])
    norm = BoundaryNorm(np.arange(len(categories) + 1) - 0.5, len(categories))

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.imshow(matrix.apply(lambda column: column.map(codes)), origin="lower", aspect="auto", cmap=colors, norm=norm)
    x_ticks = np.linspace(0, len(matrix.columns) - 1, min(8, len(matrix.columns)), dtype=int)
    y_ticks = np.linspace(0, len(matrix.index) - 1, min(8, len(matrix.index)), dtype=int)
    ax.set_xticks(x_ticks, [f"{matrix.columns[i]:.3g}" for i in x_ticks])
    ax.set_yticks(y_ticks, [f"{matrix.index[i]:.3g}" for i in y_ticks])
    ax.set_xlabel("Пиковая накачка G₀, см⁻³·с⁻¹" if gaussian else "Накачка G₀, см⁻³·с⁻¹")
    ax.set_ylabel("Полные потери κ, с⁻¹")
    ax.legend(
        handles=[Patch(color=REGIME_COLORS[key], label=REGIME_LABELS[key]) for key in categories],
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False,
    )
    return fig


def plot_pump_rate_vs_time(
    params: SimulationParams,
    max_points: int | None = DEFAULT_MAX_PLOT_POINTS,
    g0_values: list[float] | None = None,
) -> Figure:
    t_values = build_pump_plot_times(params, max_points)
    fig, ax = plt.subplots(figsize=(8, 5))
    if g0_values is None:
        ax.plot(t_values, [pump_rate_at_time(float(t), params) for t in t_values])
    else:
        unit_pump = replace(params, pump_rate=1.0)
        profile = np.array([pump_rate_at_time(float(t), unit_pump) for t in t_values])
        for g0 in dict.fromkeys(g0_values):
            ax.plot(t_values, g0 * profile, label=_format_series_label("G0", g0))
        ax.legend()
    ax.set_title("Профиль накачки G(t)")
    ax.set_xlabel("Время")
    ax.set_ylabel("G(t)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_relative_populations_vs_time(
    df: pd.DataFrame,
    selected_value: float,
    series_column: str = "N_total",
    max_points: int | None = DEFAULT_MAX_PLOT_POINTS,
) -> Figure:
    selected_df = df[df[series_column] == selected_value].copy()
    if selected_df.empty:
        raise ValueError(f"Нет временного решения для {series_column}={selected_value:g}.")

    selected_df = _downsample_frame(selected_df, max_points)
    n_total = float(selected_df["N_total"].iloc[0])
    fig, ax = plt.subplots(figsize=(8, 5))
    for column in VISIBLE_RELATIVE_POPULATION_COLUMNS:
        ax.plot(selected_df["t"], selected_df[column] / n_total, label=f"{column} / N_total")

    ax.set_title(f"Относительные населенности уровней во времени, N_total={n_total:.3g}")
    ax.set_xlabel("Время")
    ax.set_ylabel("Ni / N_total")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_stationary_inversion(stationary_df: pd.DataFrame, x_column: str = "N_total") -> Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        stationary_df[x_column],
        stationary_df["N3_minus_N2_stationary"],
        marker="o",
    )
    ax.set_title("Стационарная инверсия от параметра перебора")
    ax.set_xlabel(x_column)
    ax.set_ylabel("Стационарное N3 - N2")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_relative_stationary_populations(stationary_df: pd.DataFrame, x_column: str = "N_total") -> Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    for column in VISIBLE_RELATIVE_POPULATION_COLUMNS:
        stationary_column = f"{column}_stationary"
        ax.plot(
            stationary_df[x_column],
            stationary_df[stationary_column] / stationary_df["N_total"],
            marker="o",
            label=f"{column} / N_total",
        )

    ax.set_title("Стационарные относительные населенности от параметра перебора")
    ax.set_xlabel(x_column)
    ax.set_ylabel("Ni / N_total")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_relative_stationary_inversion(stationary_df: pd.DataFrame, x_column: str = "N_total") -> Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        stationary_df[x_column],
        stationary_df["relative_inversion_stationary"],
        marker="o",
    )
    ax.set_title("Относительная стационарная инверсия от параметра перебора")
    ax.set_xlabel(x_column)
    ax.set_ylabel("(N3 - N2) / N_total")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
