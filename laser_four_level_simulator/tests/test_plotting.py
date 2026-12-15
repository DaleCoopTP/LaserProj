from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src.dashboard import sample_curve
from src.plotting import (
    plot_N3_vs_time,
    plot_inversion_vs_time,
    plot_pump_rate_vs_time,
    plot_relative_populations_vs_time,
    plot_relative_stationary_populations,
    plot_relative_stationary_inversion,
    plot_stationary_inversion,
)
from src.params import SimulationParams


def test_dashboard_sampling_preserves_short_peaks_and_endpoints() -> None:
    frame = pd.DataFrame({"value": [0.0] * 1000})
    frame.loc[333, "value"] = 9.0
    frame.loc[789, "value"] = -4.0

    sampled = sample_curve(frame, "value", limit=20)

    assert len(sampled) <= 20
    assert {0, 333, 789, 999}.issubset(sampled.index)


def _time_solution_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "N_total": [100.0, 100.0, 200.0, 200.0],
            "t": [0.0, 1.0, 0.0, 1.0],
            "N3": [1.0, 2.0, 2.0, 4.0],
            "N1": [90.0, 80.0, 180.0, 160.0],
            "N2": [5.0, 10.0, 10.0, 20.0],
            "N4": [4.0, 8.0, 8.0, 16.0],
            "N3_minus_N2": [0.5, 1.0, 1.0, 2.0],
        }
    )


def _large_time_solution_df() -> pd.DataFrame:
    point_count = 1000
    return pd.DataFrame(
        {
            "N_total": [100.0] * point_count,
            "t": list(range(point_count)),
            "N3": list(range(1, point_count + 1)),
            "N1": [90.0] * point_count,
            "N2": [5.0] * point_count,
            "N4": [4.0] * point_count,
            "N3_minus_N2": list(range(point_count)),
        }
    )


def _stationary_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "N_total": [100.0, 200.0],
            "N1_stationary": [80.0, 160.0],
            "N2_stationary": [10.0, 20.0],
            "N3_stationary": [8.0, 16.0],
            "N4_stationary": [2.0, 4.0],
            "N3_minus_N2_stationary": [1.0, 2.0],
            "relative_inversion_stationary": [0.01, 0.01],
        }
    )


def test_plot_n3_vs_time_returns_figure_with_optional_log_scale() -> None:
    fig = plot_N3_vs_time(_time_solution_df(), use_log_y=True)
    try:
        assert isinstance(fig, Figure)
        assert fig.axes[0].get_yscale() == "log"
        assert fig.axes[0].get_title() == "N3(t) для разных значений параметра перебора"
    finally:
        plt.close(fig)


def test_pump_graph_uses_sweep_values_and_respects_time_bounds() -> None:
    params = replace(
        SimulationParams(1.0, 0.0, 0.0, 10.0, 0.2, 0.1, 0.0, 1.0, 25, "RK45", 1e-7, 1e-9,
                         (1.0, 0.0, 0.0, 0.0)),
        pump_profile="gaussian", pump_center=1.1, pump_sigma=0.1,
    )

    figure = plot_pump_rate_vs_time(params, g0_values=[0.0, 2.0])
    try:
        zero, active = figure.axes[0].lines
        assert list(zero.get_ydata()) == [0.0] * len(zero.get_xdata())
        assert min(active.get_xdata()) == 0.0
        assert max(active.get_xdata()) == 1.0
        assert active.get_label() == "G0=2"
        assert 1.0 < max(active.get_ydata()) < 2.0
    finally:
        plt.close(figure)


def test_plot_inversion_vs_time_returns_figure_with_optional_log_scale() -> None:
    fig = plot_inversion_vs_time(_time_solution_df(), use_log_y=True)
    try:
        assert isinstance(fig, Figure)
        assert fig.axes[0].get_yscale() == "symlog"
        assert fig.axes[0].get_title() == "Инверсия населенностей N3 - N2 во времени"
    finally:
        plt.close(fig)


def test_stationary_plots_return_figures() -> None:
    stationary_df = _stationary_df()
    figures = [
        plot_stationary_inversion(stationary_df),
        plot_relative_stationary_populations(stationary_df),
        plot_relative_stationary_inversion(stationary_df),
    ]

    for fig in figures:
        try:
            assert isinstance(fig, Figure)
        finally:
            plt.close(fig)


def test_relative_populations_vs_time_returns_figure_with_all_levels() -> None:
    fig = plot_relative_populations_vs_time(_time_solution_df(), 100.0)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes[0].lines) == 3
    finally:
        plt.close(fig)


def test_time_plots_downsample_large_series() -> None:
    fig = plot_N3_vs_time(_large_time_solution_df(), max_points_per_series=100)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes[0].lines[0].get_xdata()) <= 100
    finally:
        plt.close(fig)


def test_pump_rate_vs_time_returns_figure() -> None:
    params = SimulationParams(
        A=1.0,
        B=1.0e-3,
        C=0.0,
        pump_rate=10.0,
        tau43=0.2,
        tau21=0.1,
        t_start=0.0,
        t_end=1.0,
        num_points=25,
        method="RK45",
        rtol=1.0e-7,
        atol=1.0e-9,
        initial_distribution=(1.0, 0.0, 0.0, 0.0),
        pump_profile="gaussian",
        pump_center=0.5,
        pump_sigma=0.1,
    )

    fig = plot_pump_rate_vs_time(params)
    try:
        assert isinstance(fig, Figure)
        assert fig.axes[0].get_title() == "Профиль накачки G(t)"
    finally:
        plt.close(fig)
