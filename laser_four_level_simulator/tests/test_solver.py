from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

from src.params import SimulationParams
from src.solver import (
    NEGATIVE_POPULATIONS_ATTR,
    RESULT_COLUMNS,
    SOLVER_STATUSES_ATTR,
    SOLVER_WARNINGS_ATTR,
    simulate_for_many_N,
    simulate_for_single_N,
)


def _params() -> SimulationParams:
    return SimulationParams(
        A=1.0,
        B=1.0e-3,
        C=0.0,
        pump_rate=0.5,
        tau43=0.2,
        tau21=0.1,
        t_start=0.0,
        t_end=1.0,
        num_points=25,
        method="RK45",
        rtol=1.0e-7,
        atol=1.0e-9,
        initial_distribution=(1.0, 0.0, 0.0, 0.0),
    )


def test_simulate_for_single_n_returns_dataframe() -> None:
    df = simulate_for_single_N(100.0, _params())
    assert isinstance(df, pd.DataFrame)


def test_simulate_for_single_n_has_expected_columns() -> None:
    df = simulate_for_single_N(100.0, _params())
    assert list(df.columns) == RESULT_COLUMNS


def test_simulate_for_many_n_handles_multiple_values() -> None:
    df = simulate_for_many_N([100.0, 200.0], _params())
    assert set(df["N_total"]) == {100.0, 200.0}
    assert len(df) == 2 * _params().num_points


def test_simulate_for_single_n_uses_n_total_scaled_initial_conditions() -> None:
    df = simulate_for_single_N(100.0, _params())
    first_row = df.iloc[0]
    assert first_row["N1"] == 100.0
    assert first_row["N2"] == 0.0
    assert first_row["N3"] == 0.0
    assert first_row["N4"] == 0.0


def test_simulate_for_single_n_returns_partial_solution_when_solver_fails(monkeypatch) -> None:
    def fake_solve_ivp(**kwargs):
        y0 = np.asarray(kwargs["y0"], dtype=float)
        return SimpleNamespace(
            success=False,
            status=-1,
            message="integration stopped",
            t=np.array([kwargs["t_span"][0]], dtype=float),
            y=y0.reshape(4, 1),
        )

    monkeypatch.setattr("src.solver.solve_ivp", fake_solve_ivp)

    df = simulate_for_single_N(100.0, _params())

    assert list(df.columns) == RESULT_COLUMNS
    assert len(df) == 1
    assert "integration stopped" in df.attrs[SOLVER_WARNINGS_ATTR][0]
    assert df.attrs[SOLVER_STATUSES_ATTR][0]["stationary_status"] == "incomplete"


def test_simulate_for_single_n_marks_negative_populations(monkeypatch) -> None:
    def fake_solve_ivp(**kwargs):
        return SimpleNamespace(
            success=True,
            status=0,
            message="ok",
            t=np.array([kwargs["t_span"][0]], dtype=float),
            y=np.array([[100.0], [-1.0], [0.0], [1.0]], dtype=float),
        )

    monkeypatch.setattr("src.solver.solve_ivp", fake_solve_ivp)

    df = simulate_for_single_N(100.0, _params())

    assert df.attrs[NEGATIVE_POPULATIONS_ATTR] is True
    assert not df.attrs[SOLVER_STATUSES_ATTR][0]["physical"]


def test_simulate_for_single_n_handles_narrow_gaussian_and_fast_lifetimes() -> None:
    params = SimulationParams(
        A=1.0e6,
        B=1.0e-10,
        C=1.0e-30,
        pump_rate=1.0e23,
        tau43=1.0e-13,
        tau21=1.0e-13,
        t_start=0.0,
        t_end=1.0e-6,
        num_points=300,
        method="BDF",
        rtol=1.0e-6,
        atol=1.0e-9,
        initial_distribution=(1.0, 0.0, 0.0, 0.0),
        pump_profile="gaussian",
        pump_center=5.0e-7,
        pump_sigma=1.0e-13,
    )

    df = simulate_for_single_N(1.0e15, params)

    assert len(df) >= params.num_points
    assert not df.attrs[SOLVER_WARNINGS_ATTR]
    assert df["N4"].max() > 0.0


@pytest.mark.parametrize("center", [-1.0, 2.0])
def test_pulse_outside_time_interval_preserves_time_bounds(center: float) -> None:
    params = replace(_params(), pump_profile="gaussian", pump_center=center, pump_sigma=0.01)

    df = simulate_for_single_N(100.0, params)

    np.testing.assert_array_equal(df["t"], np.linspace(params.t_start, params.t_end, params.num_points))
    assert df["N1"].iloc[0] == 100.0
    assert not df.attrs[SOLVER_WARNINGS_ATTR]


def test_fast_transition_does_not_limit_relaxation_step(monkeypatch) -> None:
    params = replace(
        _params(), pump_profile="gaussian", pump_center=1e-9, pump_sigma=1e-10,
        tau21=1e-13, tau43=1e-9, t_end=1e-6, method="BDF",
    )
    pulse_window = params.gaussian_pulse_window()
    steps = []

    def checked_solve_ivp(**kwargs):
        if kwargs["t_span"] == pulse_window:
            assert kwargs["max_step"] == pytest.approx(params.pump_sigma / 6)
        else:
            assert "max_step" not in kwargs
        result = solve_ivp(**kwargs)
        steps.append(result.nfev)
        return result

    monkeypatch.setattr("src.solver.solve_ivp", checked_solve_ivp)
    df = simulate_for_single_N(100.0, params)

    assert df["t"].iloc[-1] == params.t_end
    assert 0 < sum(steps) < 1000
