from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.params import SimulationParams
from src.solver import SOLVER_STATUSES_ATTR, simulate_for_single_N
from src.stationary import (
    get_last_time_points,
    get_stationary_from_root_table,
    get_stationary_from_time_solution,
    solve_stationary_root,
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


def test_get_last_time_points_preserves_partial_or_unchecked_data() -> None:
    df = pd.DataFrame(
        {
            "N_total": [100.0, 100.0, 200.0, 200.0],
            "t": [0.0, 1.0, 0.0, 1.0],
            "N1": [100.0, 80.0, 200.0, 160.0],
            "N2": [0.0, 5.0, 0.0, 10.0],
            "N3": [0.0, 10.0, 0.0, 20.0],
            "N4": [0.0, 5.0, 0.0, 10.0],
            "N_sum": [100.0, 100.0, 200.0, 200.0],
            "N3_minus_N2": [0.0, 5.0, 0.0, 10.0],
            "relative_inversion": [0.0, 0.05, 0.0, 0.05],
            "conservation_error": [0.0, 0.0, 0.0, 0.0],
        }
    )

    endpoints = get_last_time_points(df)
    stationary_df = get_stationary_from_time_solution(df)

    assert list(endpoints["N_total"]) == [100.0, 200.0]
    assert list(endpoints["N3_minus_N2"]) == [5.0, 10.0]
    assert list(stationary_df["stationary_status"]) == ["unchecked", "unchecked"]
    assert stationary_df["N3_minus_N2_stationary"].isna().all()


def test_get_stationary_from_time_solution_groups_by_g0_when_present() -> None:
    df = pd.DataFrame(
        {
            "G0": [1.0, 1.0, 2.0, 2.0],
            "N_total": [100.0, 100.0, 100.0, 100.0],
            "t": [0.0, 1.0, 0.0, 1.0],
            "N1": [100.0, 80.0, 100.0, 70.0],
            "N2": [0.0, 5.0, 0.0, 10.0],
            "N3": [0.0, 10.0, 0.0, 20.0],
            "N4": [0.0, 5.0, 0.0, 0.0],
            "N_sum": [100.0, 100.0, 100.0, 100.0],
            "N3_minus_N2": [0.0, 5.0, 0.0, 10.0],
            "relative_inversion": [0.0, 0.05, 0.0, 0.1],
            "conservation_error": [0.0, 0.0, 0.0, 0.0],
        }
    )

    df.attrs[SOLVER_STATUSES_ATTR] = [
        {"G0": 1.0, "N_total": 100.0, "stationary_status": "stationary"},
        {"G0": 2.0, "N_total": 100.0, "stationary_status": "incomplete"},
    ]
    stationary_df = get_stationary_from_time_solution(df)

    assert list(stationary_df["G0"]) == [1.0, 2.0]
    assert stationary_df.loc[0, "N3_minus_N2_stationary"] == 5.0
    assert pd.isna(stationary_df.loc[1, "N3_minus_N2_stationary"])
    assert get_last_time_points(df).loc[1, "N3_minus_N2"] == 10.0


def test_completed_transient_is_not_stationary() -> None:
    df = simulate_for_single_N(100.0, _params())

    assert df.attrs[SOLVER_STATUSES_ATTR][0]["solver_success"]
    stationary_df = get_stationary_from_time_solution(df)
    assert stationary_df.loc[0, "stationary_status"] == "transient"
    assert pd.isna(stationary_df.loc[0, "N3_stationary"])


def test_solve_stationary_root_returns_status_when_not_converged(monkeypatch) -> None:
    def fake_root(equations, initial_guess):
        del equations
        return SimpleNamespace(
            success=False,
            status=5,
            message="not converged",
            x=np.asarray(initial_guess, dtype=float),
        )

    monkeypatch.setattr("src.stationary.root", fake_root)

    result = solve_stationary_root(100.0, _params())

    assert result["root_success"] is False
    assert result["root_status"] == 5
    assert result["root_message"] == "not converged"
    assert result["stationary_status"] == "root_failed"
    assert pd.isna(get_stationary_from_root_table(pd.DataFrame([result])).loc[0, "N3_stationary"])


def test_converged_negative_root_is_rejected(monkeypatch) -> None:
    def fake_root(equations, initial_guess):
        return SimpleNamespace(
            success=True,
            status=1,
            message="converged",
            x=np.array([-50.0, 1.0, 148.0, 1.0]),
        )

    monkeypatch.setattr("src.stationary.root", fake_root)
    result = solve_stationary_root(100.0, _params())

    assert result["root_success"]
    assert result["stationary_status"] == "invalid_populations"
    assert result["N1_stationary"] == -50.0
    assert pd.isna(get_stationary_from_root_table(pd.DataFrame([result])).loc[0, "N1_stationary"])


def test_solve_stationary_root_returns_warning_dict_on_exception(monkeypatch) -> None:
    def fake_root(equations, initial_guess):
        del equations, initial_guess
        raise RuntimeError("boom")

    monkeypatch.setattr("src.stationary.root", fake_root)

    result = solve_stationary_root(100.0, _params())

    assert result["root_success"] is False
    assert result["root_status"] == -1
    assert "boom" in str(result["root_message"])
    assert result["N1_stationary"] != result["N1_stationary"]
