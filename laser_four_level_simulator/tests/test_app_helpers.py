from __future__ import annotations

import pandas as pd

from app import _can_use_log_y
from src.params import SimulationParams
from src.solver import SOLVER_STATUSES_ATTR, simulate_for_many_G0
from src.stationary import STATIONARY_COLUMNS, get_stationary_from_root_table


def test_can_use_log_y_requires_positive_values() -> None:
    assert _can_use_log_y(pd.DataFrame({"value": [1.0, 2.0]}), "value") is True
    assert _can_use_log_y(pd.DataFrame({"value": [0.0, 2.0]}), "value") is False
    assert _can_use_log_y(pd.DataFrame({"value": [-1.0, 2.0]}), "value") is False


def test_stationary_from_root_table_keeps_stationary_columns_only() -> None:
    root_df = pd.DataFrame(
        {
            "root_success": [True],
            "stationary_status": ["stationary"],
            **{column: [1.0] for column in STATIONARY_COLUMNS},
        }
    )

    stationary_df = get_stationary_from_root_table(root_df)

    assert list(stationary_df.columns) == [*STATIONARY_COLUMNS, "stationary_status"]


def test_simulate_for_many_g0_adds_g0_column() -> None:
    params = SimulationParams(
        A=1.0,
        B=1.0e-3,
        C=0.0,
        pump_rate=1.0,
        tau43=0.2,
        tau21=0.1,
        t_start=0.0,
        t_end=1.0,
        num_points=10,
        method="BDF",
        rtol=1.0e-7,
        atol=1.0e-9,
        initial_distribution=(1.0, 0.0, 0.0, 0.0),
    )

    df = simulate_for_many_G0(100.0, [0.0, 2.0], params)

    assert set(df["G0"]) == {0.0, 2.0}
    assert set(df["N_total"]) == {100.0}
    assert [status["G0"] for status in df.attrs[SOLVER_STATUSES_ATTR]] == [0.0, 2.0]
