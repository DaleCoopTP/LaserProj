from __future__ import annotations

import pytest

from src.params import SimulationParams
from src.utils import normalize_distribution, parse_n_values


def test_parse_n_values_accepts_common_separators() -> None:
    values = parse_n_values("1e15, 2e15; 3e15\n4e15 5e15")
    assert values == [1.0e15, 2.0e15, 3.0e15, 4.0e15, 5.0e15]


def test_parse_n_values_rejects_non_positive_values() -> None:
    with pytest.raises(ValueError, match="больше 0"):
        parse_n_values("1e15, 0")


def test_normalize_distribution_reports_when_normalized() -> None:
    distribution, was_normalized = normalize_distribution((2.0, 0.0, 0.0, 0.0))
    assert distribution == (1.0, 0.0, 0.0, 0.0)
    assert was_normalized is True


def test_simulation_params_rejects_invalid_time_range() -> None:
    with pytest.raises(ValueError, match="t_end"):
        SimulationParams(
            A=1.0e6,
            B=1.0e-10,
            C=1.0e-30,
            pump_rate=1.0e8,
            tau43=1.0e-9,
            tau21=1.0e-9,
            t_start=1.0,
            t_end=1.0,
            num_points=1000,
            method="RK45",
            rtol=1.0e-6,
            atol=1.0e-9,
            initial_distribution=(1.0, 0.0, 0.0, 0.0),
        )
