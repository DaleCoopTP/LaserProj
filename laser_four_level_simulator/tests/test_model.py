from __future__ import annotations

import numpy as np
import pytest

from src.model import abc_recombination_rate, model_derivatives, pump_rate_at_time
from src.params import SimulationParams


def _params() -> SimulationParams:
    return SimulationParams(
        A=1.0,
        B=1.0e-3,
        C=1.0e-6,
        pump_rate=0.5,
        tau43=0.2,
        tau21=0.1,
        t_start=0.0,
        t_end=1.0,
        num_points=20,
        method="RK45",
        rtol=1.0e-7,
        atol=1.0e-9,
        initial_distribution=(1.0, 0.0, 0.0, 0.0),
    )


def test_model_derivatives_returns_array_of_length_four() -> None:
    derivatives = model_derivatives(0.0, [10.0, 1.0, 2.0, 0.5], _params())
    assert len(derivatives) == 4


def test_model_derivatives_has_no_nan_for_normal_parameters() -> None:
    derivatives = model_derivatives(0.0, [10.0, 1.0, 2.0, 0.5], _params())
    assert not np.isnan(derivatives).any()


def test_model_derivatives_conserve_total_population() -> None:
    derivatives = model_derivatives(0.0, [10.0, 1.0, 2.0, 0.5], _params())
    assert derivatives.sum() == pytest.approx(0.0)


def test_abc_recombination_rate_matches_formula() -> None:
    params = _params()
    n3 = 2.0
    expected = params.A * n3 + params.B * n3**2 + params.C * n3**3
    assert abc_recombination_rate(n3, params) == pytest.approx(expected)


def test_pump_rate_at_time_supports_gaussian_profile() -> None:
    params = SimulationParams(
        A=1.0,
        B=1.0e-3,
        C=1.0e-6,
        pump_rate=10.0,
        tau43=0.2,
        tau21=0.1,
        t_start=0.0,
        t_end=1.0,
        num_points=20,
        method="RK45",
        rtol=1.0e-7,
        atol=1.0e-9,
        initial_distribution=(1.0, 0.0, 0.0, 0.0),
        pump_profile="gaussian",
        pump_center=0.5,
        pump_sigma=0.1,
    )

    assert pump_rate_at_time(0.5, params) == pytest.approx(10.0)
    assert pump_rate_at_time(0.6, params) < 10.0


def test_model_derivatives_match_four_level_equations() -> None:
    params = _params()
    n1, n2, n3, n4 = 10.0, 1.0, 2.0, 0.5
    r32 = params.A * n3 + params.B * n3**2 + params.C * n3**3

    derivatives = model_derivatives(0.0, [n1, n2, n3, n4], params)

    assert derivatives == pytest.approx(
        [
            -params.pump_rate + n2 / params.tau21,
            r32 - n2 / params.tau21,
            n4 / params.tau43 - r32,
            params.pump_rate - n4 / params.tau43,
        ]
    )


def test_pump_term_does_not_depend_on_n1() -> None:
    params = _params()
    derivatives_low_n1 = model_derivatives(0.0, [1.0, 1.0, 2.0, 0.5], params)
    derivatives_high_n1 = model_derivatives(0.0, [100.0, 1.0, 2.0, 0.5], params)

    assert derivatives_low_n1[0] == pytest.approx(derivatives_high_n1[0])
    assert derivatives_low_n1[3] == pytest.approx(derivatives_high_n1[3])


def test_model_derivatives_rejects_wrong_population_vector_length() -> None:
    with pytest.raises(ValueError, match="ровно четыре"):
        model_derivatives(0.0, [1.0, 2.0, 3.0], _params())
