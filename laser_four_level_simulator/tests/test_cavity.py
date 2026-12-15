from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.constants import c, h

from src.model import model_derivatives
from src.params import CavityParams, SimulationParams
from src.regimes import calculate_regime_map
from src.solver import SOLVER_STATUSES_ATTR, simulate_for_single_N
from src.stationary import get_stationary_from_time_solution, solve_stationary_root


def _params() -> SimulationParams:
    return SimulationParams(
        A=1e6, B=1e-10, C=1e-30, pump_rate=1e21, tau43=1e-9, tau21=1e-9,
        t_start=0, t_end=2e-5, num_points=100, method="BDF", rtol=1e-7, atol=1e-9,
        initial_distribution=(1, 0, 0, 0), cavity=CavityParams(),
    )


@pytest.mark.parametrize("n2, n3", [(1e14, 6e14), (6e14, 1e14)])
def test_stimulated_transfer_balances_populations_and_photons(n2: float, n3: float) -> None:
    params = _params()
    cavity = params.cavity
    levels = [2e14, n2, n3, 1e14]
    photons = 2e11
    baseline = model_derivatives(0, levels, replace(params, cavity=None))
    rates = model_derivatives(0, [*levels, photons], params)
    stimulated = cavity.gain_coefficient * (n3 - n2) * photons
    spontaneous = cavity.spontaneous_fraction * params.B * n3**2

    np.testing.assert_allclose(rates[:4] - baseline, [0, stimulated, -stimulated, 0])
    assert abs(rates[:4].sum()) < 1e-12 * params.pump_rate
    assert rates[4] == pytest.approx(stimulated + spontaneous - cavity.loss_rate * photons)


def test_unpumped_cavity_decays_at_total_loss_rate_and_power_uses_output_loss() -> None:
    params = _params()
    cavity = replace(params.cavity, initial_photon_density=1e8)
    probe = replace(params, pump_rate=0, t_end=1e-6, cavity=cavity)
    trace = simulate_for_single_N(1e15, probe)

    expected_density = cavity.initial_photon_density * np.exp(-cavity.loss_rate * trace["t"])
    np.testing.assert_allclose(trace["photon_density"], expected_density, rtol=3e-6)
    photon_energy = h * c / (cavity.wavelength_nm * 1e-9)
    expected_power = trace["photon_density"] * cavity.mode_volume_cm3 * cavity.output_loss_rate * photon_energy
    np.testing.assert_allclose(trace["output_power_w"], expected_power, rtol=1e-12)
    assert (trace["conservation_error"] == 0).all()


def test_power_above_threshold_matches_equilibrium() -> None:
    params = _params()
    trace = simulate_for_single_N(1e15, params)
    stationarity = get_stationary_from_time_solution(trace).iloc[0]
    equilibrium = solve_stationary_root(1e15, params)

    assert stationarity["stationary_status"] == equilibrium["stationary_status"] == "stationary"
    assert equilibrium["output_power_w_stationary"] > 0
    assert stationarity["output_power_w_stationary"] == pytest.approx(
        equilibrium["output_power_w_stationary"], rel=2e-5,
    )


def test_constant_map_marks_threshold_and_nonphysical_points() -> None:
    params = _params()
    threshold_pump = 4e20
    cavity = replace(params.cavity, spontaneous_fraction=0)
    params = replace(params, B=0, C=0, cavity=cavity)
    threshold_loss = cavity.gain_coefficient * (threshold_pump / params.A - threshold_pump * params.tau21)
    regimes = calculate_regime_map(1e15, [0, threshold_pump, 8e20, 1e27], [threshold_loss], params)

    assert list(regimes["regime"]) == ["below", "threshold", "above", "invalid"]
    assert regimes.loc[0, "power_w"] == 0
    assert regimes.loc[2, "power_w"] > 0
    assert np.isnan(regimes.loc[3, "power_w"])

    dark = simulate_for_single_N(1e15, replace(params, pump_rate=8e20))
    assert dark.attrs[SOLVER_STATUSES_ATTR][0]["stationary_status"] == "unstable_dark"
    assert (dark["output_power_w"] == 0).all()


def test_pulse_map_solves_transient_and_reports_peak_power_and_energy() -> None:
    params = replace(_params(), pump_profile="gaussian", pump_center=1e-5, pump_sigma=2e-6)
    regimes = calculate_regime_map(1e15, [0, 1e21], [4e6, 1e7], params)

    assert list(regimes["regime"]) == ["below", "stimulated_pulse", "below", "below"]
    pulse = regimes.loc[1]
    assert pulse["power_w"] > 0 and pulse["output_energy_j"] > 0
    assert pulse["peak_net_gain"] > 0 and pulse["stimulated_fraction"] > 0.5
    assert regimes.loc[0, "output_energy_j"] == 0
