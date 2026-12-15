from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.constants import c, h

from .params import CavityParams, SimulationParams


POPULATION_COUNT = 4
NEGATIVE_POPULATION_TOLERANCE = 1e-9
POPULATION_BALANCE_TOLERANCE = 1e-6


def abc_recombination_rate(n3: float, params: SimulationParams) -> float:
    return params.A * n3 + params.B * n3**2 + params.C * n3**3


def pump_rate_at_time(t: float, params: SimulationParams) -> float:
    if params.pump_profile == "gaussian":
        offset = (t - params.pump_center) / params.pump_sigma
        exponent = -0.5 * offset * offset
        return params.pump_rate * math.exp(exponent)
    return params.pump_rate


def output_power_w(photon_density: ArrayLike, cavity: CavityParams) -> NDArray[np.float64]:
    photon_energy = h * c / (cavity.wavelength_nm * 1e-9)
    return np.maximum(photon_density, 0.0) * (cavity.mode_volume_cm3 * cavity.output_loss_rate * photon_energy)


def photon_density_is_valid(photon_density: ArrayLike, params: SimulationParams) -> bool:
    density = np.asarray(photon_density)
    return bool(np.isfinite(density).all() and (density >= -10 * params.atol).all())


def populations_are_valid(populations: np.ndarray, n_total: float) -> bool:
    relative = populations / n_total
    return bool(
        np.isfinite(relative).all()
        and (relative >= -NEGATIVE_POPULATION_TOLERANCE).all()
        and (np.abs(relative.sum(axis=-1) - 1.0) <= POPULATION_BALANCE_TOLERANCE).all()
    )


def population_flows_are_balanced(
    t: float, populations: np.ndarray, n_total: float, params: SimulationParams, rtol: float,
) -> bool:
    _, n2, n3, n4 = populations[:POPULATION_COUNT]
    pump = pump_rate_at_time(t, params)
    recombination = abc_recombination_rate(n3, params)
    concentration_tol = NEGATIVE_POPULATION_TOLERANCE * n_total
    stimulated = 0.0
    if params.cavity is not None:
        cavity = params.cavity
        photons = populations[POPULATION_COUNT]
        gain = cavity.gain_coefficient * (n3 - n2)
        stimulated = gain * photons
        spontaneous = cavity.spontaneous_fraction * params.B * n3**2
        loss = cavity.loss_rate * photons
        photon_atol = (abs(gain) + cavity.loss_rate) * (10 * params.atol)
        photon_rtol = rtol * max(abs(stimulated), spontaneous, abs(loss))
        if not abs(stimulated + spontaneous - loss) <= photon_atol + photon_rtol:
            return False

    flows = np.array([n2 / params.tau21, recombination + stimulated, n4 / params.tau43])
    flow_atol = np.array([
        concentration_tol / params.tau21,
        abc_recombination_rate(max(n3, 0.0) + concentration_tol, params)
        - abc_recombination_rate(max(n3, 0.0), params),
        concentration_tol / params.tau43,
    ])
    return bool(np.isfinite(flows).all() and (np.abs(flows - pump) <= flow_atol + rtol * pump).all())


def _as_state_vector(y: ArrayLike, cavity: CavityParams | None) -> NDArray[np.float64]:
    populations = np.asarray(y, dtype=float)
    count = POPULATION_COUNT + int(cavity is not None)
    if populations.size != count:
        if cavity is not None:
            raise ValueError("Для резонатора нужны четыре населенности и плотность фотонов.")
        raise ValueError("Вектор населенностей должен содержать ровно четыре значения: N1, N2, N3, N4.")
    populations = populations.reshape(count)
    if not np.isfinite(populations).all():
        raise ValueError("Вектор населенностей должен содержать только конечные значения.")
    return populations


def model_derivatives(t: float, y: ArrayLike, params: SimulationParams) -> NDArray[np.float64]:
    cavity = params.cavity
    state = _as_state_vector(y, cavity)
    _, n2, n3, n4 = state[:POPULATION_COUNT]
    r32 = abc_recombination_rate(n3, params)
    current_pump_rate = pump_rate_at_time(t, params)
    if cavity is not None:
        photons = state[POPULATION_COUNT]
        stimulated = cavity.gain_coefficient * (n3 - n2) * photons
        r32 += stimulated

    dn4_dt = current_pump_rate - n4 / params.tau43
    dn3_dt = n4 / params.tau43 - r32
    dn2_dt = r32 - n2 / params.tau21
    dn1_dt = -current_pump_rate + n2 / params.tau21

    rates = [dn1_dt, dn2_dt, dn3_dt, dn4_dt]
    if cavity is not None:
        spontaneous = cavity.spontaneous_fraction * params.B * n3**2
        rates.append(stimulated + spontaneous - cavity.loss_rate * photons)
    return np.array(rates, dtype=float)
