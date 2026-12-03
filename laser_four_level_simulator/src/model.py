"""Физическая модель четырехуровневой лазерной системы."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .params import SimulationParams


POPULATION_COUNT = 4
NEGATIVE_POPULATION_TOLERANCE = 1e-9
POPULATION_BALANCE_TOLERANCE = 1e-6


def abc_recombination_rate(n3: float, params: SimulationParams) -> float:
    """Вычислить скорость рекомбинации ABC для перехода 3 -> 2."""
    return params.A * n3 + params.B * n3**2 + params.C * n3**3


def pump_rate_at_time(t: float, params: SimulationParams) -> float:
    """Вычислить скорость накачки в момент времени t."""
    if params.pump_profile == "gaussian":
        exponent = -0.5 * ((t - params.pump_center) / params.pump_sigma) ** 2
        return params.pump_rate * math.exp(exponent)
    return params.pump_rate


def populations_are_valid(populations: np.ndarray, n_total: float) -> bool:
    """Проверить конечность, неотрицательность и баланс с учетом округления."""
    relative = populations / n_total
    return bool(
        np.isfinite(relative).all()
        and (relative >= -NEGATIVE_POPULATION_TOLERANCE).all()
        and (np.abs(relative.sum(axis=-1) - 1.0) <= POPULATION_BALANCE_TOLERANCE).all()
    )


def population_flows_are_balanced(
    t: float, populations: np.ndarray, n_total: float, params: SimulationParams, rtol: float,
) -> bool:
    """В стационаре потоки через каждый переход равны потоку накачки."""
    _, n2, n3, n4 = populations
    pump = pump_rate_at_time(t, params)
    flows = np.array([n2 / params.tau21, abc_recombination_rate(n3, params), n4 / params.tau43])
    concentration_tol = NEGATIVE_POPULATION_TOLERANCE * n_total
    flow_atol = np.array([
        concentration_tol / params.tau21,
        abc_recombination_rate(max(n3, 0.0) + concentration_tol, params)
        - abc_recombination_rate(max(n3, 0.0), params),
        concentration_tol / params.tau43,
    ])
    return bool(np.isfinite(flows).all() and (np.abs(flows - pump) <= flow_atol + rtol * pump).all())


def _as_population_vector(y: ArrayLike) -> NDArray[np.float64]:
    """Вернуть конечный вектор населенностей в порядке N1, N2, N3, N4."""
    populations = np.asarray(y, dtype=float)
    if populations.size != POPULATION_COUNT:
        raise ValueError("Вектор населенностей должен содержать ровно четыре значения: N1, N2, N3, N4.")
    populations = populations.reshape(POPULATION_COUNT)
    if not np.isfinite(populations).all():
        raise ValueError("Вектор населенностей должен содержать только конечные значения.")
    return populations


def model_derivatives(t: float, y: ArrayLike, params: SimulationParams) -> NDArray[np.float64]:
    """Вернуть производные dN/dt для населенностей в порядке N1, N2, N3, N4.

    Реализованная модель:

    dN4/dt = G(t) - N4 / tau43
    dN3/dt = N4 / tau43 - R32
    dN2/dt = R32 - N2 / tau21
    dN1/dt = -G(t) + N2 / tau21

    где R32 = A * N3 + B * N3^2 + C * N3^3.
    """
    _, n2, n3, n4 = _as_population_vector(y)
    r32 = abc_recombination_rate(n3, params)
    current_pump_rate = pump_rate_at_time(t, params)

    # TODO: adjust this equation if the physicist provides a more precise model
    dn4_dt = current_pump_rate - n4 / params.tau43
    # TODO: adjust this equation if the physicist provides a more precise model
    dn3_dt = n4 / params.tau43 - r32
    # TODO: adjust this equation if the physicist provides a more precise model
    dn2_dt = r32 - n2 / params.tau21
    # TODO: adjust this equation if the physicist provides a more precise model
    dn1_dt = -current_pump_rate + n2 / params.tau21

    return np.array([dn1_dt, dn2_dt, dn3_dt, dn4_dt], dtype=float)
