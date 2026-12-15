from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, brentq, root

from .model import (
    POPULATION_COUNT,
    abc_recombination_rate,
    model_derivatives,
    output_power_w,
    photon_density_is_valid,
    population_flows_are_balanced,
    populations_are_valid,
    pump_rate_at_time,
)
from .params import CavityParams, SimulationParams
from .solver import CAVITY_RESULT_COLUMNS, SOLVER_STATUSES_ATTR
from .utils import validate_g0_values, validate_n_values, validate_positive


STATIONARY_COLUMNS = [
    "N_total",
    "N1_stationary",
    "N2_stationary",
    "N3_stationary",
    "N4_stationary",
    "N3_minus_N2_stationary",
    "relative_inversion_stationary",
    "conservation_error_stationary",
]


def _stationary_columns(df: pd.DataFrame) -> list[str]:
    columns = ["G0", *STATIONARY_COLUMNS] if "G0" in df.columns else list(STATIONARY_COLUMNS)
    return columns + [
        f"{column}_stationary" for column in CAVITY_RESULT_COLUMNS
        if column in df.columns or f"{column}_stationary" in df.columns
    ]


def get_last_time_points(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("DataFrame временного решения пуст.")

    group_columns = ["N_total"]
    if "G0" in df.columns:
        group_columns = ["G0", "N_total"]

    time_solution = df.reset_index(drop=True)
    last_indices = time_solution.groupby(group_columns, sort=True)["t"].idxmax()
    last_rows = time_solution.loc[last_indices].reset_index(drop=True)
    statuses = {
        tuple(status[key] for key in group_columns): status["stationary_status"]
        for status in df.attrs.get(SOLVER_STATUSES_ATTR, [])
        if "stationary_status" in status and all(key in status for key in group_columns)
    }
    last_rows["stationary_status"] = [
        statuses.get(key, "unchecked")
        for key in last_rows[group_columns].itertuples(index=False, name=None)
    ]
    return last_rows


def get_stationary_from_time_solution(df: pd.DataFrame) -> pd.DataFrame:
    last_rows = get_last_time_points(df)
    columns = _stationary_columns(last_rows)
    value_columns = [column for column in columns if column.endswith("_stationary")]
    stationary_df = last_rows.rename(columns={
        column.removesuffix("_stationary"): column for column in value_columns
    })[columns + ["stationary_status"]].copy()
    stationary_df.loc[stationary_df["stationary_status"] != "stationary", value_columns] = np.nan
    return stationary_df


def get_stationary_from_root_table(root_df: pd.DataFrame) -> pd.DataFrame:
    columns = _stationary_columns(root_df)
    result = root_df[columns + ["stationary_status"]].copy()
    value_columns = [column for column in columns if column.endswith("_stationary")]
    result.loc[result["stationary_status"] != "stationary", value_columns] = np.nan
    return result


def _solve_cavity_state(n_total: float, params: SimulationParams, cavity: CavityParams) -> OptimizeResult:
    pump = pump_rate_at_time(params.t_end, params)
    n2, n4 = pump * params.tau21, pump * params.tau43
    available = n_total - n2 - n4
    n3_threshold = n2 + cavity.threshold_inversion
    beta_b = cavity.spontaneous_fraction * params.B

    def no_equilibrium() -> OptimizeResult:
        return OptimizeResult(
            success=False, status=-2, message="При заданной накачке нет допустимого стационарного состояния.",
            x=np.full(POPULATION_COUNT + 1, np.nan),
        )

    if available < 0:
        return no_equilibrium()

    if pump == 0:
        n3, photons = 0.0, 0.0
    elif beta_b == 0 and n3_threshold <= available and abc_recombination_rate(n3_threshold, params) < pump:
        n3 = n3_threshold
        photons = (pump - abc_recombination_rate(n3, params)) / cavity.loss_rate
    else:
        def nonmode_recombination(n3: float) -> float:
            return params.A * n3 + (1 - cavity.spontaneous_fraction) * params.B * n3**2 + params.C * n3**3

        def remaining_loss(n3: float) -> float:
            return cavity.gain_coefficient * (n3_threshold - n3)

        def imbalance(n3: float) -> float:
            if beta_b == 0:
                return abc_recombination_rate(n3, params) - pump
            return (nonmode_recombination(n3) - pump) * (remaining_loss(n3) / cavity.loss_rate) + beta_b * n3**2

        upper = min(n3_threshold, available)
        if imbalance(upper) < 0:
            return no_equilibrium()
        n3 = brentq(imbalance, 0.0, upper, xtol=np.nextafter(0.0, 1.0))
        if beta_b == 0:
            photons = 0.0
        elif remaining_loss(n3) >= cavity.loss_rate / 2:
            photons = beta_b * n3**2 / remaining_loss(n3)
        else:
            photons = max(0.0, (pump - nonmode_recombination(n3)) / cavity.loss_rate)

    state = np.array([available - n3, n2, n3, n4, photons], dtype=float)
    return OptimizeResult(success=True, status=1, message="Стационарные уравнения решены.", x=state)


def solve_stationary_root(N_total: float, params: SimulationParams) -> dict[str, float | int | bool | str]:
    n_total = validate_positive(N_total, "N_total")
    initial_guess = n_total * np.asarray(params.initial_distribution, dtype=float)
    if np.count_nonzero(initial_guess) <= 1:
        initial_guess = np.full(4, n_total / 4.0, dtype=float)

    def equations(y: np.ndarray) -> np.ndarray:
        derivatives = model_derivatives(params.t_end, y, params)
        conservation = np.sum(y) - n_total
        return np.array(
            [
                derivatives[0],
                derivatives[1],
                derivatives[2],
                conservation,
            ],
            dtype=float,
        )

    cavity = params.cavity
    try:
        result = root(equations, initial_guess) if cavity is None else _solve_cavity_state(n_total, params, cavity)
    except Exception as exc:
        result = OptimizeResult(
            success=False, status=-1, message=f"Ошибка корневого решателя: {exc}",
            x=np.full(POPULATION_COUNT + int(cavity is not None), np.nan),
        )

    state = np.asarray(result.x, dtype=float)
    populations = state[:POPULATION_COUNT]
    n1, n2, n3, n4 = populations
    n_sum = float(np.sum(populations))
    inversion = float(n3 - n2)
    conservation_error = abs(n_sum - n_total)
    if not result.success:
        stationary_status = "no_equilibrium" if result.status == -2 else "root_failed"
    elif not populations_are_valid(populations, n_total):
        stationary_status = "invalid_populations"
    elif cavity is not None and not photon_density_is_valid(state[POPULATION_COUNT], params):
        stationary_status = "invalid_populations"
    elif not population_flows_are_balanced(params.t_end, state, n_total, params, rtol=1e-6):
        stationary_status = "unbalanced_flows"
    else:
        stationary_status = "stationary"

    row = {
        "N_total": n_total,
        "root_success": bool(result.success),
        "root_status": int(result.status),
        "root_message": str(result.message),
        "stationary_status": stationary_status,
        "N1_stationary": float(n1),
        "N2_stationary": float(n2),
        "N3_stationary": float(n3),
        "N4_stationary": float(n4),
        "N3_minus_N2_stationary": inversion,
        "relative_inversion_stationary": inversion / n_total,
        "conservation_error_stationary": conservation_error,
    }
    if cavity is not None:
        photons = state[POPULATION_COUNT]
        row.update(
            photon_density_stationary=float(photons),
            net_gain_stationary=float(cavity.gain_coefficient * inversion - cavity.loss_rate),
            output_power_w_stationary=float(output_power_w(photons, cavity)),
        )
    return row


def solve_stationary_for_many_N(n_values: list[float], params: SimulationParams) -> pd.DataFrame:
    return pd.DataFrame([solve_stationary_root(n_total, params) for n_total in validate_n_values(n_values)])


def solve_stationary_for_many_G0(n_total: float, g0_values: list[float], params: SimulationParams) -> pd.DataFrame:
    return pd.DataFrame([
        {"G0": g0, **solve_stationary_root(n_total, replace(params, pump_rate=g0))}
        for g0 in validate_g0_values(g0_values)
    ])
