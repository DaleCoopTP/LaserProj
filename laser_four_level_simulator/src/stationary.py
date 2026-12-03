"""Оценки стационарного состояния лазерной системы."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import root

from .model import model_derivatives, population_flows_are_balanced, populations_are_valid
from .params import SimulationParams
from .solver import SOLVER_STATUSES_ATTR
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
    """Вернуть порядок колонок стационарной таблицы."""
    if "G0" in df.columns:
        return ["G0", *STATIONARY_COLUMNS]
    return STATIONARY_COLUMNS


def get_last_time_points(df: pd.DataFrame) -> pd.DataFrame:
    """Вернуть последний рассчитанный срез и статус каждого прогона."""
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
    """Оставить стационарные значения только для проверенных последних точек."""
    last_rows = get_last_time_points(df)
    columns = _stationary_columns(last_rows)
    value_columns = STATIONARY_COLUMNS[1:]
    stationary_df = last_rows.rename(columns={
        column.removesuffix("_stationary"): column for column in value_columns
    })[columns + ["stationary_status"]].copy()
    stationary_df.loc[stationary_df["stationary_status"] != "stationary", value_columns] = np.nan
    return stationary_df


def get_stationary_from_root_table(root_df: pd.DataFrame) -> pd.DataFrame:
    """Сохранить статусы корней, скрыв непригодные значения для графиков и экспорта."""
    result = root_df[_stationary_columns(root_df) + ["stationary_status"]].copy()
    result.loc[result["stationary_status"] != "stationary", STATIONARY_COLUMNS[1:]] = np.nan
    return result


def solve_stationary_root(N_total: float, params: SimulationParams) -> dict[str, float | int | bool | str]:
    """Оценить стационарное состояние через решение dN/dt = 0 с условием сохранения."""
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

    try:
        result = root(equations, initial_guess)
    except Exception as exc:
        return {
            "N_total": n_total,
            "root_success": False,
            "root_status": -1,
            "root_message": f"Ошибка корневого решателя: {exc}",
            "stationary_status": "root_failed",
            "N1_stationary": float("nan"),
            "N2_stationary": float("nan"),
            "N3_stationary": float("nan"),
            "N4_stationary": float("nan"),
            "N3_minus_N2_stationary": float("nan"),
            "relative_inversion_stationary": float("nan"),
            "conservation_error_stationary": float("nan"),
        }

    populations = np.asarray(result.x, dtype=float)
    n1, n2, n3, n4 = populations
    n_sum = float(np.sum(populations))
    inversion = float(n3 - n2)
    conservation_error = abs(n_sum - n_total)
    if not result.success:
        stationary_status = "root_failed"
    elif not populations_are_valid(populations, n_total):
        stationary_status = "invalid_populations"
    elif not population_flows_are_balanced(params.t_end, populations, n_total, params, rtol=1e-6):
        stationary_status = "unbalanced_flows"
    else:
        stationary_status = "stationary"

    return {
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


def solve_stationary_for_many_N(n_values: list[float], params: SimulationParams) -> pd.DataFrame:
    return pd.DataFrame([solve_stationary_root(n_total, params) for n_total in validate_n_values(n_values)])


def solve_stationary_for_many_G0(n_total: float, g0_values: list[float], params: SimulationParams) -> pd.DataFrame:
    return pd.DataFrame([
        {"G0": g0, **solve_stationary_root(n_total, replace(params, pump_rate=g0))}
        for g0 in validate_g0_values(g0_values)
    ])
