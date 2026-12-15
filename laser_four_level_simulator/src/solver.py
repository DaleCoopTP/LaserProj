from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from .model import (
    NEGATIVE_POPULATION_TOLERANCE,
    POPULATION_COUNT,
    model_derivatives,
    output_power_w,
    photon_density_is_valid,
    population_flows_are_balanced,
    populations_are_valid,
)
from .params import SimulationParams
from .utils import validate_g0_values, validate_n_values, validate_positive


RESULT_COLUMNS = [
    "N_total",
    "t",
    "N1",
    "N2",
    "N3",
    "N4",
    "N_sum",
    "N3_minus_N2",
    "relative_inversion",
    "conservation_error",
]
POPULATION_COLUMNS = ["N1", "N2", "N3", "N4"]
CAVITY_RESULT_COLUMNS = ["photon_density", "net_gain", "output_power_w"]
SOLVER_WARNINGS_ATTR = "solver_warnings"
SOLVER_STATUSES_ATTR = "solver_statuses"
NEGATIVE_POPULATIONS_ATTR = "negative_population_detected"
NEGATIVE_POPULATION_N_VALUES_ATTR = "negative_population_n_values"
RELAXATION_TIMES = 80.0
LOCAL_STEPS_PER_SCALE = 6.0


def _build_result_dataframe(
    t_values: np.ndarray, states: np.ndarray, n_total: float, params: SimulationParams,
) -> pd.DataFrame:
    df = pd.DataFrame(states[:, :POPULATION_COUNT], columns=POPULATION_COLUMNS)
    df.insert(0, "t", t_values)
    df.insert(0, "N_total", n_total)
    df["N_sum"] = df[POPULATION_COLUMNS].sum(axis=1)
    df["N3_minus_N2"] = df["N3"] - df["N2"]
    df["relative_inversion"] = df["N3_minus_N2"] / n_total
    df["conservation_error"] = (df["N_sum"] - n_total).abs()
    if params.cavity is None:
        return df[RESULT_COLUMNS]

    cavity = params.cavity
    df["photon_density"] = states[:, POPULATION_COUNT]
    df["net_gain"] = cavity.gain_coefficient * df["N3_minus_N2"] - cavity.loss_rate
    df["output_power_w"] = output_power_w(df["photon_density"], cavity)
    return df[RESULT_COLUMNS + CAVITY_RESULT_COLUMNS]


def _extract_solution_arrays(solution: Any, y0: np.ndarray, t_start: float) -> tuple[np.ndarray, np.ndarray]:
    t_values = np.asarray(solution.t, dtype=float)
    raw_y = np.asarray(solution.y, dtype=float)

    if t_values.size == 0 or raw_y.size == 0:
        return np.array([t_start], dtype=float), y0.reshape(1, len(y0))

    populations = raw_y.T
    return t_values, populations


def _unique_sorted_times(times: np.ndarray) -> np.ndarray:
    return np.unique(np.asarray(times, dtype=float))


def _build_time_grid(params: SimulationParams, pulse_window: tuple[float, float] | None) -> np.ndarray:
    base_grid = np.linspace(params.t_start, params.t_end, params.num_points)
    if pulse_window is None:
        return base_grid

    pulse_start, pulse_end = pulse_window
    relaxation_end = min(params.t_end, pulse_end + RELAXATION_TIMES * max(params.pump_sigma, params.tau43, params.tau21))
    pulse_grid = np.linspace(pulse_start, pulse_end, 241)
    relaxation_grid = np.linspace(pulse_end, relaxation_end, 241)
    return _unique_sorted_times(np.concatenate([base_grid, pulse_grid, relaxation_grid]))


def _solve_ivp_segmented(y0: np.ndarray, n_total: float, params: SimulationParams) -> Any:
    pulse_window = params.gaussian_pulse_window()
    full_t_eval = _build_time_grid(params, pulse_window)
    breakpoints = sorted({params.t_start, params.t_end, *(pulse_window or ())})
    current_y = y0
    collected_t: list[np.ndarray] = []
    collected_y: list[np.ndarray] = []
    statuses: list[int] = []
    messages: list[str] = []
    success = True
    negative_population_detected = False

    def population_boundary(t: float, y: np.ndarray) -> float:
        return float(np.min(y[:POPULATION_COUNT]) / n_total + NEGATIVE_POPULATION_TOLERANCE)

    population_boundary.direction = -1

    for index, (segment_start, segment_end) in enumerate(zip(breakpoints[:-1], breakpoints[1:])):
        if segment_end <= segment_start:
            continue

        mask = (full_t_eval >= segment_start) & (full_t_eval <= segment_end)
        segment_t_eval = full_t_eval[mask]
        if segment_t_eval.size == 0 or segment_t_eval[-1] < segment_end:
            segment_t_eval = _unique_sorted_times(np.append(segment_t_eval, segment_end))
        solve_kwargs: dict[str, Any] = {
            "fun": lambda t, y: model_derivatives(t, y, params),
            "t_span": (segment_start, segment_end),
            "y0": current_y,
            "method": params.method,
            "t_eval": segment_t_eval,
            "rtol": params.rtol,
            "atol": params.atol,
            "events": population_boundary,
        }
        if (segment_start, segment_end) == pulse_window:
            solve_kwargs["max_step"] = max(params.pump_sigma / LOCAL_STEPS_PER_SCALE, np.nextafter(0.0, 1.0))
        if params.cavity is not None:
            solve_kwargs["t_eval"] = None
            solve_kwargs["dense_output"] = True

        try:
            solution = solve_ivp(**solve_kwargs)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            statuses.append(-1)
            messages.append(f"Ошибка интегрирования: {exc}")
            success = False
            break
        statuses.append(int(solution.status))
        messages.append(str(solution.message))
        success = success and bool(solution.success)
        event_times = getattr(solution, "t_events", None)
        negative_population_detected |= event_times is not None and bool(event_times[0].size)

        t_values, populations = _extract_solution_arrays(solution, current_y, segment_start)
        if params.cavity is not None and solution.sol is not None:
            requested_times = segment_t_eval[
                (segment_t_eval >= t_values[0]) & (segment_t_eval <= t_values[-1])
            ]
            t_values = _unique_sorted_times(np.concatenate([t_values, requested_times]))
            populations = solution.sol(t_values).T
        if index > 0 and collected_t and t_values.size > 0 and t_values[0] == collected_t[-1][-1]:
            t_values = t_values[1:]
            populations = populations[1:]
        if t_values.size > 0:
            collected_t.append(t_values)
            collected_y.append(populations.T)

        current_y = np.asarray(solution.y[:, -1], dtype=float) if np.asarray(solution.y).size else current_y
        if not solution.success:
            break

    if not collected_t:
        return SimpleNamespace(
            success=False,
            status=-1,
            message="; ".join(messages) or "Интегрирование не вернуло точек решения.",
            t=np.array([], dtype=float),
            y=np.empty((len(y0), 0)),
            negative_population_detected=False,
        )

    return SimpleNamespace(
        success=success,
        status=0 if success else statuses[-1],
        message="; ".join(messages),
        t=np.concatenate(collected_t),
        y=np.concatenate(collected_y, axis=1),
        negative_population_detected=negative_population_detected,
    )


def _solver_status(n_total: float, solution: Any) -> dict[str, float | int | bool | str]:
    return {
        "N_total": n_total,
        "solver_success": bool(solution.success),
        "solver_status": int(solution.status),
        "solver_message": str(solution.message),
    }


def simulate_for_single_N(N_total: float, params: SimulationParams) -> pd.DataFrame:
    n_total = validate_positive(N_total, "N_total")
    initial_fractions = np.asarray(params.initial_distribution, dtype=float)
    y0 = n_total * initial_fractions
    if params.cavity is not None:
        y0 = np.append(y0, params.cavity.initial_photon_density)
    solution = _solve_ivp_segmented(y0, n_total, params)

    t_values, states = _extract_solution_arrays(solution, y0, params.t_start)
    populations = states[:, :POPULATION_COUNT]
    df = _build_result_dataframe(t_values, states, n_total, params)

    status = _solver_status(n_total, solution)
    warnings: list[str] = []
    if not solution.success:
        warnings.append(f"Решатель не сошелся для N_total={n_total:g}: {solution.message}")

    negative_population_detected = solution.negative_population_detected or bool(
        (populations / n_total < -NEGATIVE_POPULATION_TOLERANCE).any()
    )
    physical = not negative_population_detected and populations_are_valid(populations, n_total)
    if params.cavity is not None:
        physical = physical and photon_density_is_valid(states[:, POPULATION_COUNT], params)
    if not solution.success or t_values[-1] != params.t_end:
        stationary_status = "incomplete"
    elif not physical:
        stationary_status = "invalid_populations"
    elif not population_flows_are_balanced(params.t_end, states[-1], n_total, params, rtol=1e-4):
        stationary_status = "transient"
    elif (
        params.cavity is not None
        and states[-1, POPULATION_COUNT] <= 10 * params.atol
        and df["net_gain"].iloc[-1] > 1e-6 * params.cavity.loss_rate
    ):
        stationary_status = "unstable_dark"
    else:
        stationary_status = "stationary"

    status.update(t_last=float(t_values[-1]), physical=physical, stationary_status=stationary_status)
    if not physical:
        warnings.append(
            f"Физически недопустимое состояние или нарушение баланса для N_total={n_total:g}."
        )

    df.attrs[SOLVER_STATUSES_ATTR] = [status]
    df.attrs[SOLVER_WARNINGS_ATTR] = warnings
    df.attrs[NEGATIVE_POPULATIONS_ATTR] = negative_population_detected
    df.attrs[NEGATIVE_POPULATION_N_VALUES_ATTR] = [n_total] if negative_population_detected else []

    return df


def simulate_for_many_N(N_values: list[float], params: SimulationParams) -> pd.DataFrame:
    validated_values = validate_n_values(N_values)
    return _combine_runs([simulate_for_single_N(value, params) for value in validated_values])


def simulate_for_many_G0(n_total: float, g0_values: list[float], params: SimulationParams) -> pd.DataFrame:
    frames = []
    for g0 in validate_g0_values(g0_values):
        frame = simulate_for_single_N(n_total, replace(params, pump_rate=g0))
        frame.insert(1, "G0", g0)
        frame.attrs[SOLVER_STATUSES_ATTR][0]["G0"] = g0
        frame.attrs[SOLVER_WARNINGS_ATTR] = [
            f"G0={g0:g}: {warning}" for warning in frame.attrs[SOLVER_WARNINGS_ATTR]
        ]
        frames.append(frame)
    return _combine_runs(frames)


def _combine_runs(frames: list[pd.DataFrame]) -> pd.DataFrame:
    result = pd.concat(frames, ignore_index=True)

    solver_statuses: list[dict[str, float | int | bool | str]] = []
    solver_warnings: list[str] = []
    negative_population_n_values: list[float] = []
    for frame in frames:
        solver_statuses.extend(frame.attrs.get(SOLVER_STATUSES_ATTR, []))
        solver_warnings.extend(frame.attrs.get(SOLVER_WARNINGS_ATTR, []))
        negative_population_n_values.extend(frame.attrs.get(NEGATIVE_POPULATION_N_VALUES_ATTR, []))

    result.attrs[SOLVER_STATUSES_ATTR] = solver_statuses
    result.attrs[SOLVER_WARNINGS_ATTR] = solver_warnings
    result.attrs[NEGATIVE_POPULATIONS_ATTR] = bool(negative_population_n_values)
    result.attrs[NEGATIVE_POPULATION_N_VALUES_ATTR] = negative_population_n_values
    return result
