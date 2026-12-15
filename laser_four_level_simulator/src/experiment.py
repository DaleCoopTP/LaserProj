from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from .params import SimulationParams
from .regimes import calculate_regime_map
from .solver import SOLVER_STATUSES_ATTR, simulate_for_many_G0, simulate_for_many_N
from .stationary import (
    get_last_time_points,
    get_stationary_from_root_table,
    get_stationary_from_time_solution,
    solve_stationary_for_many_G0,
    solve_stationary_for_many_N,
)


@dataclass(frozen=True)
class MapGrid:
    n_total: float
    pump_values: tuple[float, ...]
    loss_values: tuple[float, ...]


@dataclass(frozen=True)
class Experiment:
    params: SimulationParams
    concentration_values: tuple[float, ...]
    sweep_pumps: tuple[float, ...]
    compare_profiles: bool
    calculate_time: bool
    stationary_method: str | None
    map_grid: MapGrid | None

    @property
    def series_column(self) -> str:
        return "G0" if self.sweep_pumps else "N_total"


@dataclass
class ProfileResult:
    profile: str
    time_solution: pd.DataFrame | None = None
    stationary: pd.DataFrame | None = None
    root_solver: pd.DataFrame | None = None
    last_time_points: pd.DataFrame | None = None
    regime_map: pd.DataFrame | None = None


def calculate_experiment(experiment: Experiment) -> list[ProfileResult]:
    profiles = ("constant", "gaussian") if experiment.compare_profiles else (experiment.params.pump_profile,)
    concentrations = list(experiment.concentration_values)
    pumps = list(experiment.sweep_pumps)
    results = []
    for profile in profiles:
        params = replace(experiment.params, pump_profile=profile)
        result = ProfileResult(profile)
        if experiment.calculate_time:
            result.time_solution = (
                simulate_for_many_G0(concentrations[0], pumps, params) if pumps
                else simulate_for_many_N(concentrations, params)
            )
        if experiment.stationary_method == "root":
            result.root_solver = (
                solve_stationary_for_many_G0(concentrations[0], pumps, params) if pumps
                else solve_stationary_for_many_N(concentrations, params)
            )
            result.stationary = get_stationary_from_root_table(result.root_solver)
        elif experiment.stationary_method == "endpoint" and result.time_solution is not None:
            result.stationary = get_stationary_from_time_solution(result.time_solution)
            if (result.stationary["stationary_status"] != "stationary").any():
                endpoints = get_last_time_points(result.time_solution)
                result.last_time_points = endpoints.loc[endpoints["stationary_status"] != "stationary"]

        if experiment.map_grid is not None:
            grid = experiment.map_grid
            result.regime_map = calculate_regime_map(grid.n_total, list(grid.pump_values), list(grid.loss_values), params)
        results.append(result)
    return results


def collect_result_tables(results: list[ProfileResult]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for name in ("time_solution", "stationary", "root_solver", "last_time_points", "regime_map", "time_solver"):
        frames = []
        for result in results:
            if name == "time_solver":
                frame = (
                    pd.DataFrame(result.time_solution.attrs[SOLVER_STATUSES_ATTR])
                    if result.time_solution is not None else None
                )
            else:
                frame = getattr(result, name)
            if frame is not None:
                frames.append(frame.assign(pump_profile=result.profile) if len(results) > 1 else frame)
        if frames:
            tables[name] = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return tables
