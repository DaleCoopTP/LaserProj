from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from .model import abc_recombination_rate
from .params import CavityParams, SimulationParams
from .solver import SOLVER_STATUSES_ATTR, simulate_for_single_N
from .stationary import solve_stationary_root
from .utils import validate_g0_values, validate_positive


def _constant_pump_regime(
    n_total: float, params: SimulationParams, cavity: CavityParams,
) -> dict[str, float | str]:
    n3_threshold = params.pump_rate * params.tau21 + cavity.threshold_inversion
    pump_at_balance = abc_recombination_rate(n3_threshold, params)
    margin = params.pump_rate - pump_at_balance
    stationary = solve_stationary_root(n_total, params)
    status = stationary["stationary_status"]
    if status != "stationary":
        regime = "invalid" if status in {"invalid_populations", "no_equilibrium"} else "failed"
        power = np.nan
    else:
        if params.pump_rate == 0:
            regime = "below"
        elif abs(margin) <= 1e-6 * max(params.pump_rate, pump_at_balance):
            regime = "threshold"
        else:
            regime = "above" if margin > 0 else "below"
        power = stationary["output_power_w_stationary"]

    return {"regime": regime, "power_w": power, "pump_margin": margin, "calculation_status": status}


def _gaussian_pump_regime(
    n_total: float, params: SimulationParams, cavity: CavityParams,
) -> dict[str, float | str]:
    trace = simulate_for_single_N(n_total, params)
    status = trace.attrs[SOLVER_STATUSES_ATTR][0]
    finished = status["solver_success"] and status["t_last"] == params.t_end
    if not finished or not status["physical"]:
        regime = "failed" if not finished else "invalid"
        return {
            "regime": regime, "power_w": np.nan, "peak_net_gain": np.nan, "output_energy_j": np.nan,
            "stimulated_fraction": np.nan, "calculation_status": status["stationary_status"],
        }

    t = trace["t"].to_numpy()
    stimulated = cavity.gain_coefficient * trace["N3_minus_N2"].clip(lower=0) * trace["photon_density"].clip(lower=0)
    spontaneous = cavity.spontaneous_fraction * params.B * trace["N3"]**2
    induced_count = trapezoid(stimulated, x=t)
    emitted_count = induced_count + trapezoid(spontaneous, x=t)
    share = float(induced_count / emitted_count) if emitted_count > 0 else 0.0
    peak_gain = float(trace["net_gain"].max())
    if peak_gain <= 1e-6 * cavity.loss_rate:
        regime = "below"
    else:
        regime = "stimulated_pulse" if share > 0.5 else "transient_gain"
    return {
        "regime": regime,
        "power_w": float(trace["output_power_w"].max()),
        "peak_net_gain": peak_gain,
        "stimulated_fraction": share,
        "output_energy_j": float(trapezoid(trace["output_power_w"], x=t)),
        "calculation_status": "completed",
    }


def calculate_regime_map(
    n_total: float, pump_values: list[float], loss_values: list[float], params: SimulationParams,
) -> pd.DataFrame:
    n_total = validate_positive(n_total, "N_total")
    pumps = sorted(set(validate_g0_values(pump_values)))
    losses = sorted({validate_positive(value, "Потери резонатора") for value in loss_values})
    if not losses:
        raise ValueError("Укажите хотя бы одно значение потерь резонатора.")
    if params.cavity is None:
        raise ValueError("Для карты режимов включите резонатор.")

    calculate = _constant_pump_regime if params.pump_profile == "constant" else _gaussian_pump_regime
    rows = []
    for loss_rate in losses:
        cavity = replace(params.cavity, loss_rate=loss_rate)
        for g0 in pumps:
            run_params = replace(params, pump_rate=g0, cavity=cavity)
            rows.append({
                "N_total": n_total,
                "G0": g0,
                "pump_profile": params.pump_profile,
                "loss_rate": loss_rate,
                "threshold_inversion": cavity.threshold_inversion,
                **calculate(n_total, run_params, cavity),
            })
    return pd.DataFrame(rows)
