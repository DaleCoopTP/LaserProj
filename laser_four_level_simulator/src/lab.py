"""Translate between the single trace in the 3D view and the original experiment."""
from dataclasses import asdict, replace

import numpy as np

from .experiment import Experiment
from .params import CavityParams, SimulationParams
from .solver import SOLVER_STATUSES_ATTR, simulate_for_single_N


def controls(experiment: Experiment, value: float, profile: str) -> dict:
    p = experiment.params
    fields = asdict(p)
    fields.pop("cavity")
    fields.update(asdict(p.cavity or CavityParams()))
    fields.update(cavity=p.cavity is not None, pump_profile=profile)
    if profile == "constant" and not experiment.compare_profiles:
        fields.update(pump_center=(p.t_start + p.t_end) / 2, pump_sigma=(p.t_end - p.t_start) / 10)
    fields["density"] = experiment.concentration_values[0] if experiment.sweep_pumps else value
    if experiment.sweep_pumps:
        fields["pump_rate"] = value
    return fields


def demo_controls() -> dict:
    p = SimulationParams(
        A=1e6, B=1e-10, C=1e-30, pump_rate=1e21, tau43=1e-9, tau21=1e-9,
        t_start=0, t_end=2e-5, num_points=1000, method="BDF", rtol=1e-6, atol=1e-9,
        initial_distribution=(1, 0, 0, 0), pump_center=1e-5, pump_sigma=2e-6,
        cavity=CavityParams(),
    )
    return controls(Experiment(p, (1e15,), (), False, True, None, None), 1e15, "constant")


def parameters(values: dict) -> SimulationParams:
    cavity = CavityParams(**{k: values[k] for k in CavityParams.__dataclass_fields__}) if values["cavity"] else None
    kwargs = {k: values[k] for k in SimulationParams.__dataclass_fields__ if k != "cavity"}
    return SimulationParams(**kwargs, cavity=cavity)


def trace(values: dict) -> dict:
    p = parameters(values)
    frame = simulate_for_single_N(values["density"], p)
    status = frame.attrs[SOLVER_STATUSES_ATTR][0]
    if not status["solver_success"] or not status["physical"] or status["t_last"] != p.t_end:
        raise ValueError("Расчёт не завершён или нарушен баланс населённостей. Проверьте параметры.")
    cols = ["t", "N1", "N2", "N3", "N4", "N3_minus_N2"]
    if p.cavity:
        cols.extend(["photon_density", "net_gain", "output_power_w"])
    if not np.isfinite(frame[cols].values).all():
        raise ValueError("Обнаружены некорректные значения.")
    return frame[cols].to_dict("list")


def merge(original: Experiment, values: dict) -> Experiment:
    """Keep the original comparison axis and profile selection intact."""
    p = parameters(values)
    if original.compare_profiles:
        p = replace(p, pump_profile="gaussian")
    elif p.pump_profile == "constant":
        p = replace(p, pump_center=(p.t_start + p.t_end) / 2, pump_sigma=max((p.t_end - p.t_start) / 10, 1e-30))
    pumps, densities = original.sweep_pumps, original.concentration_values
    if pumps:
        if len(pumps) == 1:
            pumps = (values["pump_rate"],)
        p = replace(p, pump_rate=pumps[0])
        densities = (values["density"], *densities[1:])
    elif len(densities) == 1:
        densities = (values["density"],)
    return replace(original, params=p, sweep_pumps=pumps, concentration_values=densities,
                   map_grid=original.map_grid if p.cavity else None)
