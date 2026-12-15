from __future__ import annotations

from dataclasses import dataclass

from .utils import normalize_distribution, validate_finite, validate_non_negative, validate_positive


SUPPORTED_SOLVER_METHODS = ("RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA")
SUPPORTED_PUMP_PROFILES = ("constant", "gaussian")
GAUSSIAN_WINDOW_SIGMAS = 8.0


@dataclass(frozen=True)
class CavityParams:
    gain_coefficient: float = 1e-8
    loss_rate: float = 4e6
    output_fraction: float = 0.3
    spontaneous_fraction: float = 1e-4
    wavelength_nm: float = 1000.0
    mode_volume_cm3: float = 1e-3
    initial_photon_density: float = 0.0

    def __post_init__(self) -> None:
        for name in ("gain_coefficient", "loss_rate", "wavelength_nm", "mode_volume_cm3"):
            object.__setattr__(self, name, validate_positive(getattr(self, name), name))
        for name in ("output_fraction", "spontaneous_fraction"):
            value = validate_non_negative(getattr(self, name), name)
            if value > 1:
                raise ValueError(f"{name} должно быть от 0 до 1.")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "initial_photon_density", validate_non_negative(
            self.initial_photon_density, "initial_photon_density",
        ))

    @property
    def threshold_inversion(self) -> float:
        return self.loss_rate / self.gain_coefficient

    @property
    def output_loss_rate(self) -> float:
        return self.loss_rate * self.output_fraction


@dataclass(frozen=True)
class SimulationParams:
    A: float
    B: float
    C: float
    pump_rate: float
    tau43: float
    tau21: float
    t_start: float
    t_end: float
    num_points: int
    method: str
    rtol: float
    atol: float
    initial_distribution: tuple[float, float, float, float]
    pump_profile: str = "constant"
    pump_center: float = 0.0
    pump_sigma: float = 1.0
    cavity: CavityParams | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "A", validate_non_negative(self.A, "A"))
        object.__setattr__(self, "B", validate_non_negative(self.B, "B"))
        object.__setattr__(self, "C", validate_non_negative(self.C, "C"))
        object.__setattr__(self, "pump_rate", validate_non_negative(self.pump_rate, "pump_rate"))
        object.__setattr__(self, "tau43", validate_positive(self.tau43, "tau43"))
        object.__setattr__(self, "tau21", validate_positive(self.tau21, "tau21"))
        object.__setattr__(self, "rtol", validate_positive(self.rtol, "rtol"))
        object.__setattr__(self, "atol", validate_positive(self.atol, "atol"))
        object.__setattr__(self, "pump_center", validate_finite(self.pump_center, "pump_center"))
        object.__setattr__(self, "pump_sigma", validate_positive(self.pump_sigma, "pump_sigma"))

        t_start = validate_finite(self.t_start, "t_start")
        t_end = validate_finite(self.t_end, "t_end")
        if t_end <= t_start:
            raise ValueError("t_end должно быть больше t_start.")
        object.__setattr__(self, "t_start", t_start)
        object.__setattr__(self, "t_end", t_end)

        num_points = int(self.num_points)
        if num_points < 2:
            raise ValueError("num_points должно быть не меньше 2.")
        object.__setattr__(self, "num_points", num_points)

        if self.method not in SUPPORTED_SOLVER_METHODS:
            methods = ", ".join(SUPPORTED_SOLVER_METHODS)
            raise ValueError(f"method должен быть одним из: {methods}.")

        if self.pump_profile not in SUPPORTED_PUMP_PROFILES:
            profiles = ", ".join(SUPPORTED_PUMP_PROFILES)
            raise ValueError(f"pump_profile должен быть одним из: {profiles}.")

        normalized_distribution, _ = normalize_distribution(self.initial_distribution)
        object.__setattr__(self, "initial_distribution", normalized_distribution)

    def gaussian_pulse_window(self) -> tuple[float, float] | None:
        if self.pump_profile != "gaussian":
            return None
        start = max(self.t_start, self.pump_center - GAUSSIAN_WINDOW_SIGMAS * self.pump_sigma)
        end = min(self.t_end, self.pump_center + GAUSSIAN_WINDOW_SIGMAS * self.pump_sigma)
        return (start, end) if start < end else None
