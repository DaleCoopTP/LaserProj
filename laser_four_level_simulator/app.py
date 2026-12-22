from __future__ import annotations

from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.dashboard import PROFILE_LABELS, line_chart, regime_chart, sample_curve, time_axis, time_unit
from src.experiment import Experiment, MapGrid, ProfileResult, calculate_experiment, collect_result_tables
from src.export import dataframe_to_csv_bytes, dataframes_to_excel_bytes
from src.lab import merge
from src.lab_ui import launch, show_lab
from src.model import pump_rate_at_time
from src.params import SUPPORTED_SOLVER_METHODS, CavityParams, SimulationParams
from src.plotting import REGIME_LABELS, build_pump_plot_times
from src.solver import POPULATION_COLUMNS, SOLVER_STATUSES_ATTR, SOLVER_WARNINGS_ATTR
from src.utils import normalize_distribution, parse_g0_values, parse_loss_values, parse_n_values, validate_positive


DEFAULT_N_TOTAL_VALUES = "1e15, 2e15, 5e15, 1e16"
DEFAULT_G0_VALUES = "0, 1e20, 5e20, 1e21"
DEFAULT_MAP_PUMPS = "0, 2e20, 4e20, 6e20, 8e20, 1e21"
DEFAULT_MAP_LOSSES = "1e6, 2e6, 4e6, 6e6, 8e6, 1e7"
STATIONARY_METHOD_LAST_POINT = "Последняя точка по времени"
STATIONARY_METHOD_ROOT = "Корневой решатель"
CALCULATION_MODE_BOTH = "Динамику и стационарный режим"
CALCULATION_MODE_TIME_ONLY = "Только динамику во времени"
CALCULATION_MODE_STATIONARY_ONLY = "Только стационарный режим"
SWEEP_MODE_N_TOTAL = "N_total"
SWEEP_MODE_G0 = "G0"
COMPARE_PROFILES = "Сравнить оба профиля"
DISPLAY_COLUMN_LABELS = {
    "N_total": "Полная концентрация N_total",
    "t": "Время t",
    "N1": "Населенность N1",
    "N2": "Населенность N2",
    "N3": "Населенность N3",
    "N4": "Населенность N4",
    "N_sum": "Сумма населенностей",
    "N3_minus_N2": "Инверсия N3 - N2",
    "relative_inversion": "Относительная инверсия",
    "conservation_error": "Ошибка сохранения",
    "N1_stationary": "Стационарная N1",
    "N2_stationary": "Стационарная N2",
    "N3_stationary": "Стационарная N3",
    "N4_stationary": "Стационарная N4",
    "N3_minus_N2_stationary": "Стационарная инверсия N3 - N2",
    "relative_inversion_stationary": "Относительная стационарная инверсия",
    "conservation_error_stationary": "Стационарная ошибка сохранения",
    "root_success": "Корневой решатель сошелся",
    "root_status": "Статус корневого решателя",
    "root_message": "Сообщение корневого решателя",
    "stationary_status": "Статус стационарной оценки",
    "A": "A",
    "B": "B",
    "C": "C",
    "pump_rate": "Скорость накачки G0",
    "tau43": "Время жизни tau43",
    "tau21": "Время жизни tau21",
    "t_start": "Начальное время t_start",
    "t_end": "Конечное время t_end",
    "num_points": "Число точек num_points",
    "method": "Метод решателя",
    "rtol": "Относительная точность rtol",
    "atol": "Абсолютная точность atol",
    "initial_distribution": "Начальное распределение",
    "pump_profile": "Профиль накачки",
    "pump_center": "Центр накачки pump_center",
    "pump_sigma": "Ширина накачки pump_sigma",
    "N_total_values": "Значения N_total",
    "G0": "G0",
    "G0_values": "Значения G0",
    "calculation_mode": "Режим расчета",
    "stationary_method": "Метод стационарной оценки",
    "loss_rate": "Полные потери κ, с⁻¹",
    "gain_coefficient": "Коэффициент усиления g, см³/с",
    "output_fraction": "Доля выходных потерь",
    "spontaneous_fraction": "Спонтанная эмиссия в моду β",
    "wavelength_nm": "Длина волны, нм",
    "mode_volume_cm3": "Объем моды, см³",
    "initial_photon_density": "Начальная плотность фотонов, см⁻³",
    "photon_density": "Плотность фотонов, см⁻³",
    "net_gain": "Усиление − потери, с⁻¹",
    "output_power_w": "Выходная мощность, Вт",
    "photon_density_stationary": "Стационарная плотность фотонов, см⁻³",
    "net_gain_stationary": "Стационарное усиление − потери, с⁻¹",
    "output_power_w_stationary": "Стационарная выходная мощность, Вт",
    "threshold_inversion": "Пороговая инверсия, см⁻³",
    "regime": "Режим",
    "power_w": "Мощность, Вт",
    "pump_margin": "G0 − R₃₂(N₂ + κ/g), см⁻³·с⁻¹",
    "peak_net_gain": "Пиковое усиление − потери, с⁻¹",
    "output_energy_j": "Энергия на выходе, Дж",
    "stimulated_fraction": "Доля стимулированной эмиссии",
    "calculation_status": "Статус расчета",
}
STATIONARY_STATUS_LABELS = {
    "stationary": "Стационарное решение",
    "transient": "Переходный процесс",
    "invalid_populations": "Недопустимые населенности или баланс",
    "incomplete": "Расчет не завершен",
    "root_failed": "Корневой решатель не сошелся",
    "unbalanced_flows": "Потоки между уровнями не уравновешены",
    "unchecked": "Стационарность не проверена",
    "no_equilibrium": "Нет допустимого равновесия",
    "unstable_dark": "Неустойчивое состояние без фотонов",
    "completed": "Завершен",
}


DEFAULT_SETTINGS = {
    "profile": PROFILE_LABELS["constant"],
    "sweep": SWEEP_MODE_G0,
    "cavity": True,
    "map_enabled": False,
    "concentrations": DEFAULT_N_TOTAL_VALUES,
    "pump_list": DEFAULT_G0_VALUES,
    "pump_single": 1e21,
    **asdict(CavityParams()),
    "t_start": 0.0,
    "t_end": 2e-5,
    "center": None,
    "sigma": None,
    "points": 1000,
    "method": "BDF",
    "rtol": 1e-6,
    "atol": 1e-9,
    "A": 1e6,
    "B": 1e-10,
    "C": 1e-30,
    "tau43": 1e-9,
    "tau21": 1e-9,
    "N1": 1.0,
    "N2": 0.0,
    "N3": 0.0,
    "N4": 0.0,
    "mode": CALCULATION_MODE_BOTH,
    "stationarity": STATIONARY_METHOD_LAST_POINT,
    "map_pumps": DEFAULT_MAP_PUMPS,
    "map_losses": DEFAULT_MAP_LOSSES,
    "map_density": None,
}
DEMO_SETTINGS = {
    **DEFAULT_SETTINGS,
    "profile": COMPARE_PROFILES,
    "concentrations": "2e15",
    "pump_list": "0, 2e20, 6e20, 1e21",
    "stationarity": STATIONARY_METHOD_ROOT,
    "map_enabled": True,
    "map_pumps": "0, 2e20, 6e20, 1e21",
    "map_losses": "1e6, 4e6, 6e6, 1e7",
}
SWEEP_LABELS = {SWEEP_MODE_G0: "Накачку G₀", SWEEP_MODE_N_TOTAL: "Концентрацию N_total"}

DYNAMICS = {
    "output_power_w": ("Выходная мощность", "Мощность, Вт"),
    "N3_minus_N2": ("Инверсия", "N₃ − N₂, см⁻³"),
    "populations": ("Населённости уровней", "Доля Nᵢ / N_total"),
    "N3": ("Верхний уровень N₃", "N₃, см⁻³"),
    "photon_density": ("Фотоны в резонаторе", "Плотность фотонов, см⁻³"),
    "net_gain": ("Запас усиления", "Усиление − потери, с⁻¹"),
    "pump": ("Профиль накачки", "G(t), см⁻³·с⁻¹"),
}
STATIONARY_METRICS = {
    "output_power_w_stationary": ("Выходная мощность", "Мощность, Вт"),
    "N3_minus_N2_stationary": DYNAMICS["N3_minus_N2"],
    "relative_inversion_stationary": ("Относительная инверсия", "(N₃ − N₂) / N_total"),
    "populations": DYNAMICS["populations"],
    "photon_density_stationary": DYNAMICS["photon_density"],
    "net_gain_stationary": DYNAMICS["net_gain"],
}


def _display_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "pump_profile": PROFILE_LABELS,
        "regime": REGIME_LABELS,
        "stationary_status": STATIONARY_STATUS_LABELS,
        "calculation_status": STATIONARY_STATUS_LABELS,
    }
    replacements = {column: df[column].replace(mapping) for column, mapping in labels.items() if column in df}
    return df.assign(**replacements).rename(columns=DISPLAY_COLUMN_LABELS)


def _can_use_log_y(df: pd.DataFrame, column: str) -> bool:
    return bool((df[column] > 0).all())


def _number(value: float, precision: int = 9) -> str:
    coefficient, _, exponent = f"{value:.{precision}g}".partition("e")
    coefficient = coefficient.replace(".", ",")
    if not exponent:
        return coefficient
    power = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"10{power}" if coefficient == "1" else f"{coefficient}·10{power}"


def _series_label(column: str, value: float) -> str:
    name = "G₀" if column == "G0" else "N"
    return f"{name} = {_number(value)}"


def _unique(values: list[float]) -> tuple[float, ...]:
    return tuple(dict.fromkeys(values))


def _apply_preset(settings: dict) -> None:
    st.session_state.update(settings)
    st.session_state.update(
        submit_requested=True, result_tabs="Динамика", trace_metric="output_power_w",
        trace_log=False, trace_limit=600, trace_series=parse_g0_values(settings["pump_list"]),
    )


def _request_map() -> None:
    st.session_state.update(cavity=True, map_enabled=True, submit_requested=True)


def _read_experiment() -> tuple[Experiment, bool]:
    for key, default in DEFAULT_SETTINGS.items():
        st.session_state.setdefault(key, default)
    # Streamlit discards the values of hidden widgets when switching modes.
    for key in ("pump_list", "pump_single", "stationarity"):
        st.session_state[key] = st.session_state[key]

    with st.container(key="primary_controls"):
        profile = st.selectbox(
            "Профиль накачки", (*PROFILE_LABELS.values(), COMPARE_PROFILES), key="profile",
            help="Сравнение использует одинаковый пик G₀ для постоянной накачки и гауссова импульса.",
        )
        gaussian = profile != PROFILE_LABELS["constant"]
        sweep = st.selectbox("Что перебирать", list(SWEEP_LABELS), format_func=SWEEP_LABELS.get, key="sweep")
        if sweep == SWEEP_MODE_G0:
            g0_values_text = st.text_input(
                "Значения G0, см⁻³·с⁻¹", key="pump_list",
                help="Введите скорости накачки через запятую. Каждое значение задаёт отдельную серию.",
            )
            pump = 0.0
        n_values_text = st.text_input(
            "Значения N_total, см⁻³", key="concentrations",
            help="Суммарная концентрация частиц на четырёх уровнях. Для перебора накачки берётся первое число.",
        )
        if sweep == SWEEP_MODE_N_TOTAL:
            g0_values_text = ""
            pump = st.number_input("Накачка G0, см⁻³·с⁻¹", min_value=0.0, format="%.6g", step=1e20, key="pump_single")
        else:
            st.caption("Используется первое значение N_total.")

    with st.container(key="model_options", gap=None):
        enable_cavity = st.checkbox(
            "Учитывать резонатор и генерацию", key="cavity",
            help="Добавляет расчёт фотонов, порога и выходной мощности.",
        )
        build_map = st.checkbox(
            "Построить карту режимов", disabled=not enable_cavity, key="map_enabled",
            help="Для каждой пары значений накачки G₀ и потерь κ выполняется отдельный расчёт.",
        )

    grid = None
    with st.expander("Сетка карты", expanded=build_map and enable_cavity, icon=":material/grid_on:", key="map_grid"):
        disabled = not (build_map and enable_cavity)
        map_pumps = st.text_input("Накачка G0 для карты", key="map_pumps", disabled=disabled)
        map_losses = st.text_input("Полные потери κ для карты, с⁻¹", key="map_losses", disabled=disabled)
        map_density = st.number_input(
            "N_total для карты, см⁻³", value=None, min_value=0.0, format="%.6g", step=1e14,
            placeholder="Первое значение N_total", disabled=disabled, key="map_density",
        )

    cavity_values = {}
    with st.expander("Резонатор", icon=":material/flare:"):
        for name in ("loss_rate", "gain_coefficient", "wavelength_nm", "mode_volume_cm3", "initial_photon_density"):
            cavity_values[name] = st.number_input(
                DISPLAY_COLUMN_LABELS[name], min_value=0.0, format="%.6g", key=name,
                step=DEFAULT_SETTINGS[name] / 10 or 1.0, disabled=not enable_cavity,
            )
        for name in ("output_fraction", "spontaneous_fraction"):
            cavity_values[name] = st.number_input(
                DISPLAY_COLUMN_LABELS[name], min_value=0.0, max_value=1.0, format="%.6g", key=name,
                step=DEFAULT_SETTINGS[name] / 10, disabled=not enable_cavity,
            )

    with st.expander("Время и решатель", icon=":material/timer:"):
        t_start = st.number_input("t_start, с", key="t_start", format="%.6g", step=1e-6)
        t_end = st.number_input("t_end, с", key="t_end", format="%.6g", step=1e-6)
        center = st.number_input("Центр гауссова импульса, с", value=None, format="%.6g", step=1e-7,
                                 placeholder="Середина интервала", disabled=not gaussian, key="center")
        sigma = st.number_input("Ширина импульса σ, с", value=None, format="%.6g", min_value=0.0, step=1e-7,
                                placeholder="10% интервала", disabled=not gaussian, key="sigma")
        num_points = st.number_input("Точек расчёта", min_value=2, key="points", step=100)
        method = st.selectbox("Метод решателя", SUPPORTED_SOLVER_METHODS, key="method")
        rtol = st.number_input("rtol", min_value=0.0, key="rtol", format="%.6g", step=1e-7)
        atol = st.number_input("atol", min_value=0.0, key="atol", format="%.6g", step=1e-10)

    with st.expander("Переходы и населённости", icon=":material/layers:"):
        st.caption("Коэффициенты рекомбинации с уровня 3 на уровень 2")
        a = st.number_input("A, с⁻¹", min_value=0.0, key="A", format="%.6g", step=1e5)
        b = st.number_input("B, см³/с", min_value=0.0, key="B", format="%.6g", step=1e-11)
        c = st.number_input("C, см⁶/с", min_value=0.0, key="C", format="%.6g", step=1e-31)
        tau43 = st.number_input("τ₄₃, с", min_value=0.0, key="tau43", format="%.6g", step=1e-10)
        tau21 = st.number_input("τ₂₁, с", min_value=0.0, key="tau21", format="%.6g", step=1e-10)
        st.caption("Начальное распределение частиц по уровням")
        levels = st.columns(2)
        fractions = tuple(
            levels[index % 2].number_input(f"Доля {level}", min_value=0.0, key=level, format="%.6g")
            for index, level in enumerate(POPULATION_COLUMNS)
        )

    with st.expander("Режим расчёта", icon=":material/functions:"):
        mode = st.selectbox(
            "Режим расчёта и вывода",
            (CALCULATION_MODE_BOTH, CALCULATION_MODE_TIME_ONLY, CALCULATION_MODE_STATIONARY_ONLY), key="mode",
        )
        if mode == CALCULATION_MODE_BOTH:
            stationarity = st.selectbox(
                "Как считать стационарные значения",
                (STATIONARY_METHOD_LAST_POINT, STATIONARY_METHOD_ROOT), key="stationarity",
                help="Последняя точка проверяет баланс в конце расчёта. Корневой решатель ищет равновесие при G(t_end).",
            )
        elif mode == CALCULATION_MODE_STATIONARY_ONLY:
            stationarity = STATIONARY_METHOD_ROOT
        else:
            stationarity = None

    n_values = _unique(parse_n_values(n_values_text))
    sweep_pumps = _unique(parse_g0_values(g0_values_text)) if sweep == SWEEP_MODE_G0 else ()
    initial, normalized = normalize_distribution(fractions)
    params = SimulationParams(
        A=a, B=b, C=c, pump_rate=sweep_pumps[0] if sweep_pumps else pump, tau43=tau43, tau21=tau21,
        t_start=t_start, t_end=t_end, num_points=num_points, method=method, rtol=rtol, atol=atol,
        initial_distribution=initial, pump_profile="gaussian" if profile == PROFILE_LABELS["gaussian"] else "constant",
        pump_center=center if gaussian and center is not None else (t_start + t_end) / 2,
        pump_sigma=sigma if gaussian and sigma is not None else max((t_end - t_start) / 10, 1e-30),
        cavity=CavityParams(**cavity_values) if enable_cavity else None,
    )
    if build_map and enable_cavity:
        density = n_values[0] if map_density is None else validate_positive(map_density, "N_total для карты")
        grid = MapGrid(density, _unique(parse_g0_values(map_pumps)), _unique(parse_loss_values(map_losses)))
    stationarity_code = {STATIONARY_METHOD_ROOT: "root", STATIONARY_METHOD_LAST_POINT: "endpoint", None: None}
    return Experiment(
        params, n_values, sweep_pumps, profile == COMPARE_PROFILES,
        mode != CALCULATION_MODE_STATIONARY_ONLY, stationarity_code[stationarity], grid,
    ), normalized


@st.cache_data(show_spinner=False, max_entries=12)
def _run_experiment(experiment: Experiment) -> list[ProfileResult]:
    return calculate_experiment(experiment)


def _power(value: float | None) -> str:
    if value is None:
        return "—"
    if 0 < value < 1e-3:
        return f"{_number(value * 1e6, 3)} мкВт"
    if 0 < value < 1:
        return f"{_number(value * 1e3, 3)} мВт"
    return f"{_number(value, 3)} Вт"


def _header(experiment: Experiment) -> None:
    params = experiment.params
    profile = "Сравнение профилей" if experiment.compare_profiles else f"{PROFILE_LABELS[params.pump_profile]} накачка"
    if experiment.sweep_pumps:
        fixed = f"N_total = {_number(experiment.concentration_values[0])} см⁻³"
    else:
        fixed = f"G₀ = {_number(params.pump_rate)} см⁻³·с⁻¹"
    context = [profile, fixed]
    if experiment.calculate_time:
        scale, unit = time_unit(max(abs(params.t_start), abs(params.t_end)))
        context.append(f"{_number(params.t_start / scale)}–{_number(params.t_end / scale)} {unit}")
    with st.container(key="lab_intro", gap=None):
        rays = "".join(f'<i style="--ray:{index}"></i>' for index in range(-12, 13))
        st.html(f'<div class="beam" aria-hidden="true">{rays}</div>')
        st.title("Четырёхуровневый лазер", anchor=False)
        st.markdown(" · ".join(context))


def _overview(experiment: Experiment, results: list[ProfileResult], tables: dict[str, pd.DataFrame]) -> None:
    params = experiment.params
    chamber = params.cavity
    count = len(experiment.sweep_pumps or experiment.concentration_values) * len(results)
    has_time = "time_solution" in tables
    valid_runs = 0
    peak = None
    if has_time:
        for result in results:
            trace = result.time_solution
            valid_values = [
                status[experiment.series_column] for status in trace.attrs[SOLVER_STATUSES_ATTR]
                if status["physical"] and status["solver_success"] and status["t_last"] == params.t_end
            ]
            valid_runs += len(valid_values)
            if chamber is not None and valid_values:
                maximum = trace.loc[trace[experiment.series_column].isin(valid_values), "output_power_w"].max()
                if np.isfinite(maximum):
                    peak = float(maximum) if peak is None else max(peak, float(maximum))

    stationary = tables.get("stationary")
    confirmed = int((stationary["stationary_status"] == "stationary").sum()) if stationary is not None else 0
    with st.container(key="results_overview"):
        columns = st.columns(3)
        if chamber is not None:
            if not has_time and confirmed:
                peak = float(stationary["output_power_w_stationary"].max())
            columns[0].metric(
                "Пиковая мощность" if has_time else "Макс. стационарная мощность", _power(peak),
                help="Максимум по всем допустимым сериям расчёта, включая скрытые на графике.",
            )
            columns[1].metric(
                "Пороговая инверсия", f"{_number(chamber.threshold_inversion, 3)} см⁻³",
                help="При N₃ − N₂ = κ/g усиление компенсирует потери резонатора.",
            )
        else:
            columns[0].metric("Рассчитано серий", count)
            columns[1].metric("Резонатор", "Выключен")
        if has_time:
            columns[2].metric(
                "Допустимые прогоны", f"{valid_runs} / {count}",
                help="Число серий, в которых решатель дошёл до конца интервала и выполнил физические проверки.",
            )
        else:
            columns[2].metric("Подтверждённое равновесие", f"{confirmed} / {count}")


def _dynamics_data(
    experiment: Experiment, results: list[ProfileResult], selected: list[float], metric: str,
    max_points: int,
) -> pd.DataFrame:
    series = experiment.series_column
    parts = []
    for result in results:
        trace = result.time_solution
        for value in selected:
            if metric == "pump":
                amplitude = value if experiment.sweep_pumps else experiment.params.pump_rate
                pump_params = replace(experiment.params, pump_profile=result.profile, pump_rate=amplitude)
                times = build_pump_plot_times(pump_params, max_points)
                group = pd.DataFrame({"t": times, "pump": [pump_rate_at_time(float(t), pump_params) for t in times]})
            else:
                group = trace.loc[trace[series] == value]
            if group.empty:
                continue
            profile = PROFILE_LABELS[result.profile]
            if metric == "populations":
                for column in POPULATION_COLUMNS:
                    curve = sample_curve(group, column, max_points)
                    parts.append(pd.DataFrame({
                        "t": curve["t"], "value": curve[column] / curve["N_total"], "series": column, "profile": profile,
                    }))
                continue
            curve = sample_curve(group, metric, max_points)
            parts.append(pd.DataFrame({
                "t": curve["t"], "value": curve[metric], "series": _series_label(series, value), "profile": profile,
            }))
    return pd.concat(parts, ignore_index=True)


def _dynamics(experiment: Experiment, results: list[ProfileResult]) -> None:
    chamber = experiment.params.cavity
    with st.container(key="dynamic_panel"):
        metrics = list(DYNAMICS) if chamber is not None else ["N3_minus_N2", "populations", "N3", "pump"]
        selectors = st.columns([1, 2, 0.18], vertical_alignment="bottom")
        metric = selectors[0].selectbox("Величина", metrics, format_func=lambda key: DYNAMICS[key][0], key="trace_metric")
        series = experiment.series_column
        options = list(experiment.sweep_pumps or experiment.concentration_values)
        if metric == "populations":
            selected = [selectors[1].selectbox("Серия", options, format_func=lambda v: _series_label(series, v),
                                               key="trace_level")]
        else:
            st.session_state.setdefault("trace_series", options.copy())
            selected = selectors[1].multiselect("Серии", options, placeholder="Выберите серии",
                                                format_func=lambda v: _series_label(series, v), key="trace_series")
        with selectors[2].popover("Настройки графика", icon=":material/tune:", key="chart_settings"):
            st.checkbox("Использовать логарифмическую шкалу по оси Y", key="trace_log")
            st.session_state.setdefault("trace_limit", 600)
            limit = st.number_input("Максимум точек на кривую графика", min_value=200, step=200, key="trace_limit",
                                    help="В выгрузке сохраняются все рассчитанные точки.")
        graph = st.container()
        if not selected:
            st.info("Выберите хотя бы одну серию для графика.")
            return

        frame = _dynamics_data(experiment, results, selected, metric, int(limit))
        frame, x_label = time_axis(frame)
        axis_scale = "linear"
        if st.session_state.trace_log:
            axis_scale = "log" if _can_use_log_y(frame, "value") else "symlog"
            if axis_scale == "symlog":
                graph.caption("Симметричная логарифмическая шкала сохраняет нули и отрицательные значения.")
        threshold = None
        if chamber is not None and metric in ("N3_minus_N2", "net_gain"):
            threshold = chamber.threshold_inversion if metric == "N3_minus_N2" else 0.0
            graph.caption("Пунктир отмечает порог." if metric == "N3_minus_N2" else "Выше нуля усиление превышает потери.")
        y_label = DYNAMICS[metric][1]
        if metric == "output_power_w" and 0 < frame["value"].max() < 1:
            frame["value"] *= 1000
            y_label = "Мощность, мВт"
        graph.altair_chart(line_chart(frame, x_label, y_label, axis_scale=axis_scale, threshold=threshold),
                           width="stretch")
        if experiment.compare_profiles:
            st.caption("При одинаковом пике G₀ сплошная линия показывает постоянную накачку, пунктирная — гауссову.")


def _stationary(experiment: Experiment, table: pd.DataFrame) -> None:
    if experiment.stationary_method == "root" and (
        experiment.compare_profiles or experiment.params.pump_profile == "gaussian"
    ):
        st.caption("Для гауссовой накачки корневой метод использует мгновенное значение накачки при t_end.")
    with st.container(key="stationary_panel"):
        choices = [key for key in STATIONARY_METRICS if key == "populations" or key in table.columns]
        metric = st.selectbox("Стационарная величина", choices, format_func=lambda key: STATIONARY_METRICS[key][0])
        accepted = table.loc[table["stationary_status"] == "stationary"]
        if accepted.empty:
            st.info("Стационарные значения не подтверждены. Причины указаны в таблице.")
        else:
            x = experiment.series_column
            units = "Накачка G₀, см⁻³·с⁻¹" if x == "G0" else "Полная концентрация N_total, см⁻³"
            frame = accepted.assign(x=accepted[x])
            if "pump_profile" in frame:
                frame = frame.assign(profile=frame["pump_profile"].map(PROFILE_LABELS))
            if metric == "populations":
                parts = [
                    frame.assign(series=level, value=frame[f"{level}_stationary"] / frame["N_total"])
                    for level in POPULATION_COLUMNS
                ]
                frame = pd.concat(parts, ignore_index=True)
            else:
                frame = frame.assign(series=STATIONARY_METRICS[metric][0], value=frame[metric])
            selected_columns = ["x", "value", "series"] + (["profile"] if "profile" in frame else [])
            st.altair_chart(line_chart(frame[selected_columns], units, STATIONARY_METRICS[metric][1], points_only=True),
                            width="stretch")
        st.dataframe(_display_dataframe(table), width="stretch", hide_index=True)


def _map(experiment: Experiment, table: pd.DataFrame | None) -> None:
    if table is None:
        with st.container(key="map_prompt"):
            st.subheader("Как потери влияют на генерацию?", anchor=False)
            st.write("Карта покажет режим работы для каждой пары значений накачки G₀ и потерь κ.")
            label = "Рассчитать карту" if st.session_state.cavity else "Включить резонатор и рассчитать карту"
            st.button(label, icon=":material/grid_on:", on_click=_request_map, type="primary",
                      help="Применить текущие настройки и рассчитать карту для выбранной сетки.")
        return
    selectors = st.columns(2)
    if experiment.compare_profiles:
        profile = selectors[0].selectbox("Накачка для карты", list(PROFILE_LABELS), format_func=PROFILE_LABELS.get)
        table = table.loc[table["pump_profile"] == profile]
    gaussian = table["pump_profile"].iloc[0] == "gaussian"
    labels = {"regime": "Режим", "power_w": "Пиковая мощность, Вт" if gaussian else "Стационарная мощность, Вт"}
    if gaussian:
        labels["output_energy_j"] = "Энергия, Дж"
    metric = selectors[1 if experiment.compare_profiles else 0].selectbox("Слой карты", list(labels), format_func=labels.get)
    st.caption(f"N_total = {_number(experiment.map_grid.n_total)} см⁻³ · {len(table)} расчётных ячеек")
    with st.container(key="map_panel"):
        st.altair_chart(regime_chart(table, metric, labels[metric]), width="stretch")
    if gaussian:
        st.caption("«Стимулированный импульс» отмечается, когда усиление превысило потери и вынужденная эмиссия преобладала.")
    else:
        st.caption("Граница генерации соответствует равенству усиления слабого сигнала и потерь.")
    with st.expander("Значения ячеек"):
        st.dataframe(_display_dataframe(table), width="stretch", hide_index=True)


def _details(
    experiment: Experiment, results: list[ProfileResult], tables: dict[str, pd.DataFrame],
) -> None:
    params = asdict(experiment.params)
    cavity = params.pop("cavity")
    if cavity is not None:
        params.update(cavity)
    params["pump_profile"] = " + ".join(result.profile for result in results)
    params["N_total_values"] = ", ".join(f"{value:.12g}" for value in experiment.concentration_values)
    if experiment.sweep_pumps:
        params["G0_values"] = ", ".join(f"{value:.12g}" for value in experiment.sweep_pumps)
    params["calculation_mode"] = (
        CALCULATION_MODE_BOTH if experiment.calculate_time and experiment.stationary_method is not None
        else CALCULATION_MODE_TIME_ONLY if experiment.calculate_time else CALCULATION_MODE_STATIONARY_ONLY
    )
    if experiment.stationary_method is not None:
        params["stationary_method"] = STATIONARY_METHOD_ROOT if experiment.stationary_method == "root" else STATIONARY_METHOD_LAST_POINT
    if experiment.map_grid is not None:
        params["N_total для карты"] = experiment.map_grid.n_total
        params["G0 для карты"] = ", ".join(str(value) for value in experiment.map_grid.pump_values)
        params["κ для карты"] = ", ".join(str(value) for value in experiment.map_grid.loss_values)

    inputs = pd.DataFrame([
        {"Параметр": DISPLAY_COLUMN_LABELS.get(key, key), "Значение": str(value)} for key, value in params.items()
    ])
    st.subheader("Скачать результаты", anchor=False)
    st.caption("Файлы содержат полные данные последнего расчёта, включая серии, скрытые на графике.")
    output = {"inputs": inputs, **tables}
    st.download_button("Скачать Excel", data=partial(dataframes_to_excel_bytes, output), icon=":material/download:",
                       file_name="laser_results.xlsx", on_click="ignore", type="primary",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    downloads = st.columns(3)
    for column, (key, label) in zip(downloads, (
        ("time_solution", "Динамика CSV"), ("stationary", "Стационарные значения CSV"), ("regime_map", "Карта CSV"),
    )):
        if key in tables:
            column.download_button(label, data=partial(dataframe_to_csv_bytes, tables[key]),
                                   file_name=f"laser_{key}.csv", mime="text/csv", on_click="ignore",
                                   icon=":material/description:", width="stretch")
    with st.expander("Входные параметры"):
        st.dataframe(inputs, width="stretch", hide_index=True)
    with st.expander("Диагностика решателей"):
        if "time_solution" in tables:
            trace = tables["time_solution"]
            relative_error = (trace["conservation_error"] / trace["N_total"]).max()
            st.caption(f"Максимальная относительная ошибка сохранения населённости · {relative_error:.3g}")
        for key, title in (
            ("time_solver", "Интегрирование"), ("root_solver", "Корневой решатель"),
            ("last_time_points", "Последние точки с неподтверждённой стационарностью"),
        ):
            if key in tables:
                st.markdown(f"**{title}**")
                st.dataframe(_display_dataframe(tables[key]), width="stretch", hide_index=True)
    if "time_solution" in tables and st.checkbox("Показать полную таблицу временного решения"):
        st.dataframe(_display_dataframe(tables["time_solution"]), width="stretch", hide_index=True)


def _accept_lab(values: dict) -> None:
    original = st.session_state.last_experiment[0]
    updated = merge(original, values)
    results = _run_experiment(updated)
    for result in results:
        if result.time_solution is None:
            continue
        for status in result.time_solution.attrs[SOLVER_STATUSES_ATTR]:
            if not status["solver_success"] or not status["physical"] or status["t_last"] != updated.params.t_end:
                raise ValueError("Одна из серий не прошла проверку. Сохранён предыдущий расчёт.")
    tables = collect_result_tables(results)
    p = updated.params
    settings = dict(
        profile=COMPARE_PROFILES if updated.compare_profiles else PROFILE_LABELS[p.pump_profile],
        sweep=updated.series_column, concentrations=", ".join(map(str, updated.concentration_values)),
        pump_single=p.pump_rate, cavity=p.cavity is not None, map_enabled=updated.map_grid is not None,
        points=p.num_points, center=p.pump_center, sigma=p.pump_sigma,
        mode=(CALCULATION_MODE_BOTH if updated.stationary_method else CALCULATION_MODE_TIME_ONLY)
        if updated.calculate_time else CALCULATION_MODE_STATIONARY_ONLY,
        stationarity=STATIONARY_METHOD_ROOT if updated.stationary_method == "root" else STATIONARY_METHOD_LAST_POINT,
    )
    if updated.sweep_pumps:
        settings["pump_list"] = ", ".join(map(str, updated.sweep_pumps))
    if p.cavity:
        settings.update(asdict(p.cavity))
    if updated.map_grid:
        grid = updated.map_grid
        settings.update(map_density=grid.n_total, map_pumps=", ".join(map(str, grid.pump_values)),
                        map_losses=", ".join(map(str, grid.loss_values)))
    for name in ("A", "B", "C", "tau43", "tau21", "t_start", "t_end", "method", "rtol", "atol"):
        settings[name] = getattr(p, name)
    settings.update(dict(zip(POPULATION_COLUMNS, p.initial_distribution)))
    options = updated.sweep_pumps or updated.concentration_values
    st.session_state.update(settings, trace_series=list(options), trace_level=options[0],
                            trace_metric="output_power_w" if p.cavity else "N3_minus_N2",
                            last_experiment=(updated, results, False, tables))
    st.success(f"Параметры из 3D применены. Пересчитано серий — {len(options) * len(results)}.")


def main() -> None:
    st.set_page_config(page_title="Четырёхуровневый лазер", page_icon=":material/flare:",
                       layout="wide", initial_sidebar_state=320)
    st.html(PROJECT_DIR / "ui.css")
    if transfer := st.session_state.pop("lab_transfer", None):
        try:
            _accept_lab(transfer)
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            st.error(f"Не удалось применить 3D-опыт. {exc}")
    with st.sidebar:
        with st.container(key="settings_header", horizontal=True, vertical_alignment="center"):
            st.subheader(":material/tune: Параметры", anchor=False, width="content")
            st.button("Сбросить", icon=":material/restart_alt:", type="tertiary",
                      help="Вернуть исходные параметры и пересчитать", on_click=_apply_preset,
                      args=(DEFAULT_SETTINGS,))
        candidate = None
        input_error = None
        try:
            candidate, normalized = _read_experiment()
        except ValueError as exc:
            input_error = str(exc)
        with st.container(key="run_control"):
            submit = st.button("Запустить симуляцию", type="primary", width="stretch", icon=":material/play_arrow:")
            st.button("Демо с картой режимов", icon=":material/science:", width="stretch",
                      help="Загрузить пример с двумя профилями накачки, четырьмя значениями G₀ и картой 4 × 4.",
                      on_click=_apply_preset, args=(DEMO_SETTINGS,))

    saved = st.session_state.get("last_experiment")
    if st.session_state.pop("submit_requested", False) or submit or saved is None:
        if input_error:
            st.error(input_error)
        else:
            try:
                with st.spinner("Считаем…"):
                    results = _run_experiment(candidate)
                    tables = collect_result_tables(results)
                if saved is not None:
                    old = saved[0]
                    options = candidate.sweep_pumps or candidate.concentration_values
                    if old.series_column != candidate.series_column or options != (old.sweep_pumps or old.concentration_values):
                        st.session_state.trace_series = list(options)
                        st.session_state.trace_level = options[0]
                saved = (candidate, results, normalized, tables)
                st.session_state["last_experiment"] = saved
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                st.error(f"Ошибка расчёта. {exc}")

    if saved is None:
        return
    experiment, results, normalized, tables = saved
    _header(experiment)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("3D-демонстрация", icon=":material/view_in_ar:", on_click=launch, args=("demo",))
        st.button("Показать в 3D" if experiment.calculate_time else "Рассчитать динамику в 3D",
                  icon=":material/science:", on_click=launch, args=("lab",))
    if st.session_state.get("lab_mode"):
        show_lab(experiment)
    if candidate != experiment:
        st.info("Показан последний расчёт. Нажмите «Запустить симуляцию», чтобы применить настройки.")
    if normalized:
        st.caption("В последнем расчёте начальные доли были нормированы к единице.")
    warnings = [
        f"{PROFILE_LABELS[result.profile]}: {warning}"
        for result in results if result.time_solution is not None
        for warning in result.time_solution.attrs.get(SOLVER_WARNINGS_ATTR, [])
    ]
    if warnings:
        st.warning("Некоторые прогоны требуют проверки. " + " ".join(warnings[:2])
                   + (" Полный статус приведён в диагностике." if len(warnings) > 2 else ""))

    _overview(experiment, results, tables)
    names = [name for key, name in (("time_solution", "Динамика"), ("stationary", "Стационарный режим"))
             if key in tables]
    names += ["Карта режимов", "Данные и экспорт"]
    panes = dict(zip(names, st.tabs(names, key="result_tabs")))
    if "Динамика" in panes:
        with panes["Динамика"]:
            _dynamics(experiment, results)
    if "Стационарный режим" in panes:
        with panes["Стационарный режим"]:
            _stationary(experiment, tables["stationary"])
    with panes["Карта режимов"]:
        _map(experiment, tables.get("regime_map"))
    with panes["Данные и экспорт"], st.container(key="export_panel"):
        _details(experiment, results, tables)


if __name__ == "__main__":
    main()
