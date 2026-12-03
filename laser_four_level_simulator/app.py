"""Streamlit-интерфейс симулятора четырехуровневой лазерной системы."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.export import dataframe_to_csv_bytes, dataframes_to_excel_bytes
from src.params import SUPPORTED_SOLVER_METHODS, SimulationParams
from src.plotting import (
    DEFAULT_MAX_PLOT_POINTS,
    plot_N3_vs_time,
    plot_inversion_vs_time,
    plot_pump_rate_vs_time,
    plot_relative_populations_vs_time,
    plot_relative_stationary_populations,
    plot_relative_stationary_inversion,
    plot_stationary_inversion,
)
from src.solver import (
    SOLVER_STATUSES_ATTR,
    SOLVER_WARNINGS_ATTR,
    simulate_for_many_G0,
    simulate_for_many_N,
)
from src.stationary import (
    get_last_time_points,
    get_stationary_from_root_table,
    get_stationary_from_time_solution,
    solve_stationary_for_many_G0,
    solve_stationary_for_many_N,
)
from src.utils import normalize_distribution, parse_g0_values, parse_n_values


DEFAULT_N_TOTAL_VALUES = "1e15, 2e15, 5e15, 1e16"
DEFAULT_G0_VALUES = "0, 1e20, 5e20, 1e21"
STATIONARY_METHOD_LAST_POINT = "Последняя точка по времени"
STATIONARY_METHOD_ROOT = "Корневой решатель"
CALCULATION_MODE_BOTH = "Динамику и стационарный режим"
CALCULATION_MODE_TIME_ONLY = "Только динамику во времени"
CALCULATION_MODE_STATIONARY_ONLY = "Только стационарный режим"
SWEEP_MODE_N_TOTAL = "N_total"
SWEEP_MODE_G0 = "G0"
PUMP_PROFILE_LABELS = {
    "Постоянная": "constant",
    "Гауссова": "gaussian",
}
CALCULATION_MODE_HINTS = {
    CALCULATION_MODE_BOTH: "Будут выведены временные и стационарные графики.",
    CALCULATION_MODE_TIME_ONLY: "Будут выведены только временные графики.",
    CALCULATION_MODE_STATIONARY_ONLY: "Будут выведены только стационарные графики.",
}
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
    "sweep_parameter": "Параметр перебора",
    "calculation_mode": "Режим расчета",
    "stationary_method": "Метод стационарной оценки",
    "max_plot_points": "Максимум точек на кривую графика",
    "prepare_downloads": "Подготовка файлов для скачивания",
}
STATIONARY_STATUS_LABELS = {
    "stationary": "Стационарное решение",
    "transient": "Переходный процесс",
    "invalid_populations": "Недопустимые населенности или баланс",
    "incomplete": "Расчет не завершен",
    "root_failed": "Корневой решатель не сошелся",
    "unbalanced_flows": "Потоки между уровнями не уравновешены",
    "unchecked": "Стационарность не проверена",
}


def _show_pyplot(fig) -> None:
    """Показать и закрыть Matplotlib-график в Streamlit."""
    st.pyplot(fig)
    plt.close(fig)


def _build_parameter_table(params: SimulationParams, n_values: list[float]) -> pd.DataFrame:
    """Вернуть компактную таблицу входных параметров."""
    values = asdict(params)
    values["N_total_values"] = ", ".join(f"{value:.6g}" for value in n_values)
    return pd.DataFrame([values])


def _display_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Вернуть копию DataFrame с русскими названиями колонок для интерфейса."""
    if "stationary_status" in df.columns:
        df = df.assign(stationary_status=df["stationary_status"].replace(STATIONARY_STATUS_LABELS))
    return df.rename(columns=DISPLAY_COLUMN_LABELS)


def _can_use_log_y(df: pd.DataFrame, column: str) -> bool:
    """Вернуть True, если все значения выбранной колонки положительные."""
    return bool((df[column] > 0).all())


@st.cache_data(show_spinner=False)
def _simulate_for_many_N_cached(n_values: tuple[float, ...], params: SimulationParams) -> pd.DataFrame:
    """Запустить и закэшировать симуляции для нескольких значений N_total."""
    return simulate_for_many_N(list(n_values), params)


@st.cache_data(show_spinner=False)
def _simulate_for_many_G0_cached(n_total: float, g0_values: tuple[float, ...], params: SimulationParams) -> pd.DataFrame:
    """Запустить и закэшировать симуляции для нескольких значений G0."""
    return simulate_for_many_G0(n_total, list(g0_values), params)


@st.cache_data(show_spinner=False)
def _solve_root_for_sweep_cached(
    sweep_mode: str,
    reference_n_total: float,
    n_values: tuple[float, ...],
    g0_values: tuple[float, ...],
    params: SimulationParams,
) -> pd.DataFrame:
    """Вычислить и закэшировать root-оценки для текущего параметра перебора."""
    if sweep_mode == SWEEP_MODE_G0:
        return solve_stationary_for_many_G0(reference_n_total, list(g0_values), params)
    return solve_stationary_for_many_N(list(n_values), params)


def main() -> None:
    """Запустить Streamlit-приложение."""
    st.set_page_config(page_title="Симулятор четырехуровневой лазерной системы", layout="wide")
    st.title("Симулятор четырехуровневой лазерной системы")

    with st.sidebar:
        with st.expander("Параметры модели", expanded=False):
            a_value = st.number_input("A", min_value=0.0, value=1.0e6, format="%.6e")
            b_value = st.number_input("B", min_value=0.0, value=1.0e-10, format="%.6e")
            c_value = st.number_input("C", min_value=0.0, value=1.0e-30, format="%.6e")
            pump_rate = st.number_input("G0 = pump_rate", min_value=0.0, value=1.0e21, format="%.6e")
            pump_profile_label = st.selectbox("Профиль накачки", tuple(PUMP_PROFILE_LABELS), index=0)
            tau43 = st.number_input("tau43", min_value=0.0, value=1.0e-9, format="%.6e")
            tau21 = st.number_input("tau21", min_value=0.0, value=1.0e-9, format="%.6e")

        with st.expander("Настройки времени", expanded=False):
            t_start = st.number_input("t_start", value=0.0, format="%.6e")
            t_end = st.number_input("t_end", value=2.0e-5, format="%.6e")
            num_points = st.number_input("num_points", min_value=2, value=1000, step=1)
            method = st.selectbox("Метод решателя", SUPPORTED_SOLVER_METHODS, index=4)
            default_center = (t_start + t_end) / 2.0
            default_sigma = max((t_end - t_start) / 10.0, 1.0e-30)
            pump_center = st.number_input("Центр гаусса pump_center", value=default_center, format="%.6e")
            pump_sigma = st.number_input(
                "Ширина гаусса pump_sigma",
                min_value=1.0e-30,
                value=default_sigma,
                format="%.6e",
            )
            st.caption("pump_center и pump_sigma используются при профиле накачки «Гауссова».")

        with st.expander("Точности решателя", expanded=False):
            rtol = st.number_input("rtol", min_value=0.0, value=1.0e-6, format="%.6e")
            atol = st.number_input("atol", min_value=0.0, value=1.0e-9, format="%.6e")

        with st.expander("Начальное распределение", expanded=False):
            initial_n1_fraction = st.number_input("initial_N1_fraction", min_value=0.0, value=1.0, format="%.6e")
            initial_n2_fraction = st.number_input("initial_N2_fraction", min_value=0.0, value=0.0, format="%.6e")
            initial_n3_fraction = st.number_input("initial_N3_fraction", min_value=0.0, value=0.0, format="%.6e")
            initial_n4_fraction = st.number_input("initial_N4_fraction", min_value=0.0, value=0.0, format="%.6e")

        with st.expander("Параметр перебора", expanded=False):
            sweep_mode = st.selectbox("Что перебирать", (SWEEP_MODE_N_TOTAL, SWEEP_MODE_G0), index=0)
            n_values_text = st.text_area("Значения N_total", value=DEFAULT_N_TOTAL_VALUES, height=130)
            if sweep_mode == SWEEP_MODE_N_TOTAL:
                g0_values_text = DEFAULT_G0_VALUES
            else:
                g0_values_text = st.text_area("Значения G0", value=DEFAULT_G0_VALUES, height=130)
        st.header("Режим расчета")
        calculation_mode = st.selectbox(
            "Режим расчета и вывода",
            (CALCULATION_MODE_BOTH, CALCULATION_MODE_TIME_ONLY, CALCULATION_MODE_STATIONARY_ONLY),
            index=0,
        )
        st.caption(CALCULATION_MODE_HINTS[calculation_mode])
        calculate_time = calculation_mode in (CALCULATION_MODE_BOTH, CALCULATION_MODE_TIME_ONLY)
        calculate_stationary = calculation_mode in (CALCULATION_MODE_BOTH, CALCULATION_MODE_STATIONARY_ONLY)
        if calculate_time:
            use_log_y = st.checkbox("Использовать логарифмическую шкалу по оси Y", value=False)
            show_raw_solution_table = st.checkbox("Показать полную таблицу временного решения", value=False)
            max_plot_points = st.number_input(
                "Максимум точек на кривую графика",
                min_value=200,
                value=DEFAULT_MAX_PLOT_POINTS,
                step=200,
            )
        else:
            use_log_y = False
            show_raw_solution_table = False
            max_plot_points = DEFAULT_MAX_PLOT_POINTS
        if calculation_mode == CALCULATION_MODE_STATIONARY_ONLY:
            stationary_method = STATIONARY_METHOD_ROOT
            st.caption("В режиме только стационарного расчета используется корневой решатель.")
        elif calculate_stationary:
            stationary_method = st.selectbox(
                "Как считать стационарные значения",
                (STATIONARY_METHOD_LAST_POINT, STATIONARY_METHOD_ROOT),
                index=0,
            )
            st.caption("Этот выбор меняет данные стационарных таблиц и графиков, а не их количество.")
        else:
            stationary_method = STATIONARY_METHOD_LAST_POINT
        prepare_downloads = st.checkbox("Подготовить файлы для скачивания", value=False)
        run_simulation = st.button("Запустить симуляцию", type="primary")

    if not run_simulation:
        return

    try:
        n_values = parse_n_values(n_values_text)
        g0_values = parse_g0_values(g0_values_text) if sweep_mode == SWEEP_MODE_G0 else [pump_rate]
        reference_n_total = n_values[0]
        initial_distribution, was_normalized = normalize_distribution(
            (
                initial_n1_fraction,
                initial_n2_fraction,
                initial_n3_fraction,
                initial_n4_fraction,
            )
        )
        if was_normalized:
            st.warning("Начальные доли были нормализованы, потому что их сумма не равна 1.")

        params = SimulationParams(
            A=a_value,
            B=b_value,
            C=c_value,
            pump_rate=pump_rate,
            tau43=tau43,
            tau21=tau21,
            t_start=t_start,
            t_end=t_end,
            num_points=int(num_points),
            method=method,
            rtol=rtol,
            atol=atol,
            initial_distribution=initial_distribution,
            pump_profile=PUMP_PROFILE_LABELS[pump_profile_label],
            pump_center=pump_center,
            pump_sigma=pump_sigma,
        )

        results_df: pd.DataFrame | None = None
        series_column = "G0" if sweep_mode == SWEEP_MODE_G0 else "N_total"
        x_column = series_column
        if calculate_time:
            if sweep_mode == SWEEP_MODE_G0:
                results_df = _simulate_for_many_G0_cached(reference_n_total, tuple(g0_values), params)
            else:
                results_df = _simulate_for_many_N_cached(tuple(n_values), params)
    except Exception as exc:
        st.error(f"Ошибка ввода или симуляции: {exc}")
        return

    if results_df is not None:
        for warning in results_df.attrs.get(SOLVER_WARNINGS_ATTR, []):
            st.warning(warning)

    root_df: pd.DataFrame | None = None
    stationary_df: pd.DataFrame | None = None
    rejected_endpoints: pd.DataFrame | None = None
    if calculate_stationary:
        if stationary_method == STATIONARY_METHOD_ROOT:
            root_df = _solve_root_for_sweep_cached(sweep_mode, reference_n_total, tuple(n_values), tuple(g0_values), params)
            stationary_df = get_stationary_from_root_table(root_df)
            if params.pump_profile == "gaussian":
                st.warning("Для гауссовой накачки корневой решатель оценивает мгновенное стационарное состояние при t_end.")
        elif results_df is not None:
            stationary_df = get_stationary_from_time_solution(results_df)
            if (stationary_df["stationary_status"] != "stationary").any():
                endpoints = get_last_time_points(results_df)
                rejected_endpoints = endpoints[endpoints["stationary_status"] != "stationary"]

        if stationary_df is not None and (stationary_df["stationary_status"] != "stationary").any():
            st.warning("Для части параметров стационарное значение не подтверждено. Причины указаны в таблице.")

    use_log_y_for_n3 = False
    use_log_y_for_inversion = False
    if use_log_y and results_df is not None:
        use_log_y_for_n3 = True
        use_log_y_for_inversion = True
        if not _can_use_log_y(results_df, "N3"):
            st.warning("Для логарифмического графика N3(t) нулевые и отрицательные точки не отображаются.")

    st.header("Входные данные")
    st.subheader("Входные параметры")
    parameter_table = _build_parameter_table(params, [reference_n_total] if sweep_mode == SWEEP_MODE_G0 else n_values)
    parameter_table["sweep_parameter"] = sweep_mode
    parameter_table["calculation_mode"] = calculation_mode
    if calculate_stationary:
        parameter_table["stationary_method"] = stationary_method
    parameter_table["max_plot_points"] = max_plot_points if calculate_time else "не используется"
    parameter_table["prepare_downloads"] = prepare_downloads
    if sweep_mode == SWEEP_MODE_G0:
        parameter_table["G0_values"] = ", ".join(f"{value:.6g}" for value in g0_values)
    st.dataframe(_display_dataframe(parameter_table), width="stretch")

    if results_df is not None:
        st.header("Динамика во времени")
        st.subheader("Профиль накачки G(t)")
        _show_pyplot(plot_pump_rate_vs_time(
            params, max_points=int(max_plot_points),
            g0_values=g0_values if sweep_mode == SWEEP_MODE_G0 else None,
        ))

        st.subheader("N3(t)")
        _show_pyplot(
            plot_N3_vs_time(
                results_df,
                use_log_y=use_log_y_for_n3,
                series_column=series_column,
                max_points_per_series=int(max_plot_points),
            )
        )

        st.subheader("Инверсия населенностей N3 - N2")
        _show_pyplot(
            plot_inversion_vs_time(
                results_df,
                use_log_y=use_log_y_for_inversion,
                series_column=series_column,
                max_points_per_series=int(max_plot_points),
            )
        )

        st.subheader("Все относительные населенности на одном графике")
        first_series_value = g0_values[0] if sweep_mode == SWEEP_MODE_G0 else n_values[0]
        _show_pyplot(
            plot_relative_populations_vs_time(
                results_df,
                first_series_value,
                series_column=series_column,
                max_points=int(max_plot_points),
            )
        )

        if show_raw_solution_table:
            st.subheader("Временное решение")
            st.dataframe(_display_dataframe(results_df), width="stretch")

    if stationary_df is not None:
        st.header("Стационарный режим")
        st.subheader("Стационарные значения")
        st.dataframe(_display_dataframe(stationary_df), width="stretch")

        if root_df is not None:
            st.subheader("Результаты корневого решателя")
            st.dataframe(_display_dataframe(root_df), width="stretch")
        if rejected_endpoints is not None:
            st.subheader("Последние точки с неподтвержденной стационарностью")
            st.dataframe(_display_dataframe(rejected_endpoints), width="stretch")

        st.subheader("Стационарная инверсия")
        _show_pyplot(plot_stationary_inversion(stationary_df, x_column=x_column))

        st.subheader("Стационарные относительные населенности")
        _show_pyplot(plot_relative_stationary_populations(stationary_df, x_column=x_column))

        st.subheader("Относительная стационарная инверсия")
        _show_pyplot(plot_relative_stationary_inversion(stationary_df, x_column=x_column))

    st.subheader("Контроль сохранения")
    if results_df is not None:
        max_conservation_error = float(results_df["conservation_error"].max())
        max_relative_conservation_error = float((results_df["conservation_error"] / results_df["N_total"]).max())
        metric_left, metric_right = st.columns(2)
        metric_left.metric("Максимальная ошибка сохранения", f"{max_conservation_error:.6e}")
        metric_right.metric("Максимальная относительная ошибка сохранения", f"{max_relative_conservation_error:.6e}")
    elif stationary_df is not None:
        max_stationary_conservation_error = float(stationary_df["conservation_error_stationary"].max())
        st.metric("Максимальная стационарная ошибка сохранения", f"{max_stationary_conservation_error:.6e}")

    st.subheader("Скачивание результатов")
    if not prepare_downloads:
        st.info("Файлы для скачивания не подготовлены, чтобы ускорить вывод графиков. Включите подготовку в боковой панели и запустите расчет снова.")
    else:
        download_left, download_middle, download_right = st.columns(3)
        excel_sheets = {}
        if results_df is not None:
            excel_sheets["time_solution"] = results_df
            excel_sheets["time_solver"] = pd.DataFrame(results_df.attrs[SOLVER_STATUSES_ATTR])
        if stationary_df is not None:
            excel_sheets["stationary"] = stationary_df
        if root_df is not None:
            excel_sheets["root_solver"] = root_df
        if rejected_endpoints is not None:
            excel_sheets["last_time_points"] = rejected_endpoints

        if results_df is not None:
            download_left.download_button(
                "Скачать полные результаты CSV",
                data=dataframe_to_csv_bytes(results_df),
                file_name="laser_time_solution.csv",
                mime="text/csv",
            )
        if stationary_df is not None:
            download_middle.download_button(
                "Скачать стационарные результаты CSV",
                data=dataframe_to_csv_bytes(stationary_df),
                file_name="laser_stationary.csv",
                mime="text/csv",
            )
        download_right.download_button(
            "Скачать полные результаты Excel",
            data=dataframes_to_excel_bytes(excel_sheets),
            file_name="laser_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


if __name__ == "__main__":
    main()
