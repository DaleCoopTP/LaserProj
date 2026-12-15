from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.experiment import collect_result_tables


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _app():
    return AppTest.from_file(str(APP_PATH), default_timeout=60).run()


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _results(app):
    return collect_result_tables(app.session_state["last_experiment"][1])


def test_default_screen_has_demo_and_controls() -> None:
    app = _app()

    assert not app.exception
    assert [title.value for title in app.title] == ["Четырёхуровневый лазер"]
    assert [tab.label for tab in app.tabs] == ["Динамика", "Стационарный режим", "Карта режимов", "Данные и экспорт"]
    assert _widget(app.button, "Запустить симуляцию")
    assert _widget(app.selectbox, "Как считать стационарные значения")
    assert _widget(app.metric, "Допустимые прогоны").value == "4 / 4"
    assert not app.warning


def test_demo_and_reset_apply_all_settings_and_restore_series() -> None:
    app = _app()
    _widget(app.number_input, "t_end, с").set_value(1e-10)
    _widget(app.button, "Демо с картой режимов").click().run()
    assert not app.exception and not app.error
    assert _widget(app.metric, "Допустимые прогоны").value == "8 / 8"
    assert _widget(app.number_input, "t_end, с").value == 2e-5
    assert _widget(app.multiselect, "Серии").value == [0, 2e20, 6e20, 1e21]
    assert len(_results(app)["regime_map"]) == 32

    _widget(app.button, "Сбросить").click().run()
    assert not app.exception and not app.error
    assert _widget(app.metric, "Допустимые прогоны").value == "4 / 4"
    assert _widget(app.multiselect, "Серии").value == [0, 1e20, 5e20, 1e21]
    assert "regime_map" not in _results(app)


def test_results_persist_while_editing_and_after_invalid_input() -> None:
    app = _app()
    original = _results(app)["time_solution"]
    _widget(app.selectbox, "Величина").select("populations").run()
    assert _widget(app.selectbox, "Серия").value == 0.0

    _widget(app.text_input, "Значения N_total, см⁻³").set_value("invalid").run()
    assert any("Показан последний расчёт" in message.value for message in app.info)
    _widget(app.button, "Запустить симуляцию").click().run()

    assert not app.exception
    assert "Не удалось разобрать значение N_total" in app.error[0].value
    pd.testing.assert_frame_equal(original, _results(app)["time_solution"])


def test_g0_sweep_keeps_zero_and_marks_transients() -> None:
    app = _app()
    _widget(app.selectbox, "Что перебирать").select("G0").run()
    _widget(app.text_input, "Значения G0, см⁻³·с⁻¹").set_value("0, 1e21")
    _widget(app.number_input, "t_end, с").set_value(1e-10)
    _widget(app.button, "Запустить симуляцию").click().run()

    assert not app.exception and not app.error
    result = _results(app)
    assert list(result["stationary"]["G0"]) == [0.0, 1e21]
    assert list(result["stationary"]["stationary_status"]) == ["stationary", "transient"]
    assert result["stationary"]["N3_stationary"].isna().tolist() == [False, True]
    assert list(result["last_time_points"]["G0"]) == [1e21]


def test_calculation_mode_limits_views_and_data() -> None:
    app = _app()
    mode = _widget(app.selectbox, "Режим расчёта и вывода")
    mode.select("Только динамику во времени")
    _widget(app.button, "Запустить симуляцию").click().run()
    assert "Стационарный режим" not in [tab.label for tab in app.tabs]
    assert "stationary" not in _results(app)

    _widget(app.selectbox, mode.label).select("Только стационарный режим")
    _widget(app.button, "Запустить симуляцию").click().run()
    assert "Динамика" not in [tab.label for tab in app.tabs]
    assert "root_solver" in _results(app) and "time_solution" not in _results(app)
    assert not app.exception and not app.error


def test_compare_profiles_map_layers_and_export() -> None:
    app = _app()
    _widget(app.selectbox, "Профиль накачки").select("Сравнить оба профиля")
    _widget(app.checkbox, "Построить карту режимов").check().run()
    _widget(app.text_input, "Накачка G0 для карты").set_value("0, 1e21")
    _widget(app.text_input, "Полные потери κ для карты, с⁻¹").set_value("4e6, 1e7")
    _widget(app.number_input, "N_total для карты, см⁻³").set_value(2e15)
    _widget(app.button, "Запустить симуляцию").click().run()

    _widget(app.selectbox, "Накачка для карты").select("gaussian").run()
    with patch("streamlit.download_button", wraps=st.download_button) as downloads:
        _widget(app.selectbox, "Слой карты").select("output_energy_j").run()
    assert not app.exception and not app.error
    assert any(button.proto.label == "Скачать Excel" for button in app.get("download_button"))
    download = next(call.kwargs["data"] for call in downloads.call_args_list if call.args == ("Скачать Excel",))
    with pd.ExcelFile(BytesIO(download())) as workbook:
        solution = workbook.parse("time_solution")
        assert {"constant", "gaussian"} == set(solution["pump_profile"])
        assert {"output_power_w", "net_gain", "photon_density"} <= set(solution.columns)
        regime = workbook.parse("regime_map")
        assert len(regime) == 8
        assert set(regime["pump_profile"]) == {"constant", "gaussian"}
        assert set(regime["N_total"]) == {2e15}
        assert {"below", "above"} == set(regime.loc[regime["pump_profile"] == "constant", "regime"])
        inputs = workbook.parse("inputs").set_index("Параметр")
        assert float(inputs.loc["N_total для карты", "Значение"]) == 2e15
