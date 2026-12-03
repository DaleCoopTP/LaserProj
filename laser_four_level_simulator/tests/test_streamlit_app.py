from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_app_renders_required_controls() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()

    assert len(app.exception) == 0
    assert [title.value for title in app.title] == ["Симулятор четырехуровневой лазерной системы"]
    assert any(button.label == "Запустить симуляцию" for button in app.button)
    assert any(checkbox.label == "Использовать логарифмическую шкалу по оси Y" for checkbox in app.checkbox)
    assert any(checkbox.label == "Показать полную таблицу временного решения" for checkbox in app.checkbox)
    assert any(selectbox.label == "Как считать стационарные значения" for selectbox in app.selectbox)


def test_streamlit_app_uses_text_n_total_for_g0_sweep() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    app.selectbox[2].select("G0").run()

    assert len(app.exception) == 0
    assert any(text_area.label == "Значения N_total" for text_area in app.text_area)
    assert any(text_area.label == "Значения G0" for text_area in app.text_area)
    assert all("N_total" not in number_input.label for number_input in app.number_input)


def test_streamlit_app_runs_default_last_point_simulation() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    app.button[0].click().run()

    subheaders = [subheader.value for subheader in app.subheader]
    assert len(app.exception) == 0
    assert "Входные параметры" in subheaders
    assert "N3(t)" in subheaders
    assert "Инверсия населенностей N3 - N2" in subheaders
    assert "Стационарные значения" in subheaders
    assert "Стационарная инверсия" in subheaders
    assert "Относительная стационарная инверсия" in subheaders
    assert "Скачивание результатов" in subheaders
    assert "Временное решение" not in subheaders
    assert len(app.dataframe) == 2
    assert not app.warning


def test_streamlit_g0_sweep_keeps_zero_and_marks_transients() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    app.selectbox[2].select("G0").run()
    app.text_area[1].set_value("0, 1e21")
    next(control for control in app.number_input if control.label == "t_end").set_value(1e-10)
    app.button[0].click().run()

    assert not app.exception
    assert not app.error
    stationary_table = app.dataframe[1].value
    assert list(stationary_table["G0"]) == [0.0, 1e21]
    assert list(stationary_table["Статус стационарной оценки"]) == [
        "Стационарное решение", "Переходный процесс",
    ]
    assert stationary_table["Стационарная N3"].isna().tolist() == [False, True]
    assert "Последние точки с неподтвержденной стационарностью" in [
        subheader.value for subheader in app.subheader
    ]


def test_streamlit_app_can_run_time_only_simulation() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    app.selectbox[3].select("Только динамику во времени").run()
    app.text_area[0].set_value("1e12")
    app.number_input[8].set_value(100)

    app.button[0].click().run()

    subheaders = [subheader.value for subheader in app.subheader]
    assert len(app.exception) == 0
    assert "N3(t)" in subheaders
    assert "Стационарные значения" not in subheaders
    assert "Стационарная инверсия" not in subheaders
    assert len(app.dataframe) == 1


def test_streamlit_app_can_run_stationary_only_simulation() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    app.selectbox[3].select("Только стационарный режим").run()
    app.text_area[0].set_value("1e12")

    app.button[0].click().run()

    subheaders = [subheader.value for subheader in app.subheader]
    assert len(app.exception) == 0
    assert "N3(t)" not in subheaders
    assert "Стационарные значения" in subheaders
    assert "Результаты корневого решателя" in subheaders
    assert "Стационарная инверсия" in subheaders
    assert len(app.dataframe) == 3


def test_streamlit_app_shows_error_for_invalid_n_total() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    app.text_area[0].set_value("bad")

    app.button[0].click().run()

    assert len(app.exception) == 0
    assert len(app.error) == 1
    assert "Не удалось разобрать значение N_total" in app.error[0].value
