from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.experiment import Experiment, calculate_experiment
from src.lab import controls, demo_controls, merge, parameters, trace


def test_reference_trace():
    settings = demo_controls()
    strong = trace(settings)
    t = np.asarray(strong["t"]) * 1e6
    assert t[np.argmax(np.array(strong["net_gain"]) > 0)] == pytest.approx(.52, abs=.02)
    assert t[np.argmax(strong["output_power_w"])] == pytest.approx(4.04, abs=.02)
    assert max(strong["output_power_w"]) == pytest.approx(.05853, abs=1e-5)
    assert max(trace(dict(settings, pump_rate=1e20))["net_gain"]) < 0
    assert "output_power_w" not in trace(dict(settings, cavity=False))


@pytest.mark.parametrize("pumps", [True, False])
def test_apply_preserves_axis_and_profiles(pumps):
    values = demo_controls()
    grid = (0, 1e20, 5e20, 1e21) if pumps else (1e15, 2e15, 5e15, 1e16)
    original = Experiment(parameters(values), (1e15,) if pumps else grid,
                          grid if pumps else (), True, True, None, None)
    selected = controls(original, grid[2], "gaussian")
    selected.update(loss_rate=6e6, density=3e15, pump_rate=8e20)
    updated = merge(original, selected)
    assert original.params.cavity.loss_rate == 4e6
    assert updated.params.cavity.loss_rate == 6e6
    if pumps:
        assert updated.concentration_values == (3e15,)
    else:
        assert updated.params.pump_rate == 8e20
    results = calculate_experiment(updated)
    assert len(results) == 2
    for result in results:
        frame = result.time_solution
        assert tuple(frame[updated.series_column].unique()) == grid
        for value in grid:
            expected = trace(controls(updated, value, result.profile))
            subset = frame[frame[updated.series_column] == value]
            np.testing.assert_allclose(subset.output_power_w, expected["output_power_w"])


def test_single_run_and_validation():
    values = demo_controls()
    exp = Experiment(parameters(values), (1e15,), (1e21,), False, True, None, None)
    applied = merge(exp, dict(values, pump_rate=0, density=2e15))
    assert applied.sweep_pumps == (0,)
    assert applied.concentration_values == (2e15,)
    assert merge(replace(exp, sweep_pumps=()), values).params.pump_rate == 1e21
    with pytest.raises(ValueError):
        trace(dict(values, loss_rate=-1))


def test_transfer_updates_widgets_and_export():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.session_state["lab_transfer"] = dict(demo_controls(), loss_rate=6e6)
    app.run()
    assert not app.exception
    assert not any("Показан последний" in message.value for message in app.info)
    experiment, _, _, tables = app.session_state["last_experiment"]
    assert experiment.params.cavity.loss_rate == 6e6
    assert len(tables["time_solution"]["G0"].unique()) == 4
    assert max(tables["time_solution"]["output_power_w"]) == pytest.approx(.034068, abs=1e-5)


def test_failed_transfer_preserves_results():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    before = app.session_state["last_experiment"][0]
    app.session_state["lab_transfer"] = dict(demo_controls(), density=1e10)
    app.run()
    assert not app.exception
    assert app.error
    assert app.session_state["last_experiment"][0] == before
