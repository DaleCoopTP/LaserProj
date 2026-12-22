from pathlib import Path
from uuid import uuid4

import streamlit as st

from .lab import controls, demo_controls, trace
from .params import SUPPORTED_SOLVER_METHODS

SCENE = Path(__file__).resolve().parents[1] / "scene"


@st.cache_resource
def _component(version):
    return st.components.v2.component("laser_lab", js=(SCENE / "bundle.js").read_text(encoding="utf-8"))


def launch(mode):
    st.session_state.lab_mode = mode
    st.session_state.lab_key = uuid4().hex
    st.session_state.pop("lab_data", None)


@st.fragment
def show_lab(experiment):
    state = st.session_state
    options = experiment.sweep_pumps or experiment.concentration_values
    if "lab_data" not in state:
        demo = state.lab_mode == "demo"
        selected = state.get("trace_series", [])
        value = (state.get("trace_level") if state.get("trace_metric") == "populations"
                 else selected[-1] if selected else None)
        value = value if value in options else options[-1]
        source = controls(experiment, value, experiment.params.pump_profile)
        values = demo_controls() if demo else source
        try:
            state.lab_data = dict(
                demo=demo, source=source, values=values, rows=trace(values), revision=0,
                weak=trace(dict(values, pump_rate=1e20)) if demo else None,
                options=list(options), axis=experiment.series_column, methods=list(SUPPORTED_SOLVER_METHODS),
                both=experiment.compare_profiles,
            )
        except (ValueError, ArithmeticError, RuntimeError) as err:
            st.error(f"Не удалось открыть опыт. {err}")
            st.button("Закрыть", on_click=lambda: state.pop("lab_mode", None))
            return
    data = state.lab_data
    result = _component((SCENE / "bundle.js").stat().st_mtime_ns)(data=data, key=state.lab_key, on_action_change=lambda: None)
    action = result.action
    if not action:
        return
    if action["type"] in ("close", "apply"):
        if action["type"] == "apply" and not data.get("error"):
            state.lab_transfer = data["values"]
        state.pop("lab_mode", None)
        state.pop("lab_data", None)
        st.rerun()
    if action["revision"] <= data["revision"]:
        return
    data["revision"] = action["revision"]
    try:
        values = action["values"]
        data.update(rows=trace(values), values=values, error=None)
    except (ValueError, ArithmeticError, RuntimeError, TypeError, KeyError) as err:
        data["error"] = str(err)
    st.rerun(scope="fragment")
