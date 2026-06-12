from __future__ import annotations

import streamlit as st

import requests

try:
    from frontend.http_client import backend_get, backend_post, format_request_error
except ModuleNotFoundError:
    from http_client import backend_get, backend_post, format_request_error


st.set_page_config(page_title="Smart Classroom IoT MVP", layout="wide")
st.title("Smart Classroom IoT Service Demo")
st.caption("SSN/SOSA modeling, semantic event inference, and LLM service composition")

state = st.session_state.get("state", {})
has_complex_event = bool(state.get("complex_events"))

left, right = st.columns(2)

with left:
    st.subheader("Collection Tasks")
    if st.button("Load Ontology Tasks", use_container_width=True):
        try:
            tasks = backend_get("/model/tasks")
        except requests.RequestException as exc:
            st.error(format_request_error(exc))
        else:
            st.session_state["tasks"] = tasks
    st.json(st.session_state.get("tasks", []))

with right:
    st.subheader("Manual Composition")
    goal = st.text_input(
        "Goal Service",
        value="Improve classroom air quality and keep an incident record.",
    )
    if st.button("Generate Manual Composition", use_container_width=True):
        try:
            manual_composition = backend_post("/compose/manual", {"goal": goal})
        except requests.RequestException as exc:
            st.error(format_request_error(exc))
        else:
            st.session_state["manual_composition"] = manual_composition
    st.json(st.session_state.get("manual_composition"))

st.subheader("Simulation Control")
scenario = st.selectbox("Scenario", ["normal", "risk"])
if st.button("Simulate Next Tick", use_container_width=True):
    try:
        state = backend_post("/simulator/tick", {"scenario": scenario})
    except requests.RequestException as exc:
        st.error(format_request_error(exc))
    else:
        st.session_state["state"] = state

if st.button(
    "Re-run Automatic Composition",
    use_container_width=True,
    disabled=not has_complex_event,
):
    try:
        auto_composition = backend_post("/compose/auto")
    except requests.RequestException as exc:
        st.error(format_request_error(exc))
    else:
        state = dict(st.session_state.get("state", {}))
        state["auto_composition"] = auto_composition
        st.session_state["state"] = state

if st.button("Refresh Latest State", use_container_width=True):
    try:
        state = backend_get("/state/latest")
    except requests.RequestException as exc:
        st.error(format_request_error(exc))
    else:
        st.session_state["state"] = state

if not has_complex_event:
    st.info("Run a risk tick first. Automatic composition is only available after a complex event appears.")

state = st.session_state.get("state", {})
observations_col, events_col, composition_col = st.columns(3)

with observations_col:
    st.subheader("Observations")
    st.json(state.get("observations", []))

with events_col:
    st.subheader("Events")
    st.markdown("**Atomic Events**")
    st.json(state.get("atomic_events", []))
    st.markdown("**Complex Events**")
    st.json(state.get("complex_events", []))

with composition_col:
    st.subheader("Automatic Composition")
    st.json(state.get("auto_composition"))
