from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models import ServiceComposition


class StubComposer:
    def compose(self, goal, observations, atomic_events, complex_events):
        return ServiceComposition(
            goal=goal,
            selected_services=[
                "collect_environment_data",
                "notify_building_manager",
                "log_incident",
            ],
            workflow_steps=[
                "Collect classroom environment data.",
                "Notify the building manager.",
                "Log the incident.",
            ],
            reason="Stubbed response for testing.",
        )


class FailingComposer:
    def compose(self, goal, observations, atomic_events, complex_events):
        raise ValueError("Model response is not valid JSON")


def test_tick_risk_scenario_returns_auto_composition():
    client = TestClient(create_app(composer=StubComposer()))

    response = client.post("/simulator/tick", json={"scenario": "risk"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["scenario"] == "risk"
    assert payload["tick_count"] == 1
    assert payload["complex_events"][0]["event_type"] == "ClassroomComfortRisk"
    assert payload["auto_composition"]["selected_services"] == [
        "collect_environment_data",
        "notify_building_manager",
        "log_incident",
    ]


def test_model_tasks_and_state_latest_are_available():
    client = TestClient(create_app(composer=StubComposer()))

    tasks_response = client.get("/model/tasks")
    state_response = client.get("/state/latest")

    assert tasks_response.status_code == 200
    assert len(tasks_response.json()) == 4
    assert state_response.status_code == 200
    assert state_response.json()["tick_count"] == 0


def test_compose_auto_uses_latest_complex_event_goal():
    client = TestClient(create_app(composer=StubComposer()))

    client.post("/simulator/tick", json={"scenario": "risk"})
    response = client.post("/compose/auto")

    assert response.status_code == 200
    assert response.json()["goal"] == "Restore classroom comfort and notify the building manager."


def test_compose_auto_requires_active_complex_event():
    client = TestClient(create_app(composer=StubComposer()))

    response = client.post("/compose/auto")

    assert response.status_code == 400
    assert response.json()["detail"] == "No complex event is active."


def test_manual_compose_rejects_blank_goal():
    client = TestClient(create_app(composer=StubComposer()))

    response = client.post("/compose/manual", json={"goal": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Goal must not be empty."


def test_manual_compose_requires_configured_llm(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    client = TestClient(create_app(composer=None))
    response = client.post("/compose/manual", json={"goal": "Improve classroom air quality."})

    assert response.status_code == 503
    assert response.json()["detail"] == "LLM composer is not configured."


def test_manual_compose_surfaces_upstream_model_errors_cleanly():
    client = TestClient(create_app(composer=FailingComposer()))

    response = client.post("/compose/manual", json={"goal": "Improve classroom air quality."})

    assert response.status_code == 502
    assert response.json()["detail"] == "Service composition failed: Model response is not valid JSON"


def test_risk_tick_surfaces_auto_composition_errors_cleanly():
    client = TestClient(create_app(composer=FailingComposer()))

    response = client.post("/simulator/tick", json={"scenario": "risk"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Service composition failed: Model response is not valid JSON"
