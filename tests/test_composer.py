from backend.composer import LLMServiceComposer, parse_service_composition
from backend.models import AtomicEvent, ComplexEvent, Observation


class FakeMessage:
    def __init__(self, content=None, refusal=None, tool_calls=None):
        self.content = content
        self.refusal = refusal
        self.tool_calls = tool_calls

    def model_dump_json(self, exclude_none=True):
        payload = {}
        if self.content is not None:
            payload["content"] = self.content
        if self.refusal is not None:
            payload["refusal"] = self.refusal
        if self.tool_calls is not None:
            payload["tool_calls"] = self.tool_calls
        return str(payload)


class FakeChoice:
    def __init__(self, message):
        self.message = message


class FakeResponse:
    def __init__(self, message):
        self.choices = [FakeChoice(message)]


class FakeCompletions:
    def __init__(self, response):
        self.response = response

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return self.response


class FakeChat:
    def __init__(self, response):
        self.completions = FakeCompletions(response)


class FakeClient:
    def __init__(self, response):
        self.chat = FakeChat(response)


def test_parse_service_composition_returns_structured_model():
    raw = """
    {
      "selected_services": ["collect_environment_data", "open_window_recommendation", "log_incident"],
      "workflow_steps": [
        "Collect the latest classroom environment data.",
        "Recommend opening windows to improve ventilation.",
        "Log the incident for later review."
      ],
      "reason": "The room is occupied and has poor air quality."
    }
    """

    composition = parse_service_composition(
        raw,
        "Improve classroom air quality and keep an incident record.",
    )

    assert composition.goal == "Improve classroom air quality and keep an incident record."
    assert composition.selected_services == [
        "collect_environment_data",
        "open_window_recommendation",
        "log_incident",
    ]
    assert composition.workflow_steps[1] == "Recommend opening windows to improve ventilation."


def test_parse_service_composition_accepts_markdown_json_code_fence():
    raw = """
    ```json
    {
      "selected_services": ["collect_environment_data", "log_incident"],
      "workflow_steps": [
        "Collect the latest classroom environment data.",
        "Log the incident for later review."
      ],
      "reason": "The room should be monitored and recorded."
    }
    ```
    """

    composition = parse_service_composition(raw, "Monitor and record the classroom state.")

    assert composition.selected_services == [
        "collect_environment_data",
        "log_incident",
    ]


def test_parse_service_composition_rejects_invalid_json():
    try:
        parse_service_composition("not json", "goal")
    except ValueError as exc:
        assert "valid JSON" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid JSON")


def test_compose_reports_empty_model_content_clearly():
    client = FakeClient(FakeResponse(FakeMessage(content=None)))
    composer = LLMServiceComposer(
        model="fake-model",
        service_catalog=[],
        client=client,
    )

    try:
        composer.compose(
            goal="goal",
            observations=[
                Observation(
                    sensor_id="co2_sensor",
                    property="co2",
                    value=1200,
                    unit="ppm",
                    timestamp="2026-06-12T10:00:00Z",
                )
            ],
            atomic_events=[AtomicEvent(event_type="HighCO2", severity="warning", message="high")],
            complex_events=[
                ComplexEvent(
                    event_type="ClassroomComfortRisk",
                    triggered_by=["HighCO2", "RoomOccupied"],
                    message="risk",
                    suggested_goal_service="goal",
                )
            ],
        )
    except ValueError as exc:
        assert str(exc) == "Model returned empty content."
    else:
        raise AssertionError("Expected ValueError for empty content")
