# Smart Classroom IoT MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable smart-classroom IoT MVP that parses an SSN/SOSA ontology into collection tasks, simulates classroom observations, detects semantic events, composes response services with an OpenAI-compatible model, and demonstrates the full flow through FastAPI and Streamlit.

**Architecture:** Keep all business logic in focused backend modules and make the frontend a thin Streamlit client over FastAPI. Use deterministic simulator scenarios and explicit rule functions so the demo is stable, then layer LLM-based service composition on top of current state and candidate services.

**Tech Stack:** Python, FastAPI, Streamlit, RDFLib, OpenAI Python SDK, pytest

---

## Environment Note

The current workspace has a read-only, unusable `.git` directory, so worktree creation and commits cannot run here. Execute file creation, tests, and app runs in place. If this code is later moved to a normal writable git checkout, run the commit commands shown at the end of each task.

## File Structure

- Create: `requirements.txt`
- Create: `README.md`
- Create: `ontology/classroom_ssn.ttl`
- Create: `backend/__init__.py`
- Create: `backend/models.py`
- Create: `backend/ontology.py`
- Create: `backend/simulator.py`
- Create: `backend/events.py`
- Create: `backend/composer.py`
- Create: `backend/main.py`
- Create: `backend/service_catalog.json`
- Create: `frontend/app.py`
- Create: `tests/test_ontology.py`
- Create: `tests/test_events.py`
- Create: `tests/test_composer.py`
- Create: `tests/test_api.py`

### Responsibility Map

- `ontology/classroom_ssn.ttl`: semantic sensor model for one classroom and four sensors
- `backend/models.py`: shared request and response models
- `backend/ontology.py`: parse ontology and generate collection tasks
- `backend/simulator.py`: deterministic normal and risk observation batches
- `backend/events.py`: atomic and complex event rules
- `backend/composer.py`: service catalog loading, prompt construction, LLM call, JSON parsing
- `backend/main.py`: FastAPI app, in-memory runtime state, API endpoints
- `frontend/app.py`: Streamlit UI that calls backend APIs
- `tests/*.py`: focused regression coverage for parsing, rules, composition parsing, and API flow

### Task 1: Bootstrap the Python skeleton

**Files:**
- Create: `requirements.txt`
- Create: `backend/__init__.py`

- [ ] **Step 1: Create the dependency list**

```text
fastapi==0.116.1
uvicorn==0.35.0
streamlit==1.46.0
rdflib==7.1.4
openai==1.93.0
requests==2.32.4
pytest==8.4.1
httpx==0.28.1
```

- [ ] **Step 2: Create the backend package marker**

```python
# backend/__init__.py
```

- [ ] **Step 3: Install dependencies**

Run: `python -m pip install -r requirements.txt`
Expected: installs FastAPI, Streamlit, RDFLib, OpenAI SDK, pytest, and requests without errors

- [ ] **Step 4: Verify pytest is available**

Run: `pytest --version`
Expected: prints a pytest 8.x version string

- [ ] **Step 5: Commit**

```bash
git add requirements.txt backend/__init__.py
git commit -m "chore: bootstrap smart classroom project"
```

### Task 2: Parse the ontology into collection tasks

**Files:**
- Create: `ontology/classroom_ssn.ttl`
- Create: `backend/models.py`
- Create: `backend/ontology.py`
- Test: `tests/test_ontology.py`

- [ ] **Step 1: Write the failing ontology test**

```python
from pathlib import Path

from backend.ontology import load_collection_tasks


def test_load_collection_tasks_from_ontology():
    tasks = load_collection_tasks(Path("ontology/classroom_ssn.ttl"))

    assert [task.sensor_id for task in tasks] == [
        "co2_sensor",
        "humidity_sensor",
        "occupancy_sensor",
        "temperature_sensor",
    ]
    assert tasks[0].property == "co2"
    assert tasks[0].unit == "ppm"
    assert tasks[0].sampling_interval_seconds == 5
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_ontology.py -v`
Expected: `ModuleNotFoundError` or import failure for `backend.ontology`

- [ ] **Step 3: Write the minimal ontology model and parser**

```python
# backend/models.py
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class CollectionTask(BaseModel):
    task_id: str
    sensor_id: str
    property: str
    unit: str
    sampling_interval_seconds: int


class Observation(BaseModel):
    sensor_id: str
    property: str
    value: float
    unit: str
    timestamp: datetime


class AtomicEvent(BaseModel):
    event_type: str
    severity: Literal["info", "warning", "critical"]
    message: str


class ComplexEvent(BaseModel):
    event_type: str
    triggered_by: list[str]
    message: str
    suggested_goal_service: str


class ServiceComposition(BaseModel):
    goal: str
    selected_services: list[str]
    workflow_steps: list[str]
    reason: str


class SystemState(BaseModel):
    scenario: str = "normal"
    tick_count: int = 0
    observations: list[Observation] = Field(default_factory=list)
    atomic_events: list[AtomicEvent] = Field(default_factory=list)
    complex_events: list[ComplexEvent] = Field(default_factory=list)
    auto_composition: ServiceComposition | None = None


class TickRequest(BaseModel):
    scenario: Literal["normal", "risk"] | None = None


class ManualComposeRequest(BaseModel):
    goal: str
```

```python
# backend/ontology.py
from __future__ import annotations

from pathlib import Path
from typing import cast

from rdflib import Graph, Literal, Namespace, RDF

from backend.models import CollectionTask

EX = Namespace("http://example.org/classroom#")
SOSA = Namespace("http://www.w3.org/ns/sosa/")


def _fragment(value: object) -> str:
    text = str(value)
    return text.rsplit("#", maxsplit=1)[-1]


def load_collection_tasks(path: Path) -> list[CollectionTask]:
    graph = Graph()
    graph.parse(path, format="turtle")

    tasks: list[CollectionTask] = []
    for sensor in sorted(graph.subjects(RDF.type, SOSA.Sensor), key=str):
        property_uri = graph.value(sensor, SOSA.observes)
        unit = graph.value(sensor, EX.unit)
        sampling_interval = graph.value(sensor, EX.samplingIntervalSeconds)

        if property_uri is None or unit is None or sampling_interval is None:
            raise ValueError(f"Incomplete ontology definition for sensor {sensor}")

        sensor_id = _fragment(sensor)
        property_name = _fragment(property_uri)
        tasks.append(
            CollectionTask(
                task_id=f"collect_{sensor_id}",
                sensor_id=sensor_id,
                property=property_name,
                unit=str(unit),
                sampling_interval_seconds=int(str(cast(Literal, sampling_interval))),
            )
        )

    return tasks
```

```turtle
@prefix ex: <http://example.org/classroom#> .
@prefix sosa: <http://www.w3.org/ns/sosa/> .

ex:classroom_101 a sosa:FeatureOfInterest .

ex:co2 a sosa:ObservableProperty .
ex:temperature a sosa:ObservableProperty .
ex:humidity a sosa:ObservableProperty .
ex:occupancy a sosa:ObservableProperty .

ex:co2_sensor a sosa:Sensor ;
    sosa:observes ex:co2 ;
    ex:unit "ppm" ;
    ex:samplingIntervalSeconds 5 ;
    ex:featureOfInterest ex:classroom_101 .

ex:temperature_sensor a sosa:Sensor ;
    sosa:observes ex:temperature ;
    ex:unit "C" ;
    ex:samplingIntervalSeconds 5 ;
    ex:featureOfInterest ex:classroom_101 .

ex:humidity_sensor a sosa:Sensor ;
    sosa:observes ex:humidity ;
    ex:unit "%" ;
    ex:samplingIntervalSeconds 5 ;
    ex:featureOfInterest ex:classroom_101 .

ex:occupancy_sensor a sosa:Sensor ;
    sosa:observes ex:occupancy ;
    ex:unit "people" ;
    ex:samplingIntervalSeconds 5 ;
    ex:featureOfInterest ex:classroom_101 .
```

```python
# tests/test_ontology.py
from pathlib import Path

from backend.ontology import load_collection_tasks


def test_load_collection_tasks_from_ontology():
    tasks = load_collection_tasks(Path("ontology/classroom_ssn.ttl"))

    assert [task.sensor_id for task in tasks] == [
        "co2_sensor",
        "humidity_sensor",
        "occupancy_sensor",
        "temperature_sensor",
    ]
    assert tasks[0].property == "co2"
    assert tasks[0].unit == "ppm"
    assert tasks[0].sampling_interval_seconds == 5
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_ontology.py -v`
Expected: `1 passed`

- [ ] **Step 5: Commit**

```bash
git add ontology/classroom_ssn.ttl backend/models.py backend/ontology.py tests/test_ontology.py
git commit -m "feat: parse classroom ontology into collection tasks"
```

### Task 3: Generate deterministic observations and semantic events

**Files:**
- Create: `backend/simulator.py`
- Create: `backend/events.py`
- Test: `tests/test_events.py`

- [ ] **Step 1: Write the failing simulator and events tests**

```python
from backend.events import evaluate_atomic_events, evaluate_complex_events
from backend.models import CollectionTask
from backend.simulator import ClassroomSimulator


TASKS = [
    CollectionTask(task_id="collect_co2_sensor", sensor_id="co2_sensor", property="co2", unit="ppm", sampling_interval_seconds=5),
    CollectionTask(task_id="collect_humidity_sensor", sensor_id="humidity_sensor", property="humidity", unit="%", sampling_interval_seconds=5),
    CollectionTask(task_id="collect_occupancy_sensor", sensor_id="occupancy_sensor", property="occupancy", unit="people", sampling_interval_seconds=5),
    CollectionTask(task_id="collect_temperature_sensor", sensor_id="temperature_sensor", property="temperature", unit="C", sampling_interval_seconds=5),
]


def test_normal_tick_does_not_trigger_complex_events():
    simulator = ClassroomSimulator(TASKS)

    observations = simulator.next_batch("normal")
    atomic_events = evaluate_atomic_events(observations)
    complex_events = evaluate_complex_events(atomic_events)

    assert {event.event_type for event in atomic_events} == {"RoomOccupied"}
    assert complex_events == []


def test_risk_tick_triggers_ventilation_events():
    simulator = ClassroomSimulator(TASKS)

    observations = simulator.next_batch("risk")
    atomic_events = evaluate_atomic_events(observations)
    complex_events = evaluate_complex_events(atomic_events)

    assert {event.event_type for event in atomic_events} >= {
        "HighCO2",
        "HighTemperature",
        "LowHumidity",
        "RoomOccupied",
    }
    assert [event.event_type for event in complex_events] == [
        "ClassroomComfortRisk",
        "VentilationUrgency",
    ]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_events.py -v`
Expected: import failures for `backend.events` or `backend.simulator`

- [ ] **Step 3: Write the minimal simulator and event rules**

```python
# backend/simulator.py
from __future__ import annotations

from datetime import datetime, timezone

from backend.models import CollectionTask, Observation

SCENARIOS = {
    "normal": {
        "co2": [680.0, 720.0, 760.0],
        "temperature": [25.0, 25.4, 25.7],
        "humidity": [45.0, 43.0, 42.0],
        "occupancy": [18.0, 20.0, 19.0],
    },
    "risk": {
        "co2": [1250.0, 1380.0, 1480.0],
        "temperature": [29.1, 29.4, 29.8],
        "humidity": [28.0, 27.0, 26.0],
        "occupancy": [24.0, 23.0, 25.0],
    },
}


class ClassroomSimulator:
    def __init__(self, tasks: list[CollectionTask]) -> None:
        self.tasks = tasks
        self._positions = {"normal": 0, "risk": 0}

    def next_batch(self, scenario: str) -> list[Observation]:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")

        batch_index = self._positions[scenario]
        scenario_values = SCENARIOS[scenario]
        timestamp = datetime.now(timezone.utc)
        observations: list[Observation] = []

        for task in self.tasks:
            values = scenario_values[task.property]
            value = values[batch_index % len(values)]
            observations.append(
                Observation(
                    sensor_id=task.sensor_id,
                    property=task.property,
                    value=value,
                    unit=task.unit,
                    timestamp=timestamp,
                )
            )

        self._positions[scenario] = batch_index + 1
        return observations
```

```python
# backend/events.py
from __future__ import annotations

from backend.models import AtomicEvent, ComplexEvent, Observation


def evaluate_atomic_events(observations: list[Observation]) -> list[AtomicEvent]:
    by_property = {observation.property: observation.value for observation in observations}
    events: list[AtomicEvent] = []

    if by_property.get("co2", 0) > 1000:
        events.append(
            AtomicEvent(
                event_type="HighCO2",
                severity="warning",
                message="CO2 concentration is above 1000 ppm.",
            )
        )
    if by_property.get("temperature", 0) > 28:
        events.append(
            AtomicEvent(
                event_type="HighTemperature",
                severity="warning",
                message="Classroom temperature is above 28 C.",
            )
        )
    if by_property.get("humidity", 100) < 30:
        events.append(
            AtomicEvent(
                event_type="LowHumidity",
                severity="info",
                message="Classroom humidity is below 30 percent.",
            )
        )
    if by_property.get("occupancy", 0) >= 10:
        events.append(
            AtomicEvent(
                event_type="RoomOccupied",
                severity="info",
                message="The classroom is currently occupied.",
            )
        )

    return events


def evaluate_complex_events(atomic_events: list[AtomicEvent]) -> list[ComplexEvent]:
    event_types = {event.event_type for event in atomic_events}
    complex_events: list[ComplexEvent] = []

    if {"HighCO2", "RoomOccupied"}.issubset(event_types):
        complex_events.append(
            ComplexEvent(
                event_type="ClassroomComfortRisk",
                triggered_by=["HighCO2", "RoomOccupied"],
                message="Occupied classroom has degraded air quality.",
                suggested_goal_service="Improve classroom air quality and keep an incident record.",
            )
        )
    if {"HighCO2", "HighTemperature", "RoomOccupied"}.issubset(event_types):
        complex_events.append(
            ComplexEvent(
                event_type="VentilationUrgency",
                triggered_by=["HighCO2", "HighTemperature", "RoomOccupied"],
                message="Occupied classroom needs ventilation action immediately.",
                suggested_goal_service="Restore classroom comfort and notify the building manager.",
            )
        )

    return complex_events
```

```python
# tests/test_events.py
from backend.events import evaluate_atomic_events, evaluate_complex_events
from backend.models import CollectionTask
from backend.simulator import ClassroomSimulator


TASKS = [
    CollectionTask(task_id="collect_co2_sensor", sensor_id="co2_sensor", property="co2", unit="ppm", sampling_interval_seconds=5),
    CollectionTask(task_id="collect_humidity_sensor", sensor_id="humidity_sensor", property="humidity", unit="%", sampling_interval_seconds=5),
    CollectionTask(task_id="collect_occupancy_sensor", sensor_id="occupancy_sensor", property="occupancy", unit="people", sampling_interval_seconds=5),
    CollectionTask(task_id="collect_temperature_sensor", sensor_id="temperature_sensor", property="temperature", unit="C", sampling_interval_seconds=5),
]


def test_normal_tick_does_not_trigger_complex_events():
    simulator = ClassroomSimulator(TASKS)

    observations = simulator.next_batch("normal")
    atomic_events = evaluate_atomic_events(observations)
    complex_events = evaluate_complex_events(atomic_events)

    assert {event.event_type for event in atomic_events} == {"RoomOccupied"}
    assert complex_events == []


def test_risk_tick_triggers_ventilation_events():
    simulator = ClassroomSimulator(TASKS)

    observations = simulator.next_batch("risk")
    atomic_events = evaluate_atomic_events(observations)
    complex_events = evaluate_complex_events(atomic_events)

    assert {event.event_type for event in atomic_events} >= {
        "HighCO2",
        "HighTemperature",
        "LowHumidity",
        "RoomOccupied",
    }
    assert [event.event_type for event in complex_events] == [
        "ClassroomComfortRisk",
        "VentilationUrgency",
    ]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_events.py -v`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add backend/simulator.py backend/events.py tests/test_events.py
git commit -m "feat: add classroom simulator and semantic event rules"
```

### Task 4: Parse and build LLM service compositions

**Files:**
- Create: `backend/service_catalog.json`
- Create: `backend/composer.py`
- Test: `tests/test_composer.py`

- [ ] **Step 1: Write the failing composer tests**

```python
from backend.composer import parse_service_composition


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

    composition = parse_service_composition(raw, "Improve classroom air quality and keep an incident record.")

    assert composition.goal == "Improve classroom air quality and keep an incident record."
    assert composition.selected_services == [
        "collect_environment_data",
        "open_window_recommendation",
        "log_incident",
    ]
    assert composition.workflow_steps[1] == "Recommend opening windows to improve ventilation."


def test_parse_service_composition_rejects_invalid_json():
    try:
        parse_service_composition("not json", "goal")
    except ValueError as exc:
        assert "valid JSON" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid JSON")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_composer.py -v`
Expected: import failure for `backend.composer`

- [ ] **Step 3: Write the minimal service catalog and composer**

```json
[
  {
    "service_id": "collect_environment_data",
    "description": "Collect the latest classroom environment data from all sensors."
  },
  {
    "service_id": "detect_atomic_events",
    "description": "Evaluate threshold-based atomic semantic events from observations."
  },
  {
    "service_id": "infer_complex_event",
    "description": "Infer higher-level classroom risk events from active atomic events."
  },
  {
    "service_id": "open_window_recommendation",
    "description": "Recommend opening windows to improve classroom ventilation."
  },
  {
    "service_id": "notify_building_manager",
    "description": "Notify the building manager about the classroom condition."
  },
  {
    "service_id": "log_incident",
    "description": "Record the event and response workflow for audit and review."
  }
]
```

```python
# backend/composer.py
from __future__ import annotations

import json
import os
from pathlib import Path

from openai import OpenAI

from backend.models import AtomicEvent, ComplexEvent, Observation, ServiceComposition


def load_service_catalog(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_service_composition(raw: str, goal: str) -> ServiceComposition:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Model response is not valid JSON") from exc

    return ServiceComposition(
        goal=goal,
        selected_services=payload["selected_services"],
        workflow_steps=payload["workflow_steps"],
        reason=payload["reason"],
    )


class LLMServiceComposer:
    def __init__(self, model: str, service_catalog: list[dict[str, str]], client: OpenAI | None = None) -> None:
        self.model = model
        self.service_catalog = service_catalog
        self.client = client or OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ.get("OPENAI_BASE_URL"),
        )

    def compose(
        self,
        goal: str,
        observations: list[Observation],
        atomic_events: list[AtomicEvent],
        complex_events: list[ComplexEvent],
    ) -> ServiceComposition:
        prompt = {
            "goal": goal,
            "observations": [observation.model_dump(mode="json") for observation in observations],
            "atomic_events": [event.model_dump() for event in atomic_events],
            "complex_events": [event.model_dump() for event in complex_events],
            "service_catalog": self.service_catalog,
            "instructions": [
                "Select only services from the service_catalog.",
                "Return JSON with keys: selected_services, workflow_steps, reason.",
            ],
        }
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are an IoT service composition assistant."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=True)},
            ],
        )
        content = response.choices[0].message.content or ""
        return parse_service_composition(content, goal)
```

```python
# tests/test_composer.py
from backend.composer import parse_service_composition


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

    composition = parse_service_composition(raw, "Improve classroom air quality and keep an incident record.")

    assert composition.goal == "Improve classroom air quality and keep an incident record."
    assert composition.selected_services == [
        "collect_environment_data",
        "open_window_recommendation",
        "log_incident",
    ]
    assert composition.workflow_steps[1] == "Recommend opening windows to improve ventilation."


def test_parse_service_composition_rejects_invalid_json():
    try:
        parse_service_composition("not json", "goal")
    except ValueError as exc:
        assert "valid JSON" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid JSON")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_composer.py -v`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add backend/service_catalog.json backend/composer.py tests/test_composer.py
git commit -m "feat: add llm service composition module"
```

### Task 5: Expose FastAPI endpoints and in-memory state

**Files:**
- Create: `backend/main.py`
- Test: `tests/test_api.py`

- [ ] **Step 1: Write the failing API tests**

```python
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models import ServiceComposition


class StubComposer:
    def compose(self, goal, observations, atomic_events, complex_events):
        return ServiceComposition(
            goal=goal,
            selected_services=["collect_environment_data", "notify_building_manager", "log_incident"],
            workflow_steps=[
                "Collect classroom environment data.",
                "Notify the building manager.",
                "Log the incident.",
            ],
            reason="Stubbed response for testing.",
        )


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


def test_manual_compose_rejects_blank_goal():
    client = TestClient(create_app(composer=StubComposer()))

    response = client.post("/compose/manual", json={"goal": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Goal must not be empty."
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_api.py -v`
Expected: import failure for `backend.main`

- [ ] **Step 3: Write the minimal FastAPI app**

```python
# backend/main.py
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from backend.composer import LLMServiceComposer, load_service_catalog
from backend.events import evaluate_atomic_events, evaluate_complex_events
from backend.models import ManualComposeRequest, ServiceComposition, SystemState, TickRequest
from backend.ontology import load_collection_tasks
from backend.simulator import ClassroomSimulator

ROOT = Path(__file__).resolve().parent.parent
ONTOLOGY_PATH = ROOT / "ontology" / "classroom_ssn.ttl"
SERVICE_CATALOG_PATH = ROOT / "backend" / "service_catalog.json"


class Runtime:
    def __init__(self, composer: object | None = None) -> None:
        self.tasks = load_collection_tasks(ONTOLOGY_PATH)
        self.simulator = ClassroomSimulator(self.tasks)
        self.service_catalog = load_service_catalog(SERVICE_CATALOG_PATH)
        self.composer = composer if composer is not None else build_default_composer(self.service_catalog)
        self.state = SystemState()


def build_default_composer(service_catalog: list[dict[str, str]]) -> LLMServiceComposer | None:
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    return LLMServiceComposer(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        service_catalog=service_catalog,
    )


def _compose(runtime: Runtime, goal: str) -> ServiceComposition:
    if runtime.composer is None:
        raise HTTPException(status_code=500, detail="LLM composer is not configured.")
    return runtime.composer.compose(
        goal=goal,
        observations=runtime.state.observations,
        atomic_events=runtime.state.atomic_events,
        complex_events=runtime.state.complex_events,
    )


def create_app(composer: object | None = None) -> FastAPI:
    app = FastAPI(title="Smart Classroom IoT MVP")
    runtime = Runtime(composer=composer)
    app.state.runtime = runtime

    @app.get("/model/tasks")
    def get_model_tasks():
        return runtime.tasks

    @app.get("/state/latest")
    def get_state_latest():
        return runtime.state

    @app.post("/simulator/tick")
    def post_simulator_tick(request: TickRequest):
        scenario = request.scenario or runtime.state.scenario
        observations = runtime.simulator.next_batch(scenario)
        atomic_events = evaluate_atomic_events(observations)
        complex_events = evaluate_complex_events(atomic_events)

        runtime.state = SystemState(
            scenario=scenario,
            tick_count=runtime.state.tick_count + 1,
            observations=observations,
            atomic_events=atomic_events,
            complex_events=complex_events,
            auto_composition=None,
        )
        if complex_events:
            runtime.state.auto_composition = _compose(
                runtime,
                complex_events[-1].suggested_goal_service,
            )
        return runtime.state

    @app.post("/compose/auto")
    def post_compose_auto():
        if not runtime.state.complex_events:
            raise HTTPException(status_code=400, detail="No complex event is active.")
        runtime.state.auto_composition = _compose(
            runtime,
            runtime.state.complex_events[-1].suggested_goal_service,
        )
        return runtime.state.auto_composition

    @app.post("/compose/manual")
    def post_compose_manual(request: ManualComposeRequest):
        if not request.goal.strip():
            raise HTTPException(status_code=400, detail="Goal must not be empty.")
        return _compose(runtime, request.goal.strip())

    return app


app = create_app()
```

```python
# tests/test_api.py
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models import ServiceComposition


class StubComposer:
    def compose(self, goal, observations, atomic_events, complex_events):
        return ServiceComposition(
            goal=goal,
            selected_services=["collect_environment_data", "notify_building_manager", "log_incident"],
            workflow_steps=[
                "Collect classroom environment data.",
                "Notify the building manager.",
                "Log the incident.",
            ],
            reason="Stubbed response for testing.",
        )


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


def test_manual_compose_rejects_blank_goal():
    client = TestClient(create_app(composer=StubComposer()))

    response = client.post("/compose/manual", json={"goal": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Goal must not be empty."
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_api.py -v`
Expected: `4 passed`

- [ ] **Step 5: Run the full backend test suite**

Run: `pytest tests -v`
Expected: all ontology, event, composer, and API tests pass

- [ ] **Step 6: Commit**

```bash
git add backend/main.py tests/test_api.py
git commit -m "feat: add fastapi endpoints for classroom service flow"
```

### Task 6: Add the Streamlit demo page and run manual verification

**Files:**
- Create: `frontend/app.py`
- Create: `README.md`

- [ ] **Step 1: Write the Streamlit frontend**

```python
# frontend/app.py
from __future__ import annotations

import os

import requests
import streamlit as st

BACKEND_BASE_URL = os.environ.get("BACKEND_BASE_URL", "http://127.0.0.1:8000")


def backend_get(path: str):
    response = requests.get(f"{BACKEND_BASE_URL}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def backend_post(path: str, payload: dict | None = None):
    response = requests.post(f"{BACKEND_BASE_URL}{path}", json=payload or {}, timeout=30)
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="Smart Classroom IoT MVP", layout="wide")
st.title("Smart Classroom IoT Service Demo")
st.caption("SSN/SOSA modeling, semantic event inference, and LLM service composition")

left, right = st.columns(2)

with left:
    st.subheader("Collection Tasks")
    if st.button("Load Ontology Tasks", use_container_width=True):
        st.session_state["tasks"] = backend_get("/model/tasks")
    st.json(st.session_state.get("tasks", []))

with right:
    st.subheader("Manual Composition")
    goal = st.text_input(
        "Goal Service",
        value="Improve classroom air quality and keep an incident record.",
    )
    if st.button("Generate Manual Composition", use_container_width=True):
        st.session_state["manual_composition"] = backend_post("/compose/manual", {"goal": goal})
    st.json(st.session_state.get("manual_composition"))

st.subheader("Simulation Control")
scenario = st.selectbox("Scenario", ["normal", "risk"])
if st.button("Simulate Next Tick", use_container_width=True):
    st.session_state["state"] = backend_post("/simulator/tick", {"scenario": scenario})

if st.button("Re-run Automatic Composition", use_container_width=True):
    auto_composition = backend_post("/compose/auto")
    state = st.session_state.get("state", {})
    state["auto_composition"] = auto_composition
    st.session_state["state"] = state

if st.button("Refresh Latest State", use_container_width=True):
    st.session_state["state"] = backend_get("/state/latest")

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
```

````markdown
# Smart Classroom IoT MVP

## Environment

Set these variables before starting the backend:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_MODEL`

Optional for the frontend:

- `BACKEND_BASE_URL` default: `http://127.0.0.1:8000`

## Install

`python -m pip install -r requirements.txt`

## Run the backend

`uvicorn backend.main:app --reload`

## Run the frontend

`streamlit run frontend/app.py`

## Demo flow

1. Load ontology tasks.
2. Run one `normal` tick.
3. Run one `risk` tick.
4. Inspect generated events and automatic composition.
5. Enter a custom goal and run manual composition.
````

- [ ] **Step 2: Start the backend locally**

Run: `uvicorn backend.main:app --reload`
Expected: FastAPI starts on `http://127.0.0.1:8000`

- [ ] **Step 3: Start the frontend locally**

Run: `streamlit run frontend/app.py`
Expected: Streamlit starts and prints a local URL

- [ ] **Step 4: Manually verify the demo flow**

Check:
- `Load Ontology Tasks` shows four generated collection tasks
- one `normal` tick shows observations and only `RoomOccupied`
- one `risk` tick shows complex events and auto composition
- `Re-run Automatic Composition` returns a structured result for the current complex event
- manual composition returns structured `selected_services`, `workflow_steps`, and `reason`

- [ ] **Step 5: Commit**

```bash
git add frontend/app.py README.md
git commit -m "feat: add streamlit demo for smart classroom mvp"
```
