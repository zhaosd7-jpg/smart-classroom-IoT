from __future__ import annotations

import logging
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
LOGGER = logging.getLogger(__name__)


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
        raise HTTPException(status_code=503, detail="LLM composer is not configured.")
    try:
        return runtime.composer.compose(
            goal=goal,
            observations=runtime.state.observations,
            atomic_events=runtime.state.atomic_events,
            complex_events=runtime.state.complex_events,
        )
    except HTTPException:
        raise
    except Exception as exc:
        LOGGER.exception("Service composition failed for goal: %s", goal)
        raise HTTPException(
            status_code=502,
            detail=f"Service composition failed: {exc}",
        ) from exc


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
