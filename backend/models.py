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
