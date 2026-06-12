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
