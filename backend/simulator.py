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
