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
