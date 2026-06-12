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
