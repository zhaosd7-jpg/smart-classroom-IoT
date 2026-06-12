from backend.events import evaluate_atomic_events, evaluate_complex_events
from backend.models import CollectionTask
from backend.simulator import ClassroomSimulator


TASKS = [
    CollectionTask(
        task_id="collect_co2_sensor",
        sensor_id="co2_sensor",
        property="co2",
        unit="ppm",
        sampling_interval_seconds=5,
    ),
    CollectionTask(
        task_id="collect_humidity_sensor",
        sensor_id="humidity_sensor",
        property="humidity",
        unit="%",
        sampling_interval_seconds=5,
    ),
    CollectionTask(
        task_id="collect_occupancy_sensor",
        sensor_id="occupancy_sensor",
        property="occupancy",
        unit="people",
        sampling_interval_seconds=5,
    ),
    CollectionTask(
        task_id="collect_temperature_sensor",
        sensor_id="temperature_sensor",
        property="temperature",
        unit="C",
        sampling_interval_seconds=5,
    ),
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
