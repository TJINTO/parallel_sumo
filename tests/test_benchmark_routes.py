from parallel_sumo_open.benchmark_routes import (
    build_routes_document,
    extract_vehicle_blocks,
    select_evenly_spaced_indices,
)


def test_select_evenly_spaced_indices_spans_full_source() -> None:
    assert select_evenly_spaced_indices(10, 4) == [0, 3, 6, 9]


def test_select_evenly_spaced_indices_rejects_oversubscribe() -> None:
    try:
        select_evenly_spaced_indices(3, 4)
    except ValueError as exc:
        assert "cannot exceed" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_extract_vehicle_blocks_and_build_document() -> None:
    source = """
<?xml version="1.0" encoding="UTF-8"?>
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">
    <vehicle id="a" type="veh_passenger" depart="0.00">
        <route edges="e0 e1" />
    </vehicle>
    <vehicle id="b" type="veh_passenger" depart="10.00">
        <route edges="e2 e3" />
    </vehicle>
</routes>
""".strip()
    blocks = extract_vehicle_blocks(source)
    assert len(blocks) == 2
    rendered = build_routes_document(blocks[:1])
    assert '<vType id="veh_passenger" vClass="passenger" />' in rendered
    assert rendered.count("<vehicle ") == 1
