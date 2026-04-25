from src.core.contracts import Calibration, Frame, TrackState
from src.core.errors import PipelineError
from src.infer.realtime_counter import RealtimeCounter
from src.service.calibration_store import InMemoryCalibrationStore


def test_calibration_computes_pixel_to_mm_scale() -> None:
    calibration = Calibration.from_points(
        calibration_id="cal-1",
        source_id="cam-1",
        image_frame_id=0,
        point_a_px=(0.0, 0.0),
        point_b_px=(50.0, 0.0),
        known_length_mm=5.0,
    )
    assert calibration.px_per_unit == 10.0
    assert calibration.length_px_to_mm(20.0) == 2.0
    assert calibration.area_px_to_mm2(100.0) == 1.0


def test_calibration_rejects_overlapping_points_and_negative_length() -> None:
    try:
        Calibration.from_points(
            calibration_id="bad",
            source_id="cam-1",
            image_frame_id=0,
            point_a_px=(1.0, 1.0),
            point_b_px=(1.0, 1.0),
            known_length_mm=5.0,
        )
        assert False, "expected PipelineError"
    except PipelineError:
        assert True

    try:
        Calibration.from_points(
            calibration_id="bad",
            source_id="cam-1",
            image_frame_id=0,
            point_a_px=(0.0, 0.0),
            point_b_px=(1.0, 0.0),
            known_length_mm=-1.0,
        )
        assert False, "expected PipelineError"
    except PipelineError:
        assert True


def test_calibration_store_isolates_source_and_session() -> None:
    store = InMemoryCalibrationStore()
    store.create(source_id="cam-1", session_id="s1", image_frame_id=0, point_a_px=(0.0, 0.0), point_b_px=(100.0, 0.0), known_length_mm=10.0)
    store.create(source_id="cam-1", session_id="s2", image_frame_id=0, point_a_px=(0.0, 0.0), point_b_px=(200.0, 0.0), known_length_mm=10.0)
    assert store.get_latest("cam-1", "s1").px_per_unit == 10.0  # type: ignore[union-attr]
    assert store.get_latest("cam-1", "s2").px_per_unit == 20.0  # type: ignore[union-attr]
    assert store.get_latest("cam-1", "missing") is None


def test_same_mask_gets_different_real_size_under_different_scales() -> None:
    frame = Frame(frame_id=1, timestamp=1.0, source_id="cam-1", image=None)
    track = TrackState(track_id="t1", birth_ts=1.0, last_seen_ts=1.0, area_px=100.0, eq_diameter_px=10.0, state="stable")
    cal_a = Calibration.from_points(calibration_id="a", source_id="cam-1", image_frame_id=0, point_a_px=(0.0, 0.0), point_b_px=(100.0, 0.0), known_length_mm=10.0)
    cal_b = Calibration.from_points(calibration_id="b", source_id="cam-1", image_frame_id=0, point_a_px=(0.0, 0.0), point_b_px=(50.0, 0.0), known_length_mm=10.0)
    prop_a = next(e for e in RealtimeCounter(calibration_lookup=lambda _source, _session: cal_a).process_tracks(frame, [track]) if e.event_type == "bubble.property.update")
    prop_b = next(e for e in RealtimeCounter(calibration_lookup=lambda _source, _session: cal_b).process_tracks(frame, [track]) if e.event_type == "bubble.property.update")
    assert prop_a.payload["bubbles"][0]["eq_diameter_px"] == prop_b.payload["bubbles"][0]["eq_diameter_px"]
    assert prop_a.payload["bubbles"][0]["eq_diameter_mm"] != prop_b.payload["bubbles"][0]["eq_diameter_mm"]
