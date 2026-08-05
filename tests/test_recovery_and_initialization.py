import numpy as np

from detect_and_track import DetectNTracker, GuardedObjectDetTracker, ObjectDetTracker


class RecordingDetector:
    def __init__(self, detections):
        self.detections = detections
        self.frame_shapes = []
        self.conf_thresholds = []

    def infer(self, frame, conf_threshold=None):
        self.frame_shapes.append(frame.shape)
        self.conf_thresholds.append(conf_threshold)
        return [dict(detection) for detection in self.detections]


class RecordingTrackModel:
    def __init__(self):
        self.init_calls = []

    def init(self, frame, bbox):
        self.init_calls.append((frame, list(bbox)))


def make_detection(conf, bbox):
    return {
        "bbox": list(bbox),
        "conf": float(conf),
        "cls": 0,
        "name": "UAV",
    }


def test_local_recovery_detects_on_full_frame_then_filters_by_search_range():
    inside = make_detection(0.8, [910, 510, 950, 550])
    outside_low = make_detection(0.3, [100, 100, 140, 140])  # 低于 high_conf，应被 ROI 滤掉
    detector = RecordingDetector([inside, outside_low])
    tracker_model = RecordingTrackModel()
    state_machine = DetectNTracker(
        detector,
        tracker_model,
        track_params={
            "local_detect_conf_threshold": 0.1,
            "recovery_accept_conf": 0.25,
            "recovery_high_conf": 0.45,
            "redetect_min_center_score": 0.0,
            "redetect_min_consistency_score": 0.0,
        },
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    recovered = state_machine.re_detect(
        frame,
        last_bbox=[900, 500, 940, 540],
        redect_range=640,
    )

    assert detector.frame_shapes == [(1080, 1920, 3)]
    assert detector.conf_thresholds == [0.1]
    assert recovered["bbox"] == inside["bbox"]
    # 低分框在 ROI 外，不进候选或被拒
    assert all(
        c["bbox"] != outside_low["bbox"] or c.get("reject_reason")
        for c in state_machine.last_re_detect_candidates
    )
    assert len([c for c in state_machine.last_re_detect_candidates if c["bbox"] == inside["bbox"]]) == 1


class DetectThenInitializeStateMachine:
    def __init__(self, detection):
        self.detection = detection
        self.status = "detect"
        self.current_target_bbox = None
        self.init_calls = []

    def process_frame(self, frame):
        return {
            "status": "detect",
            "detections": [self.detection],
            "track_result": None,
            "re_detect_result": None,
        }

    def track_target(self, frame, target_bbox=None):
        self.init_calls.append((frame, list(target_bbox)))
        self.current_target_bbox = list(target_bbox)
        self.status = "track"
        return {"bbox": list(target_bbox), "conf": 1.0, "success": True}

    def reset(self):
        self.status = "detect"
        self.current_target_bbox = None


def test_confirmed_detection_initializes_tracker_on_same_frame():
    detection = make_detection(0.8, [100, 100, 140, 140])
    state_machine = DetectThenInitializeStateMachine(detection)
    runner = GuardedObjectDetTracker(
        streamer=None,
        detectntracker=state_machine,
        dettrack_rules={
            "center": [960, 540],
            "detect_conf": 0.7,
            "confirm_frames": 1,
            "confirm_window": 1,
            "confirm_iou": 0.2,
        },
        guard_params={"enabled": False},
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    result = runner.step(frame)

    assert len(state_machine.init_calls) == 1
    assert state_machine.init_calls[0][0] is frame
    assert state_machine.init_calls[0][1] == detection["bbox"]
    assert result["status"] == "track"


def test_base_runner_initializes_tracker_on_confirmation_frame():
    detection = make_detection(0.8, [100, 100, 140, 140])
    state_machine = DetectThenInitializeStateMachine(detection)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    runner = ObjectDetTracker(
        streamer=[(0, frame)],
        detectntracker=state_machine,
        dettrack_rules={
            "center": [960, 540],
            "detect_conf": 0.7,
            "confirm_frames": 1,
            "confirm_window": 1,
            "confirm_iou": 0.2,
        },
    )

    runner.run()

    assert len(state_machine.init_calls) == 1
    assert state_machine.init_calls[0][0] is frame
