import numpy as np

from detect_and_track import DetectNTracker


class RecordingDetector:
    def __init__(self, detections_by_call):
        self.detections_by_call = list(detections_by_call)
        self.conf_thresholds = []
        self.call_count = 0

    def infer(self, frame, conf_threshold=None):
        self.conf_thresholds.append(conf_threshold)
        idx = min(self.call_count, len(self.detections_by_call) - 1)
        self.call_count += 1
        return [dict(item) for item in self.detections_by_call[idx]]


class StubTrackModel:
    def __init__(self, track_bbox, conf=0.99):
        self.track_bbox = list(track_bbox)
        self.conf = conf
        self.init_calls = []

    def init(self, frame, bbox):
        self.init_calls.append(list(bbox))
        self.track_bbox = list(bbox)

    def infer(self, frame):
        return {"bbox": list(self.track_bbox), "conf": self.conf, "success": True}


def make_det(conf, bbox):
    return {"bbox": list(bbox), "conf": float(conf), "cls": 0, "name": "UAV"}


def test_track_verify_corrects_on_hit_after_interval():
    track_box = [100, 100, 140, 140]
    true_box = [120, 120, 160, 160]  # 有重叠但 IoU 约 0.14 < 0.3，应纠偏
    detector = RecordingDetector([[make_det(0.8, true_box)]])
    tracker = StubTrackModel(track_box, conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "verify_enabled": True,
            "verify_interval": 2,
            "verify_small_interval": 2,
            "verify_small_max_side": 8,
            "verify_miss_frames": 3,
            "verify_conf_threshold": 0.25,
            "verify_search_range": 640,
            "verify_min_center_score": 0.2,
            "verify_correct_on_hit": True,
            "verify_correct_iou": 0.3,
            "verify_correct_min_conf": 0.25,
            "verify_correct_min_iou": 0.02,
            "verify_clear_min_iou": 0.05,
            "track_score_threshold": 0.5,
            "tracker_conf_threshold": 0.1,
            "min_scale_similarity": 0.1,
            "min_center_score": 0.1,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sm.track_target(frame, target_bbox=track_box)

    # frame 1: accept track, not yet verify
    r1 = sm.process_frame(frame)
    assert r1["status"] == "track"
    assert r1.get("track_verify") is None
    assert len(tracker.init_calls) == 1

    # frame 2: verify hits and corrects due to low IoU
    r2 = sm.process_frame(frame)
    assert r2["track_verify"]["hit"] is True
    assert r2["track_verify"]["needs_correct"] is True
    assert r2["track_verify"]["corrected"] is True
    assert r2["track_result"]["bbox"] == true_box
    assert tracker.init_calls[-1] == true_box
    assert sm.current_target_bbox == true_box


def test_track_verify_aligned_hit_does_not_reinit():
    track_box = [100, 100, 140, 140]
    aligned = [102, 102, 138, 138]  # IoU 高，只确认不纠偏
    detector = RecordingDetector([[make_det(0.85, aligned)]])
    tracker = StubTrackModel(track_box, conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "verify_enabled": True,
            "verify_interval": 1,
            "verify_small_interval": 1,
            "verify_small_max_side": 8,
            "verify_miss_frames": 3,
            "verify_conf_threshold": 0.25,
            "verify_search_range": 640,
            "verify_min_center_score": 0.2,
            "verify_correct_on_hit": True,
            "verify_correct_iou": 0.3,
            "track_score_threshold": 0.5,
            "tracker_conf_threshold": 0.1,
            "min_scale_similarity": 0.1,
            "min_center_score": 0.1,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sm.track_target(frame, target_bbox=track_box)
    r1 = sm.process_frame(frame)
    assert r1["track_verify"]["hit"] is True
    assert r1["track_verify"]["needs_correct"] is False
    assert r1["track_verify"].get("corrected") is False
    assert len(tracker.init_calls) == 1
    assert sm.current_target_bbox == track_box


def test_track_verify_loose_conf_saves_hit_after_primary_miss():
    """主阈值无框时，宽松复检 + 高 IoU → 清 miss（真机弱分场景）。"""
    track_box = [100, 100, 140, 140]
    aligned = [102, 102, 138, 138]

    class TwoShotDetector:
        def __init__(self):
            self.calls = []

        def infer(self, frame, conf_threshold=None):
            self.calls.append(conf_threshold)
            if conf_threshold is not None and float(conf_threshold) <= 0.1:
                return [make_det(0.12, aligned)]
            return []

    detector = TwoShotDetector()
    tracker = StubTrackModel(track_box, conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "verify_enabled": True,
            "verify_interval": 1,
            "verify_small_interval": 1,
            "verify_small_max_side": 8,
            "verify_miss_frames": 2,
            "verify_conf_threshold": 0.25,
            "verify_loose_conf_threshold": 0.1,
            "verify_search_range": 640,
            "verify_min_center_score": 0.2,
            "verify_clear_min_iou": 0.05,
            "verify_correct_on_hit": True,
            "verify_correct_iou": 0.3,
            "track_score_threshold": 0.5,
            "tracker_conf_threshold": 0.1,
            "min_scale_similarity": 0.1,
            "min_center_score": 0.1,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sm.track_target(frame, target_bbox=track_box)
    r1 = sm.process_frame(frame)
    assert r1["status"] == "track"
    assert r1["track_verify"]["hit"] is True
    assert r1["track_verify"].get("loose_pass") is True
    assert r1["verify_miss_count"] == 0
    assert r1["track_verify"].get("corrected") is not True
    assert r1["track_verify"].get("solid_hit") is not True
    assert r1["track_verify"].get("miss_action") == "clear_aligned_loose"
    assert detector.calls == [0.25, 0.1]


def test_loose_low_iou_stalls_miss_does_not_clear():
    """loose 且无重叠：冻结 miss，不重置恢复进度。"""
    track_box = [100, 100, 120, 120]
    near_no_overlap = [120, 100, 140, 120]

    class TwoShotDetector:
        def infer(self, frame, conf_threshold=None):
            if conf_threshold is not None and float(conf_threshold) <= 0.1:
                return [make_det(0.12, near_no_overlap)]
            return []

    sm = DetectNTracker(
        TwoShotDetector(),
        StubTrackModel(track_box, conf=0.99),
        track_params={
            "verify_enabled": True,
            "verify_interval": 1,
            "verify_small_interval": 1,
            "verify_fast_interval": 1,
            "verify_fast_small_interval": 1,
            "verify_small_max_side": 8,
            "verify_miss_frames": 5,
            "verify_conf_threshold": 0.25,
            "verify_loose_conf_threshold": 0.1,
            "verify_search_range": 640,
            "verify_min_center_score": 0.2,
            "verify_clear_min_iou": 0.05,
            "verify_correct_on_hit": True,
            "track_score_threshold": 0.5,
            "tracker_conf_threshold": 0.1,
            "min_scale_similarity": 0.1,
            "min_center_score": 0.1,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sm.track_target(frame, target_bbox=track_box)
    sm.verify_miss_count = 3
    r1 = sm.process_frame(frame)
    assert r1["track_verify"]["hit"] is True
    assert r1["track_verify"].get("loose_pass") is True
    assert r1["verify_miss_count"] == 3
    assert r1["track_verify"].get("miss_action") == "stall_loose"


def test_aligned_loose_clears_existing_miss():
    """真机弱分高 IoU：清 miss。"""
    track_box = [100, 100, 140, 140]
    aligned = [102, 102, 138, 138]

    class TwoShotDetector:
        def infer(self, frame, conf_threshold=None):
            if conf_threshold is not None and float(conf_threshold) <= 0.1:
                return [make_det(0.10, aligned)]
            return []

    sm = DetectNTracker(
        TwoShotDetector(),
        StubTrackModel(track_box, conf=0.99),
        track_params={
            "verify_enabled": True,
            "verify_interval": 1,
            "verify_small_interval": 1,
            "verify_fast_interval": 1,
            "verify_fast_small_interval": 1,
            "verify_small_max_side": 8,
            "verify_miss_frames": 5,
            "verify_conf_threshold": 0.25,
            "verify_loose_conf_threshold": 0.1,
            "verify_search_range": 640,
            "verify_min_center_score": 0.2,
            "verify_clear_min_iou": 0.05,
            "verify_correct_on_hit": True,
            "track_score_threshold": 0.5,
            "tracker_conf_threshold": 0.1,
            "min_scale_similarity": 0.1,
            "min_center_score": 0.1,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sm.track_target(frame, target_bbox=track_box)
    sm.verify_miss_count = 3
    r1 = sm.process_frame(frame)
    assert r1["verify_miss_count"] == 0
    assert r1["track_verify"].get("miss_action") == "clear_aligned_loose"


def test_verify_skip_correct_on_zero_iou_or_loose():
    track_box = [100, 100, 120, 120]
    far_box = [200, 200, 220, 220]  # IoU=0，中心分可能仍过 0.2 若门很松…用近一点但无重叠
    # 紧邻无重叠：IoU=0，中心仍较近
    near_no_overlap = [120, 100, 140, 120]
    detector = RecordingDetector([[make_det(0.8, near_no_overlap)]])
    tracker = StubTrackModel(track_box, conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "verify_enabled": True,
            "verify_interval": 1,
            "verify_small_interval": 1,
            "verify_small_max_side": 8,
            "verify_miss_frames": 5,
            "verify_conf_threshold": 0.25,
            "verify_loose_conf_threshold": 0.25,
            "verify_search_range": 640,
            "verify_min_center_score": 0.2,
            "verify_correct_on_hit": True,
            "verify_correct_iou": 0.3,
            "verify_correct_min_conf": 0.25,
            "verify_correct_min_iou": 0.02,
            "verify_clear_min_iou": 0.05,
            "track_score_threshold": 0.5,
            "tracker_conf_threshold": 0.1,
            "min_scale_similarity": 0.1,
            "min_center_score": 0.1,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sm.track_target(frame, target_bbox=track_box)
    r1 = sm.process_frame(frame)
    assert r1["track_verify"]["hit"] is True
    assert r1["track_verify"]["iou"] == 0.0 or r1["track_verify"]["iou"] < 0.02
    assert r1["track_verify"].get("corrected") is not True
    assert r1["track_verify"].get("correct_skip_reason") == "low_iou"
    assert len(tracker.init_calls) == 1  # 未重 init


def test_track_verify_misses_enter_lost_recovery():
    track_box = [100, 100, 120, 120]
    detector = RecordingDetector([[]])  # always empty
    tracker = StubTrackModel(track_box, conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "verify_enabled": True,
            "verify_interval": 1,
            "verify_small_interval": 1,
            "verify_fast_interval": 1,
            "verify_fast_small_interval": 1,
            "verify_small_max_side": 8,
            "verify_miss_frames": 2,
            "verify_conf_threshold": 0.25,
            "verify_loose_conf_threshold": 0.25,
            "verify_search_range": 640,
            "verify_correct_on_hit": True,
            "local_detect_conf_threshold": 0.1,
            "max_local_redetect_frames": 5,
            "track_score_threshold": 0.5,
            "tracker_conf_threshold": 0.1,
            "min_scale_similarity": 0.1,
            "min_center_score": 0.1,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sm.track_target(frame, target_bbox=track_box)

    r1 = sm.process_frame(frame)
    assert r1["status"] == "track"
    assert r1["verify_miss_count"] == 1

    r2 = sm.process_frame(frame)
    assert r2.get("verify_trigger_recovery") is True
    assert r2["status"] in ("lost_recovery", "detect", "track")


def test_recovery_high_conf_bypasses_far_center_gate():
    """错锚点时，高分真机不应被 low_center_score 误杀。"""
    true_uav = make_det(0.82, [400, 200, 440, 240])
    detector = RecordingDetector([[true_uav]])
    tracker = StubTrackModel([900, 500, 940, 540], conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "local_detect_conf_threshold": 0.1,
            "recovery_accept_conf": 0.25,
            "recovery_high_conf": 0.5,
            "redetect_min_center_score": 0.5,
            "redetect_min_consistency_score": 0.5,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    recovered = sm.re_detect(
        frame,
        last_bbox=[900, 500, 940, 540],
        redect_range=1280,
        center_gate=0.5,
    )
    assert recovered is not None
    assert recovered["bbox"] == true_uav["bbox"]
    assert recovered.get("high_conf_bypass") is True


def test_recovery_rejects_low_conf_background_near_anchor():
    """近锚点但低检测分的背景假阳不得恢复。"""
    bg_fp = make_det(0.16, [910, 510, 950, 550])
    detector = RecordingDetector([[bg_fp]])
    tracker = StubTrackModel([900, 500, 940, 540], conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "local_detect_conf_threshold": 0.1,
            "recovery_accept_conf": 0.25,
            "recovery_high_conf": 0.5,
            "redetect_min_center_score": 0.25,
            "redetect_min_consistency_score": 0.0,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    recovered = sm.re_detect(
        frame,
        last_bbox=[900, 500, 940, 540],
        redect_range=640,
        center_gate=0.25,
    )
    assert recovered is None
    assert sm.last_re_detect_candidates[0]["reject_reason"] == "low_detect_conf"


def test_recovery_prefers_high_conf_over_near_low_conf():
    near_low = make_det(0.28, [910, 510, 950, 550])
    far_high = make_det(0.84, [400, 200, 440, 240])
    detector = RecordingDetector([[near_low, far_high]])
    tracker = StubTrackModel([900, 500, 940, 540], conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "local_detect_conf_threshold": 0.1,
            "recovery_accept_conf": 0.25,
            "recovery_high_conf": 0.5,
            "redetect_min_center_score": 0.5,
            "redetect_min_consistency_score": 0.5,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    recovered = sm.re_detect(
        frame,
        last_bbox=[900, 500, 940, 540],
        redect_range=1280,
        center_gate=0.5,
    )
    assert recovered is not None
    assert recovered["bbox"] == far_high["bbox"]


def test_recovery_high_conf_outside_roi_still_rescues():
    """高分真机在错锚点 ROI 外也应全图救援。"""
    true_uav = make_det(0.82, [100, 80, 140, 120])
    detector = RecordingDetector([[true_uav]])
    tracker = StubTrackModel([900, 500, 940, 540], conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "local_detect_conf_threshold": 0.1,
            "recovery_accept_conf": 0.25,
            "recovery_high_conf": 0.45,
            "redetect_min_center_score": 0.5,
            "redetect_min_consistency_score": 0.5,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    recovered = sm.re_detect(
        frame,
        last_bbox=[900, 500, 940, 540],
        redect_range=200,  # ROI 盖不到真机
        center_gate=0.5,
    )
    assert recovered is not None
    assert recovered["bbox"] == true_uav["bbox"]


def test_verify_miss_switches_to_fast_interval():
    track_box = [100, 100, 140, 140]  # not small if small_max_side=8... 40>8 so normal
    detector = RecordingDetector([[]])
    tracker = StubTrackModel(track_box, conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "verify_enabled": True,
            "verify_interval": 20,
            "verify_small_interval": 15,
            "verify_fast_interval": 10,
            "verify_fast_small_interval": 8,
            "verify_small_max_side": 8,
            "verify_miss_frames": 5,
            "verify_conf_threshold": 0.25,
            "verify_loose_conf_threshold": 0.25,  # disable loose second pass
            "verify_search_range": 640,
            "verify_search_range_max": 960,
            "track_score_threshold": 0.5,
            "tracker_conf_threshold": 0.1,
            "min_scale_similarity": 0.1,
            "min_center_score": 0.1,
        },
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sm.track_target(frame, target_bbox=track_box)
    assert sm._verify_interval_for_bbox(track_box) == 20
    sm.verify_miss_count = 1
    assert sm._verify_interval_for_bbox(track_box) == 10
    assert sm._verify_search_range_now() == 800  # 640 * 1.25


def test_recovery_roi_grows_and_center_gate_relaxes():
    detector = RecordingDetector([[]])
    tracker = StubTrackModel([100, 100, 120, 120], conf=0.99)
    sm = DetectNTracker(
        detector,
        tracker,
        track_params={
            "redect_range": 640,
            "recovery_range_step": 160,
            "recovery_search_range_max": 1280,
            "redetect_min_center_score": 0.5,
        },
    )
    assert sm._recovery_range_for_attempt(1) == 640
    assert sm._recovery_range_for_attempt(2) == 800
    assert sm._recovery_range_for_attempt(5) == 1280
    assert abs(sm._recovery_center_gate_for_attempt(1) - 0.5) < 1e-6
    assert abs(sm._recovery_center_gate_for_attempt(3) - 0.4) < 1e-6
    assert abs(sm._recovery_center_gate_for_attempt(10) - 0.25) < 1e-6


def test_debug_legend_is_ascii_only():
    from run_from_config import _debug_panel_lines

    lines = _debug_panel_lines({"status": "detect", "detections": []})
    legend = lines[1]
    assert "D=detect" in legend
    assert all(ord(ch) < 128 for ch in legend)


def test_runtime_config_reads_track_verify_and_advanced(tmp_path):
    import yaml
    from run_from_config import read_runtime_config

    config = {
        "paths": {
            "video_path": "input.mp4",
            "detect_weights": "detector.pt",
            "track_config": "tracker.yaml",
            "track_weights": "tracker.pth",
            "track_repo": ".",
        },
        "detect": {"conf_threshold": 0.25, "imgsz": [736, 1280]},
        "track": {"score_threshold": 0.95},
        "track_verify": {"enabled": True, "interval": 5, "miss_frames": 3},
        "lost_recovery": {"search_range": 640, "max_frames": 10, "conf_threshold": 0.1},
        "advanced": {
            "track": {"template_weight": 0.4, "scale_weight": 0.4, "kalman_weight": 0.2},
            "detect": {"classes": [0], "max_det": 5},
        },
        "output": {"output_dir": "outputs"},
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    runtime = read_runtime_config(str(path))
    assert runtime["track_params"]["track_score_threshold"] == 0.95
    assert runtime["track_params"]["verify_enabled"] is True
    assert runtime["track_params"]["verify_interval"] == 5
    assert runtime["track_params"]["verify_miss_frames"] == 3
    assert runtime["track_params"]["redect_range"] == 640
    assert runtime["track_params"]["max_local_redetect_frames"] == 10
    assert runtime["track_params"]["local_detect_conf_threshold"] == 0.1
    assert runtime["track_params"]["template_weight"] == 0.4
    assert runtime["classes"] == [0]
    assert runtime["track_params"]["verify_fast_interval"] == 10
    assert runtime["track_params"]["recovery_range_step"] == 160
    assert runtime["track_params"]["recovery_accept_conf"] == 0.25
    assert runtime["track_params"]["recovery_high_conf"] == 0.45
