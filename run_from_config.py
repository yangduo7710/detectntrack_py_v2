import argparse
import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from data_loader import VideoFileStreamer, is_stream_source
from detect_and_track import DetectNTracker, GuardedObjectDetTracker, ObjectDetTracker, xywh_to_xyxy
from models import DetectModel, TrackModel


DEFAULT_CONFIG = str(Path(__file__).resolve().parent / "config" / "run.yaml")
Color = Tuple[int, int, int]


def _normalize_bbox(
    bbox: Optional[Sequence[Any]],
    width: int,
    height: int,
) -> Optional[Tuple[int, int, int, int]]:
    if bbox is None or len(bbox) != 4:
        return None

    x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _draw_label(frame: np.ndarray, text: str, x: int, y: int, color: Color) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    left = max(0, min(frame.shape[1] - text_width - 8, x))
    top = max(0, y - text_height - baseline - 8)
    right = left + text_width + 8
    bottom = top + text_height + baseline + 8
    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 0), -1)
    cv2.rectangle(frame, (left, top), (right, bottom), color, 1)
    cv2.putText(
        frame,
        text,
        (left + 4, bottom - baseline - 4),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_box(frame: np.ndarray, bbox: Optional[Sequence[Any]], text: str, color: Color) -> None:
    height, width = frame.shape[:2]
    box = _normalize_bbox(bbox, width, height)
    if box is None:
        return

    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if text:
        _draw_label(frame, text, x1, y1, color)


def _score_text(prefix: str, item: Dict[str, Any]) -> str:
    conf = item.get("conf", None)
    if conf is None:
        return prefix
    return f"{prefix} {float(conf):.2f}"


def _judge_score_text(value: Any) -> str:
    if value is None:
        return "--"
    return f"{float(value):.2f}"


def _box_label(kind: str, index: Optional[int] = None) -> str:
    labels = {
        "detect": "D",
        "track": "T",
        "local": "L",
        "redetect": "R",
        "verify": "V",
    }
    label = labels[kind]
    return f"{label}{index}" if index is not None else label


def _visible_local_candidates(candidates: Sequence[Dict[str, Any]]) -> list:
    return [
        (index, candidate)
        for index, candidate in enumerate(candidates)
        if not candidate.get("accepted", False)
    ]


def _local_candidate_lines(candidate: Dict[str, Any]) -> list:
    lines = [
        (
            f"LDET D:{_judge_score_text(candidate.get('conf'))} "
            f"J:{_judge_score_text(candidate.get('consistency_score'))}"
        ),
        (
            f"S:{_judge_score_text(candidate.get('scale_score'))} "
            f"K:{_judge_score_text(candidate.get('kalman_score'))} "
            f"C:{_judge_score_text(candidate.get('center_score'))}"
        ),
    ]
    reject_reason = candidate.get("reject_reason")
    if reject_reason:
        lines.append(f"R:{reject_reason}")
    return lines


def _debug_panel_lines(result: Dict[str, Any]) -> list:
    status = str(result.get("status", ""))
    lines = [
        f"STATE: {status}",
        "BOX: D=detect T=track L=local(magenta) R=redetect V=verify(correct-only)",
    ]

    guard_reason = result.get("guard_exit_reason")
    if guard_reason:
        lines.append(f"GUARD: {guard_reason}")

    for index, det in enumerate(result.get("detections", []) or []):
        lines.append(f"D{index} conf:{_judge_score_text(det.get('conf'))}")

    track_judge = result.get("track_judge") or {}
    if track_judge:
        lines.append(
            f"T0 J:{_judge_score_text(track_judge.get('total_score'))} "
            f"T:{_judge_score_text(track_judge.get('template_score'))} "
            f"S:{_judge_score_text(track_judge.get('scale_score'))} "
            f"K:{_judge_score_text(track_judge.get('kalman_score'))}"
        )
        if track_judge.get("reject_reason"):
            lines.append(f"T0 reject:{track_judge['reject_reason']}")

    track_verify = result.get("track_verify")
    if track_verify:
        hit = "hit" if track_verify.get("hit") else "miss"
        lines.append(
            f"V0 {hit} D:{_judge_score_text(track_verify.get('conf'))} "
            f"IoU:{_judge_score_text(track_verify.get('iou'))} "
            f"C:{_judge_score_text(track_verify.get('center_score'))}"
        )
        if track_verify.get("corrected"):
            lines.append("V0 corrected")
        elif track_verify.get("hit"):
            if track_verify.get("solid_hit"):
                lines.append("V0 confirmed")
            else:
                action = track_verify.get("miss_action", "stall")
                lines.append(f"V0 soft:{action}")
            if track_verify.get("correct_skip_reason"):
                lines.append(f"V0 no_correct:{track_verify['correct_skip_reason']}")
        if track_verify.get("reject_reason"):
            lines.append(f"V0 reject:{track_verify['reject_reason']}")
    elif status == "track":
        lines.append(
            f"V: miss={result.get('verify_miss_count', 0)}/"
            f"{result.get('verify_miss_frames', 0)} "
            f"since={result.get('frames_since_verify', 0)}/"
            f"{result.get('verify_interval', '--')}"
        )

    if result.get("verify_trigger_recovery"):
        lines.append("V->LOST_RECOVERY")

    if status == "lost_recovery":
        lines.append(
            f"LOST: {result.get('local_recovery_count', 0)}/"
            f"{result.get('local_recovery_max_frames', 0)} "
            f"local_conf>={_judge_score_text(result.get('local_detect_conf_threshold'))} "
            f"accept>={_judge_score_text(result.get('recovery_accept_conf'))} "
            f"roi={result.get('recovery_search_range', '--')} "
            f"Cgate={_judge_score_text(result.get('recovery_center_gate'))}"
        )

    local_candidates = result.get("local_recovery_candidates", []) or []
    if status == "lost_recovery" and not local_candidates:
        lines.append("LDET: none")
    for index, candidate in _visible_local_candidates(local_candidates):
        lines.append(
            f"L{index} D:{_judge_score_text(candidate.get('conf'))} "
            f"J:{_judge_score_text(candidate.get('consistency_score'))} "
            f"S:{_judge_score_text(candidate.get('scale_score'))} "
            f"K:{_judge_score_text(candidate.get('kalman_score'))} "
            f"C:{_judge_score_text(candidate.get('center_score'))}"
        )
        if candidate.get("reject_reason"):
            lines.append(f"L{index} reject:{candidate['reject_reason']}")

    re_detect_result = result.get("re_detect_result")
    if re_detect_result:
        lines.append(
            f"R0 D:{_judge_score_text(re_detect_result.get('conf'))} "
            f"J:{_judge_score_text(re_detect_result.get('consistency_score'))} "
            f"C:{_judge_score_text(re_detect_result.get('center_score'))}"
        )
    return lines


def _draw_debug_panel(frame: np.ndarray, lines: Sequence[str]) -> None:
    if not lines:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    line_height = 22
    padding = 10
    text_width = max(
        cv2.getTextSize(text, font, font_scale, thickness)[0][0]
        for text in lines
    )
    panel_width = min(frame.shape[1], text_width + padding * 2)
    panel_height = min(frame.shape[0], line_height * len(lines) + padding * 2)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for index, text in enumerate(lines):
        y = padding + 16 + index * line_height
        if y >= frame.shape[0]:
            break
        cv2.putText(
            frame,
            text,
            (padding, y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def _draw_local_candidate(
    frame: np.ndarray,
    candidate: Dict[str, Any],
    index: int,
) -> None:
    height, width = frame.shape[:2]
    box = _normalize_bbox(candidate.get("bbox"), width, height)
    if box is None:
        return

    color = (0, 180, 255) if candidate.get("accepted", False) else (255, 0, 255)
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    _draw_label(frame, _box_label("local", index), x1, y1, color)


def _draw_track_box(
    frame: np.ndarray,
    bbox: Optional[Sequence[Any]],
    track_judge: Dict[str, Any],
    color: Color,
) -> None:
    height, width = frame.shape[:2]
    box = _normalize_bbox(bbox, width, height)
    if box is None:
        return

    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    _draw_label(frame, _box_label("track", 0), x1, y1, color)


def draw_result(frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    output = frame.copy()

    for index, det in enumerate(result.get("detections", []) or []):
        det_id = det.get("id", index)
        label = _box_label("detect", det_id)
        _draw_box(output, det.get("bbox"), label, (255, 160, 0))

    local_candidates = result.get("local_recovery_candidates", []) or []
    for index, candidate in _visible_local_candidates(local_candidates):
        _draw_local_candidate(output, candidate, index)

    track_result = result.get("track_result")
    if track_result and track_result.get("success", False):
        track_judge = result.get("track_judge") or {}
        _draw_track_box(output, track_result.get("bbox"), track_judge, (0, 255, 0))

    re_detect_result = result.get("re_detect_result")
    if re_detect_result:
        _draw_box(
            output,
            re_detect_result.get("bbox"),
            _box_label("redetect", 0),
            (0, 180, 255),
        )

    track_verify = result.get("track_verify") or {}
    # 仅在真正纠偏时画黄框，避免「确认命中」造成黄绿闪烁
    if track_verify.get("corrected") and track_verify.get("bbox") is not None:
        _draw_box(
            output,
            track_verify.get("bbox"),
            _box_label("verify", 0),
            (0, 255, 255),
        )

    _draw_debug_panel(output, _debug_panel_lines(result))
    return output


def run_and_save_video(runner: Any, output_path: Path, print_results: bool = True) -> Tuple[Path, int]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(runner, "reset_runtime_state"):
        runner.reset_runtime_state()
    else:
        runner.switch_to_track = False
        runner.detectntracker.reset()

    writer = None
    frame_count = 0

    try:
        for frame_index, frame in runner.streamer:
            if hasattr(runner, "step"):
                result = runner.step(frame)
            else:
                if runner.switch_to_track:
                    target_bbox = runner.cur_track_bbox["bbox"] if runner.cur_track_bbox else None
                    result = runner.detectntracker.track_target(frame, target_bbox=target_bbox)
                    runner.switch_to_track = False
                else:
                    result = runner.detectntracker.process_frame(frame)
                    runner.cur_track_bbox = runner.track_judge(result["detections"])

                    if runner.detectntracker.status == "detect" and runner.cur_track_bbox:
                        runner.switch_to_track = True

            if writer is None:
                height, width = frame.shape[:2]
                fps = float(getattr(runner.streamer, "fps", 0) or 25.0)
                if fps <= 0:
                    fps = 25.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError(f"cannot open video writer: {output_path}")

            writer.write(draw_result(frame, result))
            frame_count += 1

            if print_results:
                print(result)
    finally:
        if writer is not None:
            writer.release()
        runner.streamer.release()

    if frame_count == 0:
        raise RuntimeError("no frame was processed")

    return output_path, frame_count


def load_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("config file must contain a yaml mapping")

    return config


def _section(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    value = config.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a yaml mapping")
    return value


def _merged_section(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    """主控段覆盖 advanced 同名段：常调参数在顶层，少调参数放 advanced。"""
    advanced = _section(config, "advanced")
    base = dict(_section(advanced, name))
    base.update(_section(config, name))
    return base


def _first_present(section: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in section and section[key] is not None:
            return section[key]
    return default


def _as_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"{field_name} must be a boolean")


def _parse_imgsz(value: Any):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError("detect.imgsz must be an integer or [height, width]")
        parsed = [int(item) for item in value]
        if any(item <= 0 for item in parsed):
            raise ValueError("detect.imgsz values must be positive")
        return parsed
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("detect.imgsz must be positive")
    return parsed


def _resolve_path(config_path: Path, value: str, field_name: str) -> Path:
    if not value:
        raise ValueError(f"{field_name} is empty")

    path = Path(value)
    if not path.is_absolute():
        path = config_path.parent / path
    return path


def _resolve_source(config_path: Path, value: str, field_name: str):
    if not value:
        raise ValueError(f"{field_name} is empty")
    if is_stream_source(value):
        return value
    return _resolve_path(config_path, value, field_name)


def _resolve_optional_path(config_path: Path, value: str) -> Optional[Path]:
    if not value:
        return None

    path = Path(value)
    if not path.is_absolute():
        path = config_path.parent / path
    return path


def _default_output_path(output_dir: Path, video_path, start_mode: str) -> Path:
    if is_stream_source(str(video_path)):
        stem = "stream"
    else:
        stem = Path(video_path).stem

    if start_mode == "bbox":
        stem = f"{stem}_boxx"
    return output_dir / f"{stem}.mp4"


def _optional_bbox_xywh(value: Any) -> Optional[list]:
    if value in (None, ""):
        return None
    if isinstance(value, list) and len(value) == 0:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("start.bbox_xywh must be a list like [x, y, w, h]")
    return [float(item) for item in value]


def _is_nanotrack_repo(path: Path) -> bool:
    return (path / "nanotrack" / "core" / "config.py").is_file()


def _find_nanotrack_repo(*paths: Path) -> Optional[Path]:
    for path in paths:
        for parent in [path] + list(path.parents):
            if _is_nanotrack_repo(parent):
                return parent

    if importlib.util.find_spec("nanotrack") is not None:
        return None

    work_root = Path("C:/work")
    if not work_root.exists():
        return None

    for root, dirs, _ in os.walk(work_root):
        if "nanotrack" not in dirs:
            continue
        candidate = Path(root)
        if _is_nanotrack_repo(candidate):
            return candidate

    return None


def read_runtime_config(config_path: str) -> Dict[str, Any]:
    config_file = Path(config_path).resolve()
    config = load_config(str(config_file))

    paths = _section(config, "paths")
    detect = _merged_section(config, "detect")
    target_selection = _merged_section(config, "target_selection")
    track = _merged_section(config, "track")
    track_verify = _merged_section(config, "track_verify")
    lost_recovery = _merged_section(config, "lost_recovery")
    state_guard = _merged_section(config, "state_guard")
    start = _section(config, "start")
    output = _section(config, "output")

    classes = detect.get("classes", None)
    if classes is not None:
        if isinstance(classes, list):
            classes = [int(cls) for cls in classes]
        else:
            classes = [int(classes)]

    search_range = int(
        _first_present(lost_recovery, "search_range", "redect_range", default=320)
    )
    verify_search_range = int(
        _first_present(
            track_verify,
            "search_range",
            default=search_range,
        )
    )

    runtime_config = {
        "video_path": _resolve_source(config_file, paths.get("video_path", ""), "paths.video_path"),
        "detect_weights": _resolve_path(config_file, paths.get("detect_weights", ""), "paths.detect_weights"),
        "track_config": _resolve_path(config_file, paths.get("track_config", ""), "paths.track_config"),
        "track_weights": _resolve_path(config_file, paths.get("track_weights", ""), "paths.track_weights"),
        "conf_threshold": float(detect.get("conf_threshold", 0.5)),
        "iou_threshold": float(detect.get("iou_threshold", 0.45)),
        "imgsz": _parse_imgsz(detect.get("imgsz")),
        "device": detect.get("device", None),
        "classes": classes,
        "max_det": int(detect["max_det"]) if detect.get("max_det", None) is not None else None,
        "verbose": bool(detect.get("verbose", False)),
        "track_params": {
            "track_history_size": int(
                _first_present(track, "history_size", "track_history_size", default=10)
            ),
            "kalman_history_size": int(track.get("kalman_history_size", 3)),
            "track_score_threshold": float(
                _first_present(track, "score_threshold", "track_score_threshold", default=0.8)
            ),
            "template_weight": float(track.get("template_weight", 0.4)),
            "scale_weight": float(track.get("scale_weight", 0.3)),
            "kalman_weight": float(track.get("kalman_weight", 0.3)),
            "kalman_score_threshold": float(track.get("kalman_score_threshold", 0.0)),
            "tracker_conf_threshold": float(track.get("tracker_conf_threshold", 0.35)),
            "min_scale_similarity": float(track.get("min_scale_similarity", 0.45)),
            "min_center_score": float(track.get("min_center_score", 0.25)),
            "redect_range": search_range,
            "max_lost_count": int(lost_recovery.get("max_lost_count", 3)),
            "max_local_redetect_frames": int(
                _first_present(
                    lost_recovery,
                    "max_frames",
                    "max_local_redetect_frames",
                    default=5,
                )
            ),
            "redetect_scale_weight": float(lost_recovery.get("scale_weight", 0.5)),
            "redetect_kalman_weight": float(lost_recovery.get("kalman_weight", 0.5)),
            "redetect_min_consistency_score": float(
                lost_recovery.get("min_consistency_score", 0.5)
            ),
            "redetect_min_center_score": float(
                lost_recovery.get("min_center_score", 0.5)
            ),
            "local_detect_conf_threshold": float(
                _first_present(
                    lost_recovery,
                    "conf_threshold",
                    "detect_conf_threshold",
                    default=0.05,
                )
            ),
            "recovery_accept_conf": float(
                lost_recovery.get("accept_conf", 0.25)
            ),
            "recovery_high_conf": float(
                lost_recovery.get("high_conf", 0.45)
            ),
            "verify_enabled": _as_bool(
                track_verify.get("enabled", True), "track_verify.enabled"
            ),
            "verify_interval": int(track_verify.get("interval", 15)),
            "verify_small_interval": int(track_verify.get("small_interval", 10)),
            "verify_small_max_side": float(
                _first_present(
                    track_verify,
                    "small_max_side",
                    default=target_selection.get("object_size", 24),
                )
            ),
            "verify_miss_frames": int(track_verify.get("miss_frames", 5)),
            "verify_conf_threshold": float(
                track_verify.get("conf_threshold", detect.get("conf_threshold", 0.25))
            ),
            "verify_search_range": verify_search_range,
            "verify_min_center_score": float(track_verify.get("min_center_score", 0.35)),
            "verify_correct_on_hit": _as_bool(
                track_verify.get("correct_on_hit", True), "track_verify.correct_on_hit"
            ),
            "verify_correct_iou": float(track_verify.get("correct_iou", 0.3)),
            "verify_correct_min_conf": float(
                track_verify.get(
                    "correct_min_conf",
                    track_verify.get("conf_threshold", detect.get("conf_threshold", 0.25)),
                )
            ),
            "verify_correct_min_iou": float(
                track_verify.get("correct_min_iou", 0.02)
            ),
            "verify_clear_min_iou": float(
                track_verify.get(
                    "clear_min_iou",
                    max(0.05, float(track_verify.get("correct_min_iou", 0.02))),
                )
            ),
            "verify_loose_conf_threshold": float(
                track_verify.get(
                    "loose_conf_threshold",
                    min(
                        0.1,
                        float(
                            track_verify.get(
                                "conf_threshold",
                                detect.get("conf_threshold", 0.25),
                            )
                        ),
                    ),
                )
            ),
            "verify_fast_interval": int(track_verify.get("fast_interval", 10)),
            "verify_fast_small_interval": int(
                track_verify.get("fast_small_interval", 8)
            ),
            "verify_search_range_max": int(
                track_verify.get("search_range_max", 960)
            ),
            "recovery_search_range_max": int(
                lost_recovery.get("search_range_max", 1280)
            ),
            "recovery_range_step": int(lost_recovery.get("range_step", 160)),
        },
        "dettrack_rules": {
            "center": target_selection.get("center", [960, 540]),
            "detect_conf": float(target_selection.get("detect_conf", 0.8)),
            "confirm_frames": int(target_selection.get("confirm_frames", 1)),
            "confirm_window": int(
                target_selection.get(
                    "confirm_window",
                    target_selection.get("confirm_frames", 1),
                )
            ),
            "confirm_iou": float(target_selection.get("confirm_iou", 0.2)),
            "object_size": float(target_selection.get("object_size", 24)),
        },
        "lost_recovery": {
            "redect_range": search_range,
            "search_range": search_range,
            "max_lost_count": int(lost_recovery.get("max_lost_count", 3)),
            "max_local_redetect_frames": int(
                _first_present(
                    lost_recovery,
                    "max_frames",
                    "max_local_redetect_frames",
                    default=5,
                )
            ),
            "scale_weight": float(lost_recovery.get("scale_weight", 0.5)),
            "kalman_weight": float(lost_recovery.get("kalman_weight", 0.5)),
            "min_consistency_score": float(lost_recovery.get("min_consistency_score", 0.5)),
            "min_center_score": float(lost_recovery.get("min_center_score", 0.5)),
            "detect_conf_threshold": float(
                _first_present(
                    lost_recovery,
                    "conf_threshold",
                    "detect_conf_threshold",
                    default=0.05,
                )
            ),
            "search_range_max": int(lost_recovery.get("search_range_max", 1280)),
            "range_step": int(lost_recovery.get("range_step", 160)),
            "accept_conf": float(lost_recovery.get("accept_conf", 0.25)),
            "high_conf": float(lost_recovery.get("high_conf", 0.45)),
        },
        "track_verify": {
            "enabled": _as_bool(track_verify.get("enabled", True), "track_verify.enabled"),
            "interval": int(track_verify.get("interval", 15)),
            "small_interval": int(track_verify.get("small_interval", 10)),
            "small_max_side": float(
                _first_present(
                    track_verify,
                    "small_max_side",
                    default=target_selection.get("object_size", 24),
                )
            ),
            "miss_frames": int(track_verify.get("miss_frames", 5)),
            "conf_threshold": float(
                track_verify.get("conf_threshold", detect.get("conf_threshold", 0.25))
            ),
            "search_range": verify_search_range,
            "search_range_max": int(track_verify.get("search_range_max", 960)),
            "fast_interval": int(track_verify.get("fast_interval", 10)),
            "fast_small_interval": int(track_verify.get("fast_small_interval", 8)),
            "min_center_score": float(track_verify.get("min_center_score", 0.35)),
            "correct_on_hit": _as_bool(
                track_verify.get("correct_on_hit", True), "track_verify.correct_on_hit"
            ),
            "correct_iou": float(track_verify.get("correct_iou", 0.3)),
            "correct_min_conf": float(
                track_verify.get(
                    "correct_min_conf",
                    track_verify.get("conf_threshold", detect.get("conf_threshold", 0.25)),
                )
            ),
            "correct_min_iou": float(track_verify.get("correct_min_iou", 0.02)),
            "clear_min_iou": float(
                track_verify.get(
                    "clear_min_iou",
                    max(0.05, float(track_verify.get("correct_min_iou", 0.02))),
                )
            ),
            "loose_conf_threshold": float(
                track_verify.get(
                    "loose_conf_threshold",
                    min(
                        0.1,
                        float(
                            track_verify.get(
                                "conf_threshold",
                                detect.get("conf_threshold", 0.25),
                            )
                        ),
                    ),
                )
            ),
        },
        "state_guard": {
            "enabled": _as_bool(state_guard.get("enabled", True), "state_guard.enabled"),
            "edge_exit_max_frames": int(state_guard.get("edge_exit_max_frames", 5)),
            "edge_margin": float(state_guard.get("edge_margin", 2)),
            "min_visible_ratio": float(state_guard.get("min_visible_ratio", 0.6)),
            "abnormal_exit_max_frames": int(state_guard.get("abnormal_exit_max_frames", 3)),
            "max_aspect_ratio": float(state_guard.get("max_aspect_ratio", 6.0)),
            "max_area_change_ratio": float(state_guard.get("max_area_change_ratio", 3.0)),
            "min_box_area": float(state_guard.get("min_box_area", 16.0)),
        },
        "start_mode": str(start.get("mode", "auto")),
        "initial_bbox_xywh": _optional_bbox_xywh(start.get("bbox_xywh", None)),
        "save_video": _as_bool(output.get("save_video", True), "output.save_video"),
        "output_dir": _resolve_path(config_file, output.get("output_dir", "../outputs"), "output.output_dir"),
        "output_path_is_auto": not bool(output.get("output_path", "")),
    }
    if runtime_config["start_mode"] not in ("auto", "bbox"):
        raise ValueError("start.mode must be auto or bbox")
    runtime_config["initial_bbox_xyxy"] = (
        xywh_to_xyxy(runtime_config["initial_bbox_xywh"])
        if runtime_config["initial_bbox_xywh"] is not None
        else None
    )
    if runtime_config["output_path_is_auto"]:
        runtime_config["output_path"] = _default_output_path(
            runtime_config["output_dir"],
            runtime_config["video_path"],
            runtime_config["start_mode"],
        )
    else:
        runtime_config["output_path"] = _resolve_path(config_file, output.get("output_path", ""), "output.output_path")
    runtime_config["track_repo"] = _resolve_optional_path(config_file, paths.get("track_repo", ""))
    if runtime_config["track_repo"] is None:
        runtime_config["track_repo"] = _find_nanotrack_repo(
            runtime_config["track_config"],
            runtime_config["track_weights"],
            config_file,
        )

    center = runtime_config["dettrack_rules"]["center"]
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError("dettrack_rules.center must be a list like [960, 540]")

    return runtime_config


def apply_cli_overrides(
    runtime_config: Dict[str, Any],
    bbox_xywh: Optional[list] = None,
    start_mode: Optional[str] = None,
) -> Dict[str, Any]:
    if start_mode is not None:
        runtime_config["start_mode"] = start_mode
    if bbox_xywh is not None:
        runtime_config["start_mode"] = "bbox"
        runtime_config["initial_bbox_xywh"] = [float(value) for value in bbox_xywh]
        runtime_config["initial_bbox_xyxy"] = xywh_to_xyxy(runtime_config["initial_bbox_xywh"])
    if runtime_config["start_mode"] not in ("auto", "bbox"):
        raise ValueError("start.mode must be auto or bbox")
    if runtime_config.get("output_path_is_auto", False):
        runtime_config["output_path"] = _default_output_path(
            runtime_config["output_dir"],
            runtime_config["video_path"],
            runtime_config["start_mode"],
        )
    return runtime_config


def check_config(config_path: str, bbox_xywh: Optional[list] = None, start_mode: Optional[str] = None) -> bool:
    runtime_config = apply_cli_overrides(
        read_runtime_config(config_path),
        bbox_xywh=bbox_xywh,
        start_mode=start_mode,
    )
    ok = True

    video_path = runtime_config["video_path"]
    if is_stream_source(str(video_path)):
        print(f"video_path: {video_path} STREAM")
    else:
        exists = video_path.exists()
        print(f"video_path: {video_path} {'OK' if exists else 'MISSING'}")
        ok = ok and exists

    for key in ("detect_weights", "track_config", "track_weights"):
        path = runtime_config[key]
        exists = path.exists()
        print(f"{key}: {path} {'OK' if exists else 'MISSING'}")
        ok = ok and exists

    track_repo = runtime_config["track_repo"]
    if track_repo is None:
        importable = importlib.util.find_spec("nanotrack") is not None
        print(f"track_repo: {'installed package OK' if importable else 'MISSING'}")
        ok = ok and importable
    else:
        exists = track_repo.exists()
        print(f"track_repo(auto): {track_repo} {'OK' if exists else 'MISSING'}")
        ok = ok and exists

    print(f"conf_threshold: {runtime_config['conf_threshold']}")
    print(f"iou_threshold: {runtime_config['iou_threshold']}")
    print(f"imgsz: {runtime_config['imgsz']}")
    print(f"device: {runtime_config['device']}")
    print(f"classes: {runtime_config['classes']}")
    print(f"max_det: {runtime_config['max_det']}")
    print(f"verbose: {runtime_config['verbose']}")
    print(f"track_params: {runtime_config['track_params']}")
    print(f"target_selection: {runtime_config['dettrack_rules']}")
    print(f"track_verify: {runtime_config['track_verify']}")
    print(f"lost_recovery: {runtime_config['lost_recovery']}")
    print(f"state_guard: {runtime_config['state_guard']}")
    print(f"start_mode: {runtime_config['start_mode']}")
    print(f"initial_bbox_xywh: {runtime_config['initial_bbox_xywh']}")
    if runtime_config["start_mode"] == "bbox" and runtime_config["initial_bbox_xyxy"] is None:
        print("initial_bbox_xywh: MISSING for bbox mode")
        ok = False
    print(f"save_video: {runtime_config['save_video']}")
    print(f"output_path: {runtime_config['output_path']}")
    return ok


def build_runner(config_path: str, runtime_config: Optional[Dict[str, Any]] = None) -> ObjectDetTracker:
    if runtime_config is None:
        runtime_config = read_runtime_config(config_path)
    if runtime_config["start_mode"] == "bbox" and runtime_config["initial_bbox_xyxy"] is None:
        raise ValueError("start.mode is bbox, but start.bbox_xywh or --bbox was not provided")
    video_path = runtime_config["video_path"]
    if not is_stream_source(str(video_path)) and not video_path.exists():
        raise FileNotFoundError(f"video_path not found: {video_path}")

    for key in ("detect_weights", "track_config", "track_weights"):
        path = runtime_config[key]
        if not path.exists():
            raise FileNotFoundError(f"{key} not found: {path}")
    if runtime_config["track_repo"] is not None and not runtime_config["track_repo"].exists():
        raise FileNotFoundError(f"track_repo not found: {runtime_config['track_repo']}")

    streamer = VideoFileStreamer(str(runtime_config["video_path"]))
    detector = DetectModel(
        str(runtime_config["detect_weights"]),
        conf_threshold=runtime_config["conf_threshold"],
        iou_threshold=runtime_config["iou_threshold"],
        imgsz=runtime_config["imgsz"],
        device=runtime_config["device"],
        classes=runtime_config["classes"],
        max_det=runtime_config["max_det"],
        verbose=runtime_config["verbose"],
    )
    tracker = TrackModel(
        str(runtime_config["track_weights"]),
        config_path=str(runtime_config["track_config"]),
        repo_path=str(runtime_config["track_repo"]) if runtime_config["track_repo"] is not None else None,
    )
    detectntracker = DetectNTracker(detector, tracker, track_params=runtime_config["track_params"])

    return GuardedObjectDetTracker(
        streamer,
        detectntracker,
        dettrack_rules=runtime_config["dettrack_rules"],
        guard_params=runtime_config["state_guard"],
        start_mode=runtime_config["start_mode"],
        initial_bbox_xyxy=runtime_config["initial_bbox_xyxy"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DetectNTrack from yaml config.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to yaml config file.")
    parser.add_argument("--check", action="store_true", help="Only check config and file paths.")
    parser.add_argument("--start-mode", choices=("auto", "bbox"), default=None, help="auto uses YOLO first; bbox uses initial box first.")
    parser.add_argument("--bbox", nargs=4, type=float, metavar=("X", "Y", "W", "H"), help="Initial bbox for bbox mode, format: x y w h.")
    args = parser.parse_args()

    if args.check:
        return 0 if check_config(args.config, bbox_xywh=args.bbox, start_mode=args.start_mode) else 1

    runtime_config = apply_cli_overrides(
        read_runtime_config(args.config),
        bbox_xywh=args.bbox,
        start_mode=args.start_mode,
    )
    runner = build_runner(args.config, runtime_config=runtime_config)
    if runtime_config["save_video"]:
        output_path, frame_count = run_and_save_video(runner, runtime_config["output_path"])
        print(f"saved_video: {output_path} frames={frame_count}")
    else:
        runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
