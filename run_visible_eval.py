"""Run visible tracking with event log (quiet)."""
import csv
import sys
from pathlib import Path

import cv2

from run_from_config import build_runner, draw_result, read_runtime_config


def main(config_path: str) -> None:
    cfg = read_runtime_config(config_path)
    runner = build_runner(config_path, runtime_config=cfg)
    out = Path(cfg["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".events.csv")
    if hasattr(runner, "reset_runtime_state"):
        runner.reset_runtime_state()

    writer = None
    n = 0
    events = []
    verify_hits = verify_miss = recoveries = corrections = confirms = 0

    for _, frame in runner.streamer:
        result = runner.step(frame)
        if writer is None:
            h, w = frame.shape[:2]
            fps = float(getattr(runner.streamer, "fps", 0) or 25.0) or 25.0
            writer = cv2.VideoWriter(
                str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
            )
        writer.write(draw_result(frame, result))
        n += 1

        tj = result.get("track_judge") or {}
        tv = result.get("track_verify")
        status = result.get("status")
        row = {
            "frame": n,
            "status": status,
            "J": tj.get("total_score"),
            "T": tj.get("template_score"),
            "S": tj.get("scale_score"),
            "K": tj.get("kalman_score"),
            "verify_hit": None,
            "verify_iou": None,
            "verify_corrected": None,
            "verify_miss": result.get("verify_miss_count"),
            "trigger_recovery": bool(result.get("verify_trigger_recovery")),
        }
        if tv:
            row["verify_hit"] = bool(tv.get("hit"))
            row["verify_iou"] = tv.get("iou")
            row["verify_corrected"] = bool(tv.get("corrected"))
            if tv.get("hit"):
                verify_hits += 1
                if tv.get("corrected"):
                    corrections += 1
                else:
                    confirms += 1
            else:
                verify_miss += 1
        if row["trigger_recovery"]:
            recoveries += 1

        prev = events[-1] if events else None
        keep = (
            prev is None
            or prev["status"] != status
            or tv is not None
            or row["trigger_recovery"]
            or (n % 30 == 0)
        )
        if keep:
            events.append(row)
        if n % 200 == 0:
            print(f"frame={n} status={status}", flush=True)

    writer.release()
    runner.streamer.release()
    with log_path.open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(events[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(events)

    print("DONE", out, "frames=", n)
    print(
        f"verify_hits={verify_hits} confirms={confirms} "
        f"corrections={corrections} miss_events={verify_miss} "
        f"verify_to_recovery={recoveries}"
    )
    print("events_log=", log_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "config/run_mt11_visible_v9.yaml")
