"""Vertically stack three comparison videos (new -> old), scaled to same width."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def open_cap(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    return cap


def resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == width:
        return frame
    nh = max(1, int(round(h * (width / float(w)))))
    return cv2.resize(frame, (width, nh), interpolation=cv2.INTER_AREA)


def add_banner(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    banner_h = 36
    cv2.rectangle(out, (0, 0), (out.shape[1], banner_h), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", required=True, help="newest (v9.1)")
    parser.add_argument("--mid", required=True, help="old weights current pipeline")
    parser.add_argument("--bot", required=True, help="v1 no verify")
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--label-top", default="TOP: v9.1 + current (verify/recovery)")
    parser.add_argument("--label-mid", default="MID: v9_keep + current (verify/recovery)")
    parser.add_argument("--label-bot", default="BOT: v1 no-verify")
    args = parser.parse_args()

    paths = [Path(args.top), Path(args.mid), Path(args.bot)]
    labels = [args.label_top, args.label_mid, args.label_bot]
    caps = [open_cap(p) for p in paths]
    fps = float(caps[0].get(cv2.CAP_PROP_FPS) or 30.0) or 30.0
    n_frames = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT) or 0) for c in caps)
    if n_frames <= 0:
        raise RuntimeError("invalid frame counts")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    for i in range(n_frames):
        rows = []
        for cap, label in zip(caps, labels):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"read failed at frame {i} ({label})")
            frame = resize_to_width(frame, args.width)
            frame = add_banner(frame, label)
            rows.append(frame)
        stacked = np.vstack(rows)
        if writer is None:
            h, w = stacked.shape[:2]
            writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h),
            )
        writer.write(stacked)
        if (i + 1) % 500 == 0:
            print(f"stacked {i+1}/{n_frames}", flush=True)

    writer.release()
    for c in caps:
        c.release()
    print("DONE", out_path, "frames", n_frames, "size", f"{args.width}x{stacked.shape[0]}")


if __name__ == "__main__":
    main()
