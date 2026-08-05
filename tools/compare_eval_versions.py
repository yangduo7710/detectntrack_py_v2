"""Compare visible-light eval event CSVs across versions."""
import csv
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent / "outputs" / "mt11"
LAST = 9030

FILES = [
    ("mt11_visible_v9_v2_verify.events.csv", "A_flicker_every_hit_correct"),
    ("mt11_visible_v9_v2_verify_v2.events.csv", "B_iou_gate_only"),
    ("mt11_visible_v9_v2_d05_t09.events.csv", "C_enter0.5_exit0.9"),
    ("mt11_visible_v9_v2_d05_t085.events.csv", "D_latest_0.85_miss5_loose"),
    ("mt11_visible_v9_v2_grey_roi.events.csv", "E_grey_verify_roi_grow"),
    ("mt11_visible_v9_v2_recovery_fix.events.csv", "F_recovery_conf_gate"),
    ("mt11_visible_v9_v2_recovery_fix2.events.csv", "G_v9keep_recovery_fix2"),
    ("mt11_visible_v91_recovery_fix2.events.csv", "H_v91_same_pipeline"),
    ("mt11_visible_v91_vcorrect_gate.events.csv", "I_v91_vcorrect_gate"),
    ("mt11_visible_v91_miss_stall.events.csv", "J_v91_miss_stall"),
    ("mt11_visible_v91_aligned_loose.events.csv", "K_v91_aligned_loose"),
]


def analyze(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    hits = sum(1 for r in rows if r.get("verify_hit") == "True")
    corr = sum(1 for r in rows if r.get("verify_corrected") == "True")
    conf = sum(
        1
        for r in rows
        if r.get("verify_hit") == "True" and r.get("verify_corrected") != "True"
    )
    miss_ev = sum(1 for r in rows if r.get("verify_hit") == "False")
    trig = sum(1 for r in rows if r.get("trigger_recovery") == "True")

    transitions = []
    prev = None
    for r in rows:
        st = r["status"]
        fr = int(r["frame"])
        if prev is None or st != prev:
            transitions.append((fr, st))
            prev = st

    segs = []
    for i, (fr, st) in enumerate(transitions):
        end = transitions[i + 1][0] - 1 if i + 1 < len(transitions) else LAST
        segs.append((st, fr, end, end - fr + 1))

    by = Counter()
    for st, _a, _b, n in segs:
        by[st] += n

    track_segs = [(a, b, n) for st, a, b, n in segs if st == "track"]
    longest = max((n for *_rest, n in track_segs), default=0)
    n_enter = len(track_segs)
    churn = sum(
        1
        for i in range(len(transitions) - 1)
        if transitions[i][1] == "track"
        and transitions[i + 1][1] in ("lost_recovery", "detect")
    )

    # top 3 longest track segments
    top = sorted(track_segs, key=lambda x: x[2], reverse=True)[:3]

    return {
        "verify_hits": hits,
        "confirms": conf,
        "corrections": corr,
        "miss_events": miss_ev,
        "verify_to_recovery": trig,
        "frames_detect": by.get("detect", 0),
        "frames_track": by.get("track", 0),
        "frames_lost": by.get("lost_recovery", 0),
        "track_pct": 100.0 * by.get("track", 0) / LAST,
        "longest_track": longest,
        "track_entries": n_enter,
        "track_exits": churn,
        "top_tracks": top,
    }


def main() -> None:
    print(
        f"{'ver':<28} {'track%':>7} {'long':>6} {'enter':>6} {'exit':>6} "
        f"{'corr':>5} {'conf':>5} {'Vrec':>5} {'miss':>5}"
    )
    for name, label in FILES:
        path = BASE / name
        if not path.exists():
            print(f"{label:<28} MISSING {name}")
            continue
        a = analyze(path)
        print(
            f"{label:<28} {a['track_pct']:6.1f}% {a['longest_track']:6d} "
            f"{a['track_entries']:6d} {a['track_exits']:6d} "
            f"{a['corrections']:5d} {a['confirms']:5d} "
            f"{a['verify_to_recovery']:5d} {a['miss_events']:5d}"
        )
        print(
            f"  dwell detect/track/lost={a['frames_detect']}/"
            f"{a['frames_track']}/{a['frames_lost']}"
        )
        tops = ", ".join(f"{a}-{b}({n})" for a, b, n in a["top_tracks"])
        print(f"  longest tracks: {tops}")


if __name__ == "__main__":
    main()
