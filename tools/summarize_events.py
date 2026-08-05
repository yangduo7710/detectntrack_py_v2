import csv
from pathlib import Path

def summarize(path: Path):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    print(f"=== {path.name}: status transitions ===")
    prev = None
    for r in rows:
        if prev is None or r["status"] != prev:
            print(
                f"frame {r['frame']:>5} -> {r['status']:<14} "
                f"T={r['T']} J={r['J']} verify_hit={r['verify_hit']} "
                f"trigger={r['trigger_recovery']}"
            )
            prev = r["status"]
    print(f"=== {path.name}: verify->recovery ===")
    for r in rows:
        if r["trigger_recovery"] == "True":
            print(f"frame {r['frame']} T={r['T']} J={r['J']} miss={r['verify_miss']}")
    print()

base = Path(__file__).resolve().parent / "outputs" / "mt11"
for name in (
    "mt11_visible_v9_v2_verify.events.csv",
    "mt11_ir_rgbt_v2_verify.events.csv",
):
    p = base / name
    if p.exists():
        summarize(p)
    else:
        print("missing", p)
