#!/usr/bin/env python3
"""FF-41 try 2 router-only pre-check (offline-safe). NOT RUN as part of the build.

Runs ONLY the group router (no identify call) on the fixed list of photo-rounds below, and
writes one row per photo-round: router id, status (ok/timeout/error/bad), latency_ms.

Safety:
  * Default mode is --dry-run: the network is blocked by offline_guard before the app imports,
    no key is read, and nothing is sent. It only checks that each photo file exists and matches
    its sha256, and prints the plan and the cost estimate.
  * --execute makes one router call per row. It refuses to start unless
    FINFINDR_ROUTER_PRECHECK_EXECUTE=1 is also set, and needs XAI_API_KEY in the environment.
    The key is never printed or written.
  * Holdout photos are not in this list and are never opened.

Pre-check stop rule (for QA to freeze): if the router misses the needed id on 3 or more of the
7 gain rounds, or picks cornet_trumpet on the idol (410629177 r2), fix the router wording
before the full run.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

PHOTOS = "/workspace/finfindr-qa/eval100/score-stage1-20261125-v2/photos"

# role: gain = one of the 7 try-1 gain rounds; info = new-group turtle gain; idol = sentinel flip;
# urchin = old-group worsen (Eucidaris -> Heliaster).
PRECHECK_ROWS = (
    {"row_key": "410628889_r1", "role": "gain", "needed_id": "squirrelfish",
     "photo": f"{PHOTOS}/v2__neoniphon-suborbitalis__obs410628889.jpg",
     "sha256": "13ce9b709a470678a7627aa45df91aae2a05dad319851713f165d4bbc2586546"},
    {"row_key": "410628898_r1", "role": "gain", "needed_id": "squirrelfish",
     "photo": f"{PHOTOS}/v2__neoniphon-suborbitalis__obs410628898.jpg",
     "sha256": "c35ecb53b1c0422fa17e6913ba7555a3400c85483ae26dd62a0104f22f133c01"},
    {"row_key": "410628898_r2", "role": "gain", "needed_id": "squirrelfish",
     "photo": f"{PHOTOS}/v2__neoniphon-suborbitalis__obs410628898.jpg",
     "sha256": "c35ecb53b1c0422fa17e6913ba7555a3400c85483ae26dd62a0104f22f133c01"},
    {"row_key": "411491414_r2", "role": "gain", "needed_id": "chiton",
     "photo": f"{PHOTOS}/v2__acanthochitona-exquisita__obs411491414.jpg",
     "sha256": "e8e473e76238d6a81cc4d59b87149fa241902e9f98d866b69868d7d126462225"},
    {"row_key": "413726713_r1", "role": "gain", "needed_id": "sea_slug",
     "photo": f"{PHOTOS}/v2__elysia-diomedea__obs413726713.jpg",
     "sha256": "9d91ba286ddbe6af85f8d9ecb46b1850f62f63ce54dfca5519eb246729a559fe"},
    {"row_key": "411280774_r2", "role": "gain", "needed_id": "nerite",
     "photo": f"{PHOTOS}/v2__nerita-scabricosta__obs411280774.jpg",
     "sha256": "ef5200c8ac83ee506b21fbe97174946a5ee5397728fee40a11d732d7652ae88d"},
    {"row_key": "413736459_r1", "role": "gain", "needed_id": "sea_star",
     "photo": f"{PHOTOS}/v2__asteropsis-carinifera__obs413736459.jpg",
     "sha256": "96f037608a1ea08038af415c27f01f72335fc8e52f601358544cd27ef017231d"},
    {"row_key": "412717126_r1", "role": "info_turtle", "needed_id": "sea_turtle",
     "photo": f"{PHOTOS}/v2__lepidochelys-olivacea__obs412717126.jpg",
     "sha256": "2c4cab6a77bbea0447f84904778af30edbf6db05f6c5a82eed60594b3a9ccb19"},
    {"row_key": "410629177_r2", "role": "idol_sentinel", "needed_id": "not cornet_trumpet",
     "photo": f"{PHOTOS}/v2__zanclus-cornutus__obs410629177.jpg",
     "sha256": "7212b509903fce1d5f0585cb2c58ce5c0ef1465e25bd7765b7f4eb381649aa88"},
    {"row_key": "411490256_r1", "role": "urchin_worsen", "needed_id": "urchin",
     "photo": f"{PHOTOS}/v2__eucidaris-thouarsii__obs411490256.jpg",
     "sha256": "9ae8caa2384227e2baabdf6ae0fbe7b226be55c14d729fdbbaa0acfbd76247df"},
)

# ESTIMATE from the design note (router cost unmeasured): $0.015-$0.040 per router call.
COST_LOW_PER_CALL = 0.015
COST_HIGH_PER_CALL = 0.040


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_photos(rows):
    problems = []
    for row in rows:
        path = row["photo"]
        if "holdout" in path.lower():
            problems.append(f"{row['row_key']}: holdout path refused")
        elif not os.path.isfile(path):
            problems.append(f"{row['row_key']}: photo missing")
        elif _sha256(path) != row["sha256"]:
            problems.append(f"{row['row_key']}: photo sha256 mismatch")
    return problems


def score(results):
    gain = [r for r in results if r["role"] == "gain"]
    gain_misses = [r["row_key"] for r in gain if r.get("router_id") != r["needed_id"]]
    idol_cornet = any(r["role"] == "idol_sentinel" and r.get("router_id") == "cornet_trumpet" for r in results)
    stop = len(gain_misses) >= 3 or idol_cornet
    return {
        "gain_rounds": len(gain),
        "gain_misses": gain_misses,
        "idol_routed_to_cornet_trumpet": idol_cornet,
        "stop_rule_triggered": stop,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--execute", action="store_true", help="make the router calls (also needs FINFINDR_ROUTER_PRECHECK_EXECUTE=1)")
    parser.add_argument("--out", default="", help="output CSV path for --execute results")
    args = parser.parse_args(argv)

    execute = bool(args.execute)
    if execute and os.environ.get("FINFINDR_ROUTER_PRECHECK_EXECUTE") != "1":
        print("refused: --execute also needs FINFINDR_ROUTER_PRECHECK_EXECUTE=1")
        return 2
    if not execute:
        import offline_guard
        offline_guard.install()
    os.environ["FINFINDR_PREFETCH"] = "0"

    rows = [dict(r) for r in PRECHECK_ROWS]
    problems = check_photos(rows)
    n = len(rows)
    plan = {
        "mode": "execute" if execute else "dry-run",
        "rows": n,
        "gain_rounds": sum(1 for r in rows if r["role"] == "gain"),
        "photo_checks_failed": problems,
        "router_calls_planned": n if execute else 0,
        "cost_estimate_usd": [round(n * COST_LOW_PER_CALL, 2), round(n * COST_HIGH_PER_CALL, 2)],
        "cost_label": "ESTIMATE (router cost unmeasured)",
    }
    if problems:
        print(json.dumps(plan, indent=2))
        return 3
    if not execute:
        for r in rows:
            print(f"{r['row_key']:<16} {r['role']:<14} needed={r['needed_id']:<18} photo_ok")
        print(json.dumps(plan, indent=2))
        return 0

    api_key = os.environ.get("XAI_API_KEY") or ""
    if not api_key:
        print("refused: XAI_API_KEY is not set")
        return 2
    import finfindr_server

    results = []
    for r in rows:
        with open(r["photo"], "rb") as handle:
            prepared = finfindr_server.prepare_image(handle.read())
        if not prepared:
            results.append(dict(r, router_id="unknown", status="error", latency_ms=None, reason="bad_photo"))
            continue
        finfindr_server.begin_request_stats()
        record = finfindr_server.run_group_router(prepared[0], api_key) or {}
        results.append(dict(
            r, router_id=record.get("id"), status=record.get("status"),
            latency_ms=record.get("latency_ms"), reason=record.get("reason", ""),
        ))
    summary = score(results)
    out = args.out or "router-precheck-results.csv"
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_key", "role", "needed_id", "router_id", "status", "latency_ms", "reason"])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in writer.fieldnames})
    print(json.dumps({"results_csv": out, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
