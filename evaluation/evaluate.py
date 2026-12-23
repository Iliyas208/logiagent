"""Run the intake agent on the evaluation set.  python evaluate.py rules|llm   -> results_<mode>.json

Only model answers are counted in "llm" mode: if the service was busy and the agent fell back to rules, the request is repeated.
"""
import json, os, sys, time
from datetime import date
from pathlib import Path
from types import SimpleNamespace as N

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
MODE = sys.argv[1]
if MODE == "rules":
    os.environ["AGENT_MODE"] = "rules"
from app.agents import intake  # noqa: E402
from dataset import FIELDS, REQUESTS  # noqa: E402

TODAY = date(2026, 12, 23)
CARRIERS = [N(name="A", rate_k=1.0, reliability=.94), N(name="B", rate_k=.95, reliability=.81), N(name="C", rate_k=1.08, reliability=.96)]


def ok(field, truth, got):
    if truth is None or got is None:
        return truth is None and got is None
    if field == "weight_t":
        return abs(truth - got) < 0.01
    return truth.lower() in got.lower() if field == "address" else truth == got


out_path = HERE / f"results_{MODE}.json"
rows = []
for q in REQUESTS:
    for attempt in range(8):
        t = time.perf_counter()
        r = intake.process(q["text"], CARRIERS, TODAY)
        sec = time.perf_counter() - t
        if MODE == "rules" or r["mode"].startswith("llm:"):
            break
        time.sleep(20)
    got = {k: r["fields"][k] for k in FIELDS}
    if r["vehicle_guess"]:  # chosen by the server from the weight, not extracted from the text
        got["vehicle"] = None
    rows.append({"id": q["id"], "group": q["group"], "mode": r["mode"], "attempts": attempt + 1, "seconds": round(sec, 3), "got": got,
                 "correct": {k: ok(k, q["truth"][k], got[k]) for k in FIELDS}, "confidence": r["confidence"], "status": r["status"], "reason": r["reason"]})
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    if MODE != "rules":
        time.sleep(6)
print("done", len(rows))
