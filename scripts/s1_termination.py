"""Termination breakdown from S1's saved traces (CPU, no model). Writes results/qr-topic-b-s1/termination.json."""
import json, statistics, sys

R = sys.argv[1] if len(sys.argv) > 1 else "results/qr-topic-b-s1"


def load(name):
    return {r["unique_id"]: r for r in map(json.loads, open(f"{R}/e1_results/{name}.jsonl"))}


fp, st, forced, rot = (load(n) for n in ("A_fp16_generations", "A_start_generations", "A_start_forced",
                                         "A_rot_gptq_generations"))
out = {}
for name, d in (("fp16", fp), ("start", st), ("rot_gptq", rot)):
    out[name] = {}
    for reason in sorted({r["finish_reason"] for r in d.values()}):
        rows = [r for r in d.values() if r["finish_reason"] == reason]
        out[name][reason] = dict(n=len(rows), median_tokens=statistics.median(r["n_tokens"] for r in rows),
                                 accuracy=sum(bool(r["correct"]) for r in rows) / len(rows))
both = set(fp) & set(forced)
ok = [u for u in both if fp[u]["correct"]]
out["forced_start"] = dict(n=len(both), accuracy=sum(bool(forced[u]["correct"]) for u in both) / len(both),
                           where_fp16_right=sum(bool(forced[u]["correct"]) for u in ok) / len(ok), n_fp16_right=len(ok),
                           where_fp16_wrong=sum(bool(forced[u]["correct"]) for u in both - set(ok)) / (len(both) - len(ok)))
print(json.dumps(out, indent=1))
json.dump(out, open(f"{R}/termination.json", "w"), indent=1)
