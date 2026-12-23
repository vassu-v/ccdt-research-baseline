"""Read pulled S1 outputs (complete or partial) and print the verdict of topic/S1_DECISIONS.md.

  python scripts/s1_report.py results/qr-topic-b-s1 [--out DIR]

The folder is the Kaggle output folder (holding e1_results/) or e1_results/ itself. Writes
s1_report.txt and s1_report.json into --out (default: the folder given). Only reads JSON,
JSON lines and logs; nothing from the folder is executed.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))   # for python -I
from e1_lib import paired_bootstrap, per_problem_acc, summarize  # noqa: E402

ARMS = ["A_fp16", "A_start", "A_onq", "A_rot_gptq", "A_refit", "A_swap_scales", "A_swap_codes"]
GATE_ARMS = ("A_start", "A_onq")
EPS = 1e-9
TOKS = re.compile(r"step (\d+): (\d+)/(\d+) done, (\d+) tok/s")


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):                # missing or half-written
        return None


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows


def find_results(folder):
    for d in (os.path.join(folder, "e1_results"), folder):
        if os.path.exists(os.path.join(d, "run_config_s1.json")) or any(
                os.path.exists(os.path.join(d, a + s)) for a in ARMS for s in (".json", "_generations.jsonl")):
            return d
    raise SystemExit(f"no S1 outputs found under {folder}")


def read_log(path):
    """tok/s of each generation pass (the step counter restarts), and whether a traceback was logged."""
    if not os.path.exists(path):
        return dict(log=False)
    with open(path, errors="replace") as f:
        text = f.read()
    passes, last_step = [], None
    for m in TOKS.finditer(text):
        step, done, total, rate = map(int, m.groups())
        if last_step is None or step <= last_step:
            passes.append(None)
        passes[-1] = dict(step=step, done=done, total=total, tok_s=rate)
        last_step = step
    return dict(log=True, passes=passes, traceback="Traceback (most recent call last)" in text)


def load(folder):
    d = find_results(folder)
    run = read_json(os.path.join(d, "run_config_s1.json")) or {}
    cfg = run.get("cfg", {})
    jsons = {a: read_json(os.path.join(d, a + ".json")) for a in ARMS}
    fp = cfg.get("fingerprint")
    if fp is None:
        seen = collections.Counter(j.get("fingerprint") for j in jsons.values() if j)
        fp = seen.most_common(1)[0][0] if seen else None
    ev = read_json(os.path.join(d, "data", "eval.json"))
    math_n = len(ev) if ev else cfg.get("math_n")
    swap_n = cfg.get("swap_n", 100)
    arms = {}
    for a in ARMS:
        j = jsons[a]
        stale = bool(j) and j.get("fingerprint") != fp
        if stale:
            j = None
        rows = read_jsonl(os.path.join(d, a + "_generations.jsonl"))
        file_fp = fp if fp is not None else (rows[-1].get("fp") if rows else None)
        recs = list({r["unique_id"]: r for r in rows if r.get("fp") == file_fp}.values())
        forced = {r["unique_id"]: r for r in read_jsonl(os.path.join(d, a + "_forced.jsonl")) if r.get("fp") == file_fp}
        expected = math_n if not a.startswith("A_swap") or math_n is None else min(swap_n, math_n)
        info = dict(finished=bool(j), stale_result=stale, expected=expected,
                    log=read_log(os.path.join(d, "logs", a + ".log")))
        if j:
            info.update(math=j["math"], per_problem=j["per_problem_math"], n=j["math"]["n"],
                        forced=j.get("forced"), build=j.get("build"))
            if j.get("gen_seconds"):
                info["json_tok_s"] = j["gen_tokens"] / j["gen_seconds"]
        elif recs:
            info.update(math=summarize(recs), per_problem=per_problem_acc(recs), n=len(recs))
        else:
            info["n"] = 0
        if recs:
            info["finish_reasons"] = dict(collections.Counter(r["finish_reason"] for r in recs))
        if a == "A_start":
            info["generations_complete"] = bool(expected) and len(recs) >= expected
            info["forced_rows"] = len(forced)
            info["unterminated"] = sum(not r["terminated"] for r in recs)
        arms[a] = info
    return d, fp, math_n, arms, read_json(os.path.join(d, "decision.json"))


def decide(arms, math_n):
    """(gap dict or None, list of verdict lines). Thresholds are those of topic/S1_DECISIONS.md."""
    missing = [a for a in GATE_ARMS if not arms[a]["finished"]]
    if missing:
        return None, [f"Gate arms unfinished ({', '.join(missing)}): Resume S1. Nothing else."]
    base, top = arms["A_start"], arms["A_onq"]
    gap = paired_bootstrap(base["per_problem"], top["per_problem"])
    g = gap["mean_diff"]
    out = []
    if g >= 0.30 - EPS:
        band = "ge30"
        out.append(f"OnQ - start = {pts(g)} (>= 30): swap diagnostic (kaggle/topic-b-s2-swap.json), "
                   "then distillation smoke and resume smoke.")
    elif g >= 0.15 - EPS:
        band = "15to30"
        out.append(f"OnQ - start = {pts(g)} (15 to 30): same next steps, but use 500 problems before any training "
                   "claim (needs a config change first).")
    else:
        band = "lt15"
        out.append(f"OnQ - start = {pts(g)} (< 15): no GPU. Compare our protocol with OnQ's (top-p 1.0, top-k 20, "
                   "32k cap) and the loaded weights.")
    lo, hi = gap["ci95"]
    cut = [t for t in (0.15, 0.30) if lo < t - EPS <= hi]
    if cut:
        out.append(f"Note: the 95% CI [{pts(lo)}, {pts(hi)}] spans the {' and '.join(str(int(t * 100)) for t in cut)}"
                   "-point threshold; the rule is applied to the point estimate.")
    if gap["n"] != math_n or gap["n"] < 200:
        out.append(f"Warning: the gap is over {gap['n']} shared problems (run size {math_n}; planned 200).")
    forced = base.get("forced")
    if forced is None:
        out.append("Forced answer: not available.")
    else:
        gain = forced["accuracy"] - base["math"]["accuracy"]
        half = g > 0 and gain >= 0.5 * g - EPS
        head = f"Forced answer: start {pct(base['math']['accuracy'])} -> {pct(forced['accuracy'])} ({pts(gain)})"
        if half:
            out.append(head + " closes half the gap or more: report termination as the main story; keep the swap, "
                       "hold training." + (" This overrides the distillation step above." if band != "lt15" else ""))
        else:
            out.append(head + (" closes less than half the gap." if g > 0 else "; there is no positive gap."))
    rot = arms["A_rot_gptq"]
    if not rot["finished"]:
        out.append("Rotation: arm unfinished, no decision (resume S1 to get it).")
    else:
        v = paired_bootstrap(base["per_problem"], rot["per_problem"])["mean_diff"]
        what = ("keep the rotated-start claim for a later stage" if v >= -0.05 - EPS else
                "drop the rotated start" if v < -0.15 - EPS else
                "between the two rows: keep only as a secondary arm (method_redteam_and_e2_plan.md)")
        out.append(f"Rotation - start = {pts(v)}: {what}.")
    return gap, out


def pct(x):
    return f"{100 * x:.1f}%"


def pts(x):
    return f"{100 * x:+.1f} points"


def diff_line(label, d):
    return f"  {label:32s}{pts(d['mean_diff']):>14s}  95% CI [{pts(d['ci95'][0])}, {pts(d['ci95'][1])}]  n={d['n']}"


def report(folder):
    d, fp, math_n, arms, decision = load(folder)
    lines = [f"S1 report for {d} (fingerprint {fp}, {math_n} problems)", ""]
    gap, verdict = decide(arms, math_n)
    lines += ["VERDICT"] + ["  " + v for v in verdict] + ["", "ARMS"]
    lines.append(f"  {'arm':15s}{'status':12s}{'done':>9s}{'acc':>8s}{'term':>8s}{'loop':>8s}{'trunc':>8s}"
                 f"{'tokens':>8s}  tok/s (log, per GPU)")
    for a, i in arms.items():
        status = "finished" if i["finished"] else "stale" if i["stale_result"] and not i["n"] else \
            "PARTIAL" if i["n"] else "not started"
        passes = i["log"].get("passes") or []
        rate = str(passes[0]["tok_s"]) if passes else "-"
        m = i.get("math")
        nums = (f"{pct(m['accuracy']):>8s}{pct(m['terminated']):>8s}{pct(m['loop_rate']):>8s}{pct(m['truncated']):>8s}"
                f"{m['mean_tokens']:8.0f}") if m else f"{'-':>8s}" * 5
        lines.append(f"  {a:15s}{status:12s}{str(i['n']) + '/' + str(i['expected']):>9s}{nums}  {rate}")
    notes = []
    for a, i in arms.items():
        if i.get("finish_reasons"):
            notes.append(f"{a} finish reasons: {i['finish_reasons']}")
        if i["stale_result"]:
            notes.append(f"{a}.json has another fingerprint and was ignored.")
        if i["log"].get("traceback"):
            notes.append(f"{a}: the log holds a traceback; read logs/{a}.log.")
        if i.get("json_tok_s"):
            notes.append(f"{a}: gen_tokens/gen_seconds = {i['json_tok_s']:.0f} tok/s (too high if the arm was resumed).")
        if len(i["log"].get("passes") or []) > 1:
            notes.append(f"{a} tok/s by generation pass: {[p['tok_s'] for p in i['log']['passes']]}")
    st = arms["A_start"]
    if not st["finished"] and st["n"]:
        notes.append(f"A_start: generations {'complete' if st['generations_complete'] else 'incomplete'}; forced "
                     f"answers {st['forced_rows']} of {st['unterminated']} unterminated so far.")
    if st.get("forced"):
        notes.append(f"A_start forced answers: {st['forced']['n_forced']} traces, accuracy with them "
                     f"{pct(st['forced']['accuracy'])}.")
    if any(not i["finished"] and i["n"] for i in arms.values()):
        notes.append("PARTIAL accuracies are biased: traces are saved as they finish, so the missing ones are mostly "
                     "the long ones. Do not quote them or compare them across arms.")

    comps = {}
    lines += ["", "PAIRED DIFFERENCES (finished arms; arm minus reference, over shared problems)"]
    for a, ref in [("A_onq", "A_start"), ("A_rot_gptq", "A_start"), ("A_refit", "A_start"),
                   ("A_swap_scales", "A_start"), ("A_swap_codes", "A_start"), ("A_fp16", "A_onq")]:
        if arms[a]["finished"] and arms[ref]["finished"]:
            comps[f"{a}-{ref}"] = c = paired_bootstrap(arms[ref]["per_problem"], arms[a]["per_problem"])
            lines.append(diff_line(f"{a} - {ref}", c))
    st_forced = st.get("forced")
    if st["finished"] and st_forced:
        comps["forced-A_start"] = c = paired_bootstrap(st["per_problem"], st_forced["per_problem"])
        lines.append(diff_line("forced - A_start", c))
    if not comps:
        lines.append("  none yet")
    shares = {}
    for a in ("A_swap_scales", "A_swap_codes"):
        if all(arms[x]["finished"] for x in ("A_start", "A_onq", a)):
            keys = [k for k in arms[a]["per_problem"]
                    if k in arms["A_start"]["per_problem"] and k in arms["A_onq"]["per_problem"]]
            lo, hi, sw = (sum(arms[x]["per_problem"][k] for k in keys) / len(keys) for x in ("A_start", "A_onq", a))
            shares[a] = dict(n=len(keys), start=lo, onq=hi, accuracy=sw, share_of_gap=(sw - lo) / (hi - lo) if hi != lo
                             else None)
            s = shares[a]["share_of_gap"]
            lines.append(f"  {a} on its {len(keys)} problems: start {pct(lo)}, swap {pct(sw)}, OnQ {pct(hi)}; "
                         f"share of gap {'undefined' if s is None else f'{s:.2f}'} (no interval; noisy for small gaps)")
    if decision and gap:
        old = decision.get("onq_minus_start", {}).get("mean_diff")
        if old is None or abs(old - gap["mean_diff"]) > 1e-6:
            notes.append(f"decision.json disagrees on OnQ - start ({old} vs {gap['mean_diff']}); check before acting.")
    lines += ["", "NOTES"] + ["  " + n for n in notes or ["none"]]
    out = dict(results_dir=d, fingerprint=fp, math_n=math_n, verdict=verdict, onq_minus_start=gap, paired=comps,
               swap_shares=shares, notes=notes,
               arms={a: {k: v for k, v in i.items() if k != "per_problem" and k != "forced"} for a, i in arms.items()})
    return "\n".join(lines) + "\n", out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    text, out = report(a.folder)
    dest = a.out or a.folder
    os.makedirs(dest, exist_ok=True)
    print(text, end="")
    with open(os.path.join(dest, "s1_report.txt"), "w") as f:
        f.write(text)
    with open(os.path.join(dest, "s1_report.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
