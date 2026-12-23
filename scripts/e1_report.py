#!/usr/bin/env python3
"""Turn an E1 function_summary.json into a short markdown verdict report.

Usage: python3 scripts/e1_report.py <run_dir>   (the folder holding function_summary.json and config.json)
The verdict itself is computed by e1_reversion.full_readout; this only lays it out."""
import json
import os
import sys


def num(x, d=3):
    return "n/a" if x is None or x != x else f"{x:.{d}f}"


def ci(x):
    return "n/a" if not x else f"{num(x[0])} [{num(x[1])}, {num(x[2])}]"


def report(run_dir: str) -> str:
    f = json.load(open(os.path.join(run_dir, "function_summary.json")))
    c = json.load(open(os.path.join(run_dir, "config.json")))
    summ, ro = f["summary"], f["readout"]
    out = [f"# E1 verdict: {ro.get('decision')}", "",
           f"Pair `{c.get('pair_name')}`; {c.get('n_traces')} traces; dtype {c.get('dtype')}; code {c.get('code_hash')}.",
           f"Parent `{c.get('parent_revision')}`, child `{c.get('child_revision')}`.", ""]
    if c.get("n_traces", 0) < 64:
        out += ["**Fewer than 64 traces: a pipeline check, not a result.**", ""]
    out += [f"Sanity gate: `{json.dumps(ro['sanity'])}`", ""]
    for p in ("gptq_w3", "rtn_w3"):
        r = ro.get(p)
        if not r:
            continue
        b = r.get("null_band") or {}
        out += [f"## {p}: {r.get('decision')}", "",
                f"- S {ci(r.get('S'))}; rho {ci(r.get('rho'))}",
                f"- null `{r.get('null')}`: S mean {num(b.get('mean'))}, band [{num(b.get('low'))}, {num(b.get('high'))}], K={b.get('K')}",
                f"- S / null mean {num(r.get('S_over_null'))}; damage ratio {num(r.get('damage_ratio_parent_kl'))} (matched: {r.get('matched')})",
                f"- injected 25% erasure: S {ci(r.get('S_injected'))}; below band: {r.get('positive_control_below_band')}",
                f"- rho minus noise {ci(r.get('d_rho_vs_control'))}; flip-to-parent share minus noise {ci(r.get('d_toP_share_vs_control'))}",
                ""]
        if r.get("suggested_null_scale_factor"):
            out += [f"Unmatched damage: rerun with null_scale multiplied by {num(r['suggested_null_scale_factor'])}.", ""]
    out += ["## All variants", "", "| variant | S | rho | parent KL |", "|---|---|---|---|"]
    for v, d in summ.items():
        a = d["all"]
        out.append(f"| {v} | {ci(a.get('S'))} | {ci(a.get('rho'))} | {num(a.get('parent_kl'), 4)} |")
    out += ["", "Intervals are trace bootstraps; they do not include the quantizer's random draw (that is the null band)."]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    text = report(sys.argv[1])
    open(os.path.join(sys.argv[1], "VERDICT.md"), "w").write(text)
    print(text)
