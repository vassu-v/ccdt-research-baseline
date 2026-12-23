"""S0 re-rounding control: how many of OnQ's code changes come from re-rounding the start latents?

  python -I s0_rerounding.py --pack DIR/pack.pt --start-dir HF_SNAPSHOT_OF_THE_START_CHECKPOINT
                             [--check results/s0-local/rerounding_control.json] [--out FILE]

pack.pt is s1_run.s0()'s output (codes, scales, zero points of both checkpoints); it is loaded with
weights_only=True. The latents (FP32 weights and W2 scales) come from the start checkpoint's
safetensors files. No model code is run. Standalone on purpose, so that python -I works.
"""
import argparse
import glob
import json
import os
import sys

import torch
from safetensors import safe_open

GROUP = 128
QKEY = ".weight_quantizer."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--start-dir", required=True)
    ap.add_argument("--check", help="earlier rerounding_control.json to compare with")
    ap.add_argument("--out")
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()

    pack = torch.load(a.pack, map_location="cpu", weights_only=True, mmap=True)
    start, onq = pack["start"], pack["onq"]
    where = {}
    for f in sorted(glob.glob(os.path.join(a.start_dir, "*.safetensors"))):
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                where[k] = f

    def tensor(k):
        with safe_open(where[k], framework="pt") as h:
            return h.get_tensor(k)

    n = changed = would = same = one = toward = 0
    for name, (c, s_start, z_start) in start.items():
        co, so, zo = onq[name]
        W = tensor(name + ".weight").float()
        n_out, n_in = W.shape
        w = W.reshape(n_out, -1, GROUP)

        def units(s):                      # latent in code steps, without the zero point
            return w / s.float().unsqueeze(-1)

        def to_codes(t, z):                # s1_run.start_codes: round first, then add the zero point
            return torch.clamp(torch.round(t) + z.float().unsqueeze(-1), 0, 3).reshape(n_out, n_in).to(torch.int16)

        s_ck = tensor(name + QKEY + "scale").float().reshape(n_out, n_in // GROUP)
        z_ck = tensor(name + QKEY + "zero_point").float().reshape(n_out, n_in // GROUP).round()
        u = units(s_ck)
        t_start = (u + z_ck.unsqueeze(-1)).reshape(n_out, n_in)
        c, co = c.to(torch.int16), co.to(torch.int16)
        assert torch.equal(to_codes(u, z_ck), c), f"{name}: latents do not match pack.pt"
        # zero point added before rounding, as in the saved control (round-then-add differs on about 11 ties)
        cr = (units(so) + zo.float().unsqueeze(-1)).round().clamp(0, 3).reshape(n_out, n_in).to(torch.int16)
        diff = co != c
        n += c.numel()
        changed += int(diff.sum())
        would += int((cr != c).sum())
        same += int((diff & (cr == co)).sum())
        one += int((diff & ((co - c).abs() == 1)).sum())
        toward += int((diff & ((co - c).float() * (t_start - c.float()) > 0)).sum())

    res = dict(codes_changed_frac=changed / n, rerounding_would_change_frac=would / n,
               share_of_changes_reproduced_by_rerounding=same / changed, share_of_changes_one_step=one / changed,
               share_of_changes_toward_start_latent=toward / changed)
    print(json.dumps(res, indent=1))
    print(f"weights {n}, changed {changed}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    if a.check:
        with open(a.check) as f:
            ref = json.load(f)
        bad = {k: (res.get(k), v) for k, v in ref.items() if res.get(k) is None or abs(res[k] - v) > a.tol}
        print("MATCH" if not bad else f"MISMATCH (here, reference): {bad}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
