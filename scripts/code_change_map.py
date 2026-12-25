"""Where OnQ's codes differ from the start codes: by distance to the rounding boundary and by module (CPU).

  python -I code_change_map.py --pack DIR/pack.pt --start-dir HF_SNAPSHOT_OF_THE_START_CHECKPOINT --out FILE
"""
import argparse, glob, json, os
import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--start-dir", required=True)
ap.add_argument("--out", required=True)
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


EDGES = torch.tensor([0.05, 0.1, 0.2, 0.3, 0.4])          # distance to the boundary, in code steps
NB = len(EDGES) + 2                                        # last bin: outside the code range (clipped)
n_bin, ch_bin, mods = torch.zeros(NB, dtype=torch.long), torch.zeros(NB, dtype=torch.long), {}
for name, (c, s, z) in start.items():
    W = tensor(name + ".weight").float()
    n_out, n_in = W.shape
    sc = tensor(name + ".weight_quantizer.scale").float().reshape(n_out, n_in // 128)
    zp = tensor(name + ".weight_quantizer.zero_point").float().reshape(n_out, n_in // 128).round()
    t = (W.reshape(n_out, -1, 128) / sc.unsqueeze(-1) + zp.unsqueeze(-1)).reshape(n_out, n_in)
    changed = onq[name][0] != c
    dist = (t - t.floor() - 0.5).abs()                     # 0 = on a boundary, 0.5 = on a code
    b = torch.bucketize(dist, EDGES, right=True)
    b[(t <= 0) | (t >= 3)] = NB - 1
    n_bin += torch.bincount(b.flatten(), minlength=NB)
    ch_bin += torch.bincount(b[changed], minlength=NB)
    parts = name.split(".")
    for key in (parts[-1], "layers %02d-%02d" % ((int(parts[2]) // 7) * 7, (int(parts[2]) // 7) * 7 + 6)):
        m = mods.setdefault(key, [0, 0])
        m[0] += int(changed.sum())
        m[1] += changed.numel()

labels = ["0-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5", "clipped"]
N, C = int(n_bin.sum()), int(ch_bin.sum())
res = dict(weights=N, changed=C, changed_frac=C / N,
           by_boundary_distance={l: dict(share_of_weights=int(n) / N, share_of_changes=int(c) / C,
                                         changed_frac=int(c) / max(1, int(n)))
                                 for l, n, c in zip(labels, n_bin, ch_bin)},
           changed_frac_by_module={k: v[0] / v[1] for k, v in sorted(mods.items())})
print(json.dumps(res, indent=1))
json.dump(res, open(a.out, "w"), indent=1)
