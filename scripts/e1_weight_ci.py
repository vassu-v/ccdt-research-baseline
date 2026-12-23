import json, numpy as np, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
rng=np.random.default_rng(0)
for q in ["int8","int4","int3","int2","nvfp4","mxfp4"]:
    rs=[r for r in rows if r["quantizer"]==q]
    w=np.array([r["delta_sq"] for r in rs]); n=len(rs)
    g=lambda k: np.array([r.get(k,np.nan) for r in rs],float)
    idx=rng.integers(0,n,(10000,n))
    def ci(v):
        b=(v[idx]*w[idx]).sum(1)/w[idx].sum(1); return (v*w).sum()/w.sum(), *np.percentile(b,[2.5,97.5])
    d=ci(g("pi")-g("perm_pi"))
    line=f"{q:6s} n={n} pi={ci(g('pi'))[0]:.4f} [{ci(g('pi'))[1]:.4f},{ci(g('pi'))[2]:.4f}] pi-perm={d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}]"
    if not np.isnan(g("noise_pi")).all():
        e=ci(g("pi")-g("noise_pi")); line+=f" pi-noise={e[0]:+.4f} [{e[1]:+.4f},{e[2]:+.4f}]"
    line+=f" err/delta(median)={np.median(g('rtn_err_rel')):.0f}"
    print(line)
print("delta_rel_norm median", np.median([r["delta_rel_norm"] for r in rows]), "median_ratio", np.median([r["median_ratio"] for r in rows if r["quantizer"]=="int4"]))
