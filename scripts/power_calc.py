"""Pure-Python power estimates for topic B (statsmodels is not installed in the authoring sandbox).
Run: python3 scripts/power_calc.py  -- numbers are quoted in topic/EXPERIMENTS.md section 4."""
import math, random
def Phi(x): return 0.5*(1+math.erf(x/math.sqrt(2)))
def power_two_prop(p1,p2,n,alpha_z=1.96):
    h=abs(2*math.asin(math.sqrt(p2))-2*math.asin(math.sqrt(p1)))
    return Phi(h*math.sqrt(n/2)-alpha_z)
print("E1 MATH100, 10 vs 25:", round(power_two_prop(.10,.25,100),3))
print("E1 MATH100, 10 vs 20:", round(power_two_prop(.10,.20,100),3))
# paired simulation: problems with heterogeneous difficulty; k samples per problem; paired bootstrap/sign test approx via z on mean diff
def sim_paired(nprob,k,base_mean,delta,reps=2000,seed=0):
    rnd=random.Random(seed); hits=0
    for _ in range(reps):
        diffs=[]
        for i in range(nprob):
            # problem difficulty logit
            a=rnd.gauss(0,1.5)
            pb=1/(1+math.exp(-(a+math.log(base_mean/(1-base_mean)))))
            pt=min(0.999,max(0.001,pb+delta*(4*pb*(1-pb))/ (4*base_mean*(1-base_mean)) ))
            xb=sum(rnd.random()<pb for _ in range(k))/k
            xt=sum(rnd.random()<pt for _ in range(k))/k
            diffs.append(xt-xb)
        m=sum(diffs)/nprob; s=math.sqrt(sum((d-m)**2 for d in diffs)/(nprob-1))
        if s>0 and abs(m/(s/math.sqrt(nprob)))>1.96: hits+=1
    return hits/reps
for (n,k,b,d) in [(100,2,0.15,0.10),(100,2,0.15,0.15),(500,1,0.5,0.05),(500,4,0.5,0.04),(500,4,0.5,0.05),(60,8,0.2,0.10),(60,16,0.2,0.08),(90,8,0.3,0.10)]:
    print(f"paired nprob={n} k={k} base={b} delta={d}: power={sim_paired(n,k,b,d,reps=600)}")
