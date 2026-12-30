import json, math, random, collections
def load(p, llama=False):
    R=[]
    for l in open(p):
        r=json.loads(l); lab=r["label"]["base"] if llama else r["label"]
        if not lab.get("answer_correct") or not r["events"] or lab.get("cited") is None: continue
        sh=r["events"][0]["share"]; m=lab["cited"]-1
        if not (0<=m<len(sh)): continue
        R.append((r["instance_key"],sh,m,r["gold_at"]))
    return R
def acc(R,tau):
    out=[]
    for k,sh,m,g in R:
        c=m
        if tau is not None:
            t=max(range(len(sh)),key=lambda i:sh[i])
            if math.log(max(sh[t],1e-9)/max(sh[m],1e-9))>=tau: c=t
        out.append(c==g)
    return out
def boot(b,a,n=2000):
    d=[x-y for x,y in zip(a,b)]; random.seed(0); N=len(d)
    s=sorted(sum(random.choice(d) for _ in range(N))/N for _ in range(n))
    return s[int(.025*n)],s[int(.975*n)]
print("model pos  n  base  rule0.7 (CI)  rule1.0  | adj(±1) share of MIS")
for mod in ["llama","qwen","mistral","gemma"]:
    for g in ["g0","g9","g19"]:
        p=f"results/litm_steer/nq20{g}.0.jsonl" if mod=="llama" else f"results/longctx/{mod}/nq20{g}.jsonl"
        R=load(p,mod=="llama"); b=acc(R,None); a7=acc(R,.7); a1=acc(R,1.0)
        mis=[(m,gg) for _,_,m,gg in R if m!=gg]; adj=sum(abs(m-gg)==1 for m,gg in mis)
        lo,hi=boot(b,a7); n=len(R)
        print(f"{mod:7s} {g:3s} {n:4d} {sum(b)/n:.3f} {sum(a7)/n:.3f} ({lo:+.3f},{hi:+.3f}) {sum(a1)/n:.3f} | {adj}/{len(mis)}")

print("\nreader target = gold (CITE3 / PRE3), and rule tau0.7 using PRE3 share")
for mod in ["qwen","mistral","gemma"]:
    for g in ["g0","g9","g19"]:
        R=[];c3=p3=0
        for l in open(f"results/longctx/{mod}/nq20{g}.jsonl"):
            r=json.loads(l); lab=r["label"]
            if not lab.get("answer_correct") or not r["events"] or lab.get("cited") is None or not (1<=lab["cited"]<=20): continue
            sh=r["events"][0]["share"]; ps=r["pre_share"]; gg=r["gold_at"]
            c3+=max(range(20),key=lambda i:sh[i])==gg; p3+=max(range(20),key=lambda i:ps[i])==gg
            R.append((r["instance_key"],ps,lab["cited"]-1,gg))
        b=acc(R,None);a=acc(R,.7);lo,hi=boot(b,a);n=len(R)
        print(f"{mod:7s} {g:3s} target CITE3 {c3/n:.2f} PRE3 {p3/n:.2f} | base {sum(b)/n:.3f} PRE3-rule {sum(a)/n:.3f} ({lo:+.3f},{hi:+.3f})")
