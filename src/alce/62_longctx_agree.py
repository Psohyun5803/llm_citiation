import json, math, random
def boot(d,n=2000):
    random.seed(0);N=len(d);s=sorted(sum(random.choice(d) for _ in range(N))/N for _ in range(n));return s[50],s[1949]
am=lambda s:max(range(len(s)),key=lambda i:s[i])
lr=lambda s,t,m:math.log(max(s[t],1e-9)/max(s[m],1e-9))
TAU=0.7
print("model   pos  n   base  | CITE3 rule      | AGREE rule (switch%)       | AVG rule")
for mod in ["qwen","mistral","gemma"]:
  for g in ["g0","g9","g19"]:
    R=[]
    for l in open(f"results/longctx/{mod}/nq20{g}.jsonl"):
        r=json.loads(l);lab=r["label"]
        if not lab.get("answer_correct") or not r["events"] or not lab.get("cited") or not 1<=lab["cited"]<=20: continue
        R.append((r["events"][0]["share"],r["pre_share"],lab["cited"]-1,r["gold_at"]))
    base=[];c3=[];ag=[];av=[];sw=0
    for c,p,m,gg in R:
        base.append(m==gg)
        t=am(c); c3.append((t if lr(c,t,m)>=TAU else m)==gg)
        k=m
        if t==am(p) and lr(c,t,m)>=TAU: k=t
        sw+=k!=m; ag.append(k==gg)
        a=[(x+y)/2 for x,y in zip(c,p)]; t2=am(a); av.append((t2 if lr(a,t2,m)>=TAU else m)==gg)
    n=len(R);f=lambda v:sum(v)/n
    ci=lambda v:"(%+.3f,%+.3f)"%boot([x-y for x,y in zip(v,base)])
    print(f"{mod:7s} {g:3s} {n:4d} {f(base):.3f} | {f(c3):.3f} {f(c3)-f(base):+.3f} | {f(ag):.3f} {f(ag)-f(base):+.3f} {ci(ag)} {sw/n:.0%} | {f(av):.3f} {f(av)-f(base):+.3f} {ci(av)}")
