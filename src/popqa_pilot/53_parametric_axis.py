import json, sys, numpy as np, importlib.util
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
spec=importlib.util.spec_from_file_location("s","src/popqa_pilot/48_citation_swap_sim.py"); s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
md="results/llama31_8b_fixed"; ref="data/llama_reference/llama_outcomes_v3_analysis_"
cb={}
for l in open("results/closed_book/judged_llama.jsonl"):
    r=json.loads(l); cb[r["instance_key"]]=r["cb"]
crit=[(13,18),(17,24),(13,1)]
def load(split):
    af=dict(np.load(f"{md}/answer_features/af_{split}.npz",allow_pickle=True))
    at=dict(np.load(f"{md}/attn_{split}.npz",allow_pickle=True))
    idx={k:i for i,k in enumerate(at["instance_key"])}
    recs={json.loads(l)["instance_key"]:json.loads(l) for l in open(ref+split+".jsonl")}
    D_all=s.dominance(at,crit)
    rows=[]
    for i,k in enumerate(af["instance_key"]):
        r=recs[k]; j=at_i=idx[k]
        g=r["answer"].lower(); srcs=[x.lower() for x in r["sources"]]
        ac=bool((r.get("judge_v2") or {}).get("answer_correct"))
        rows.append(dict(i=i,D=D_all[j],agree=bool(at["model_agrees"][j]),out=r["citation_outcome"],ac=ac,
            in_cited=g in srcs[r["cited_position"]-1] if 1<=r["cited_position"]<=3 else False, in_any=any(g in x for x in srcs),
            cb_same=(cb.get(k) or {}).get("same"), cb_ok=(cb.get(k) or {}).get("b_correct")))
    return af,rows
def labels(rows):
    lab=np.array(["other"]*len(rows),dtype=object)
    for t,r in enumerate(rows):
        if r["ac"] and not r["in_any"]: lab[t]="param"
        elif r["ac"] and r["in_cited"]: lab[t]="ctx"
    return lab
aftr,rtr=load("train"); afte,rte=load("test")
ltr,lte=labels(rtr),labels(rte)
for nm,rows,lab in (("train",rtr,ltr),("test",rte,lte)):
    print(nm,{x:int((lab==x).sum()) for x in ("param","ctx","other")}, "| param by outcome:",{o:int(((lab=="param")&(np.array([r['out'] for r in rows])==o)).sum()) for o in ("CORRECT","MISATTRIBUTION","FABRICATION")})
    cbs=np.array([bool(r["cb_same"]) for r in rows])
    print("   closed-book same answer: param %.2f  ctx %.2f"%(cbs[lab=="param"].mean(),cbs[lab=="ctx"].mean()))
# head selection on TRAIN: per head AUC of (-src_mass) for param vs ctx
def X(af,key): 
    x=af[key]; return np.nan_to_num(x.reshape(len(x),-1),nan=np.nanmean(x))
m=np.isin(ltr,["param","ctx"]); y=(ltr[m]=="param")
mt=np.isin(lte,["param","ctx"]); yt=(lte[mt]=="param")
res={}
for key in ("src_mass","copy"):
    Xtr,Xte=X(aftr,key),X(afte,key)
    a=np.array([roc_auc_score(y,-Xtr[m][:,c]) for c in range(Xtr.shape[1])])
    top=np.argsort(-np.abs(a-0.5))[:10]
    print(f"\n[{key}] TRAIN top heads (AUC param vs ctx, >0.5 = lower {key} => param):")
    print("   "+"  ".join(f"L{c//32}H{c%32}:{a[c]:.2f}" for c in top))
    sgn=np.sign(a[top]-0.5)
    sc_tr=(-(Xtr[:,top]*sgn)).mean(1); sc_te=(-(Xte[:,top]*sgn)).mean(1)
    print(f"   top10 mean score TEST AUC param vs ctx: {roc_auc_score(yt,sc_te[mt]):.3f}")
    res[key]=(top,sgn,sc_tr,sc_te)
# baselines: PMI, lp_closed, dla_mlp frac
for nm,f in (("PMI (lp_open-lp_closed)",lambda a:-(a["lp_open_all"]-a["lp_closed_all"])),("lp_closed",lambda a:a["lp_closed_all"]),
             ("DLA mlp frac",lambda a:(a["dla_mlp"].sum(1)/(np.abs(a["dla_mlp"].sum(1))+np.abs(a["dla_attn"].sum(1))))),("lex (ans tokens in src)",lambda a:-a["lex"])):
    v=np.nan_to_num(f(afte),nan=0); print(f"   baseline {nm:26s} TEST AUC param vs ctx: {roc_auc_score(yt,v[mt]):.3f}")
# logistic on all heads src_mass (train), test
Xtr,Xte=X(aftr,"src_mass"),X(afte,"src_mass")
clf=LogisticRegression(C=0.05,max_iter=2000,class_weight="balanced").fit(Xtr[m],y)
pte=clf.decision_function(Xte); ptr=clf.decision_function(Xtr)
print(f"   logistic all-head src_mass TEST AUC param vs ctx: {roc_auc_score(yt,pte[mt]):.3f}")
# now: does parametric score + D separate C / MIS / FAB and the manual FAB types?
P=res["src_mass"][3]
manual={"2871596::hard::1":"P","364870::easy::2":"R","6458781::hard::2":"I","6458781::hard::3":"I","191775::easy::2":"I","3064464::hard::2":"P","4510178::hard::2":"P",
"155031::easy::2":"R","561496::hard::2":"P","1342774::easy::2":"R","201590::hard::3":"I","3527521::hard::1":"P","4066277::hard::1":"P","406821::hard::3":"R"}
keys=afte["instance_key"]; outs=np.array([r["out"] for r in rte]); D=np.array([r["D"] for r in rte])
zP=(P-np.median(P[outs=="CORRECT"]))/P[outs=="CORRECT"].std(); zL=(pte-np.median(pte[outs=="CORRECT"]))/pte[outs=="CORRECT"].std()
print("\nTEST medians (param score z vs C; higher = more parametric)   D")
for o in ("CORRECT","MISATTRIBUTION","FABRICATION"):
    mm=outs==o; print(f"   {o:15s} n {mm.sum():5d}  top10 {np.median(zP[mm]):+.2f}  logit {np.median(zL[mm]):+.2f}   D {np.median(D[mm]):+.2f}")
for o in ("MISATTRIBUTION","FABRICATION"):
    mm=(outs==o)|(outs=="CORRECT")
    print(f"   AUC {o[:4]} vs C: top10 {roc_auc_score(outs[mm]==o,zP[mm]):.3f}  logit {roc_auc_score(outs[mm]==o,zL[mm]):.3f}")
mm=(outs=="FABRICATION")|(outs=="MISATTRIBUTION")
print(f"   AUC FAB vs MIS: top10 {roc_auc_score(outs[mm]=='FABRICATION',zP[mm]):.3f}  logit {roc_auc_score(outs[mm]=='FABRICATION',zL[mm]):.3f}")
print("\nmanual FAB types (TEST):")
for k,t in sorted(manual.items(),key=lambda x:x[1]):
    i=np.where(keys==k)[0][0]; print(f"   {t} {k:18s} param top10 z {zP[i]:+.2f}  logit z {zL[i]:+.2f}  D {D[i]:+.2f}")

# --- merge citation-first (cf) features: rows with NaN answer features take the after-citation sentence
def merged(split):
    af=dict(np.load(f"{md}/answer_features/af_{split}.npz",allow_pickle=True))
    cf=dict(np.load(f"{md}/answer_features/af_{split}_cf.npz",allow_pickle=True))
    ci={k:i for i,k in enumerate(cf["instance_key"])}
    nan=np.isnan(af["src_mass"].reshape(len(af["src_mass"]),-1)).any(1)
    for t in np.where(nan)[0]:
        k=af["instance_key"][t]
        if k in ci:
            for key in ("src_mass","copy","lex"): af[key][t]=cf[key][ci[k]]
    still=np.isnan(af["src_mass"].reshape(len(af["src_mass"]),-1)).any(1)
    return af, nan.sum(), still.sum()
aftr2,a,b=merged("train"); print(f"\n=== with citation-first features merged: train NaN {a} -> {b}",end="")
afte2,a,b=merged("test"); print(f" | test NaN {a} -> {b}")
Xtr,Xte=X(aftr2,"src_mass"),X(afte2,"src_mass")
a=np.array([roc_auc_score(y,-Xtr[m][:,c]) for c in range(Xtr.shape[1])]); top=np.argsort(-np.abs(a-0.5))[:10]; sgn=np.sign(a[top]-0.5)
sc=(-(Xte[:,top]*sgn)).mean(1)
clf=LogisticRegression(C=0.05,max_iter=2000,class_weight="balanced").fit(Xtr[m],y); pte=clf.decision_function(Xte)
print("   top10 heads:", " ".join(f"L{c//32}H{c%32}" for c in top))
print(f"   TEST AUC param vs ctx: top10 {roc_auc_score(yt,sc[mt]):.3f}  logistic {roc_auc_score(yt,pte[mt]):.3f}")
zP=(sc-np.median(sc[outs=="CORRECT"]))/sc[outs=="CORRECT"].std(); zL=(pte-np.median(pte[outs=="CORRECT"]))/pte[outs=="CORRECT"].std()
for o in ("CORRECT","MISATTRIBUTION","FABRICATION"):
    mm=outs==o; print(f"   {o:15s} top10 z {np.median(zP[mm]):+.2f}  logit z {np.median(zL[mm]):+.2f}   D {np.median(D[mm]):+.2f}")
for o in ("MISATTRIBUTION","FABRICATION"):
    mm=(outs==o)|(outs=="CORRECT"); print(f"   AUC {o[:4]} vs C: top10 {roc_auc_score(outs[mm]==o,zP[mm]):.3f}  logit {roc_auc_score(outs[mm]==o,zL[mm]):.3f}")
mm=(outs=="FABRICATION")|(outs=="MISATTRIBUTION"); print(f"   AUC FAB vs MIS: top10 {roc_auc_score(outs[mm]=='FABRICATION',zP[mm]):.3f}  logit {roc_auc_score(outs[mm]=='FABRICATION',zL[mm]):.3f}")
for k,t in sorted(manual.items(),key=lambda x:x[1]):
    i=np.where(keys==k)[0][0]; print(f"   {t} {k:18s} top10 z {zP[i]:+.2f}  logit z {zL[i]:+.2f}  D {D[i]:+.2f}")
# 2D rule check: param-ness among C (how many C look parametric?)
for thr in (1.0,1.5):
    print(f"   share with logit z > {thr}: C {np.mean(zL[outs=='CORRECT']>thr):.1%}  MIS {np.mean(zL[outs=='MISATTRIBUTION']>thr):.1%}  FAB {np.mean(zL[outs=='FABRICATION']>thr):.1%}")
