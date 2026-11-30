import json, sys, importlib.util, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
spec=importlib.util.spec_from_file_location("s","src/popqa_pilot/48_citation_swap_sim.py"); s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
md=Path(sys.argv[1]); ev=json.load(open(md/"dominance_eval.json"))
heads=[tuple(int(x) for x in h[1:].split("H")) for h in ev["critical_heads"]]
CLS=["CORRECT","MISATTRIBUTION","FABRICATION"]
def feats(d):
    sh=s.mean_shares(d,heads); srt=np.sort(sh,1)
    top=sh.argmax(1)+1
    return dict(match=top==d["cited"], conc=srt[:,2]-srt[:,1], maxs=srt[:,2],
                ent=-(sh*np.log(np.clip(sh,1e-9,1))).sum(1)/np.log(3))
tr,te=s.load(md/"attn_train.npz"),s.load(md/"attn_test.npz")
ftr,fte=feats(tr),feats(te)
print(f"== {md.name}  heads {ev['critical_heads']}")
print("TEST per class: argmax==cited | conc(top1-top2) median | top share median | entropy median")
for c in CLS:
    m=te["outcome"]==c
    print(f"  {c:15s} n {m.sum():5d}  match {fte['match'][m].mean():6.1%}  conc {np.median(fte['conc'][m]):.3f}  top {np.median(fte['maxs'][m]):.3f}  ent {np.median(fte['ent'][m]):.3f}")
# within argmax==cited vs !=: class composition
for lab,mm in (("argmax==cited",fte["match"]),("argmax!=cited",~fte["match"])):
    print(f"  {lab}: "+"  ".join(f"{c[:4]} {((te['outcome']==c)&mm).sum()}/{(te['outcome']==c).sum()}" for c in CLS))
# H1 test: FAB more flat than C and MIS? AUC on entropy (higher=FAB)
o=te["outcome"]
for a,b in (("FABRICATION","CORRECT"),("FABRICATION","MISATTRIBUTION")):
    m=(o==a)|(o==b)
    print(f"  entropy AUC {a[:4]} vs {b[:4]} (higher=FAB): {roc_auc_score(o[m]==a, fte['ent'][m]):.3f}   conc AUC (lower=FAB): {roc_auc_score(o[m]==a, -fte['conc'][m]):.3f}")
# hypothesis rule: flat (conc<t) -> FAB; else match -> C; else MIS ; t from TRAIN = quantile matched to FAB rate?  sweep t on train for balanced recall
best=None
for t in np.quantile(ftr["conc"],np.linspace(0.01,0.5,50)):
    pred=np.where(ftr["conc"]<t,"FABRICATION",np.where(ftr["match"],"CORRECT","MISATTRIBUTION"))
    br=np.mean([(pred[tr["outcome"]==c]==c).mean() for c in CLS])
    if best is None or br>best[0]: best=(br,t)
t=best[1]
pred=np.where(fte["conc"]<t,"FABRICATION",np.where(fte["match"],"CORRECT","MISATTRIBUTION"))
print(f"  hypothesis rule (flat if conc<{t:.3f}, TRAIN-picked for balanced recall), TEST rows=true:")
for c in CLS:
    m=o==c; print(f"    {c:15s} "+"  ".join(f"{p[:4]} {(pred[m]==p).sum():5d}" for p in CLS)+f" | recall {(pred[m]==c).mean():.2f}")
# MIS: is the cited source's share low AND other dominant? show distribution of where MIS fall
m=o=="MISATTRIBUTION"; print(f"  MIS: argmax!=cited & conc>=t {( ~fte['match'][m] & (fte['conc'][m]>=t)).mean():.1%}")
m=o=="CORRECT"; print(f"  C  : argmax==cited & conc>=t {( fte['match'][m] & (fte['conc'][m]>=t)).mean():.1%}")
