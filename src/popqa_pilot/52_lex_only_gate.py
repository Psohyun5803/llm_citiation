import json, sys, importlib.util, numpy as np
from pathlib import Path
spec=importlib.util.spec_from_file_location("g","src/popqa_pilot/49_two_stage_gate.py"); g=importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
md=Path(sys.argv[1]); ev=json.load(open(md/"dominance_eval.json"))
heads=[tuple(int(v) for v in h[1:].split("H")) for h in ev["critical_heads"]]
tr=g.prepare(md/"attn_train.npz",sys.argv[2]+"_train.jsonl",heads); te=g.prepare(md/"attn_test.npz",sys.argv[2]+"_test.jsonl",heads)
# lex-only alternative target: source with max lex (not head)
def lexbest(x,path):
    pass
print(f"== {md.name}  base prec {te['C'].mean():.4f}  errors {(~te['C']).sum()}")
z=lambda n: np.zeros(n,bool)
for nm,x in (("train",tr),("test",te)):
    n=len(x["D"])
    for gap in (0.34,0.5):
        for dq in (None,0.02,0.05,0.10,0.20):
            f = x["lex_gap"]>=gap
            if dq: f &= x["D"]<np.quantile(tr["D"],dq)
            r=g.evaluate(x,f,z(n))
            print(f"  {nm:5s} swap lex_gap>={gap} {'no D' if dq is None else f'D<q{dq:.0%}':8s}: swap {r['swap']:4d} MIS fix {r['MIS_fixed']:3d} C brk {r['C_broken']:4d} prec {r['precision']:.4f}")
    for lc in (0.25,0.5):
        for dq in (None,0.10,0.20):
            f = x["lex_cited"]<lc
            if dq: f &= x["D"]<np.quantile(tr["D"],dq)
            r=g.evaluate(x,z(n),f)
            print(f"  {nm:5s} abstain lex_cited<{lc} {'no D' if dq is None else f'D<q{dq:.0%}':8s}: cover {r['coverage']:.1%} err left {r['errors_left']:3d} C abst {r['C_abst']:4d} prec {r['precision']:.4f}")
