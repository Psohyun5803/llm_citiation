import json, sys, importlib.util, numpy as np
from pathlib import Path
spec=importlib.util.spec_from_file_location("s","src/popqa_pilot/48_citation_swap_sim.py"); s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
md=Path(sys.argv[1]); ev=json.load(open(md/"dominance_eval.json"))
heads=[tuple(int(x) for x in h[1:].split("H")) for h in ev["critical_heads"]]
te=dict(np.load(md/"attn_test.npz",allow_pickle=True))
sh=s.mean_shares(te,heads); D=s.dominance(te,heads)
recs={json.loads(l)["instance_key"]:json.loads(l) for l in open(sys.argv[2])}
out=[]
for i in np.where(te["outcome"]=="FABRICATION")[0]:
    r=recs[te["instance_key"][i]]
    out.append(dict(key=r["instance_key"], model_agrees=bool(te["model_agrees"][i]), D=round(float(D[i]),3), shares=[round(float(x),2) for x in sh[i]],
        q=r["question"], gold=r["answer"], evidence=r["evidence_position"], cited=r["cited_position"], distractor=r["distractor_source"],
        judge_v2=r["judge_v2"], judge_v3=r["judge_v3"], gold_in_src=[r["answer"].lower() in x.lower() for x in r["sources"]],
        resp=r.get("generated_text_full") or r["generated_text"], sources=[x[:700] for x in r["sources"]]))
json.dump(out,open(sys.argv[3],"w"),indent=1,ensure_ascii=False)
for o in out:
    print("="*100); print(o["key"],"| agrees",o["model_agrees"],"| D",o["D"],"shares",o["shares"],"| evid",o["evidence"],"cited",o["cited"],"|",o["distractor"])
    print("Q:",o["q"],"| GOLD:",o["gold"],"| gold in src:",o["gold_in_src"])
    print("judge_v2:",json.dumps(o["judge_v2"]),"| judge_v3:",json.dumps(o["judge_v3"]))
    print("RESP:",o["resp"][:600].replace("\n"," "))
    for k,src in enumerate(o["sources"],1): print(f"  [{k}]",src[:450].replace("\n"," "))
