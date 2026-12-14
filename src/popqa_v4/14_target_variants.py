"""Alternative steering targets / MIS detectors for the reader -> mover pipeline (TEST rows).

  pure  : target + detector from the pure reader heads at the pre position (L20H14, L22H14),
          i.e. PRE3 without L17H24 (which is also a mover).
  oracle: target = gold evidence source (upper bound; detector = original PRE3 one).

Writes results/v4/intervention_targets_{pure,oracle}.json (same format as intervention_targets.json)
and results/v4/intervention_targets_{v}_todo.json = only rows whose target differs from the original
(the rest reuse intervene_S2 results).
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

R = Path(os.environ.get("V4_RES", "results/v4"))
spec = importlib.util.spec_from_file_location("off", "src/popqa_v4/08_intervene_offline.py")
off = importlib.util.module_from_spec(spec)
spec.loader.exec_module(off)

dp = off.load("pre")
lab, ev, cited, split = dp["label"], dp["evidence"], dp["cited"], dp["split"]
tr = split == "train"
S = off.share(dp, [(20, 14), (22, 14)])
D = np.take_along_axis(S, (cited - 1)[:, None], 1)[:, 0]
Sn = S.copy()
np.put_along_axis(Sn, (cited - 1)[:, None], -1, 1)
X = np.stack([D, Sn.max(1)], 1)
sc = StandardScaler().fit(X[tr])
clf = LogisticRegression(class_weight="balanced", max_iter=3000).fit(sc.transform(X[tr]), lab[tr])
p = clf.predict_proba(sc.transform(X))
cls = list(clf.classes_)
pm, pf = p[:, cls.index("MISATTRIBUTION")], p[:, cls.index("FABRICATION")]
top = S.argmax(1) + 1
idx = {k: i for i, k in enumerate(dp["instance_key"])}

orig = json.load(open(R / "intervention_targets.json"))
for v in ("pure", "oracle"):
    out, todo = [], []
    for t in orig:
        i = idx[t["instance_key"]]
        n = dict(t)
        if v == "pure":
            n.update(target=int(top[i]), p_mis=float(pm[i]), p_fab=float(pf[i]))
        elif t["evidence"] > 0:
            n["target"] = int(t["evidence"])
        out.append(n)
        if n["target"] != t["target"]:
            todo.append(n)
    json.dump(out, open(R / f"intervention_targets_{v}.json", "w"))
    json.dump(todo, open(R / f"intervention_targets_{v}_todo.json", "w"))
    M = [t for t in out if t["label"] == "MISATTRIBUTION"]
    print(f"{v}: target==evidence on MIS {np.mean([t['target'] == t['evidence'] for t in M]):.3f}  "
          f"rows to rerun {len(todo)} / {len(out)}")
M0 = [t for t in orig if t["label"] == "MISATTRIBUTION"]
print(f"orig (PRE3): target==evidence on MIS {np.mean([t['target'] == t['evidence'] for t in M0]):.3f}")
