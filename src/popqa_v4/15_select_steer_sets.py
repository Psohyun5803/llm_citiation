"""Pick steerable (mover) head sets from the TRAIN steering map (11_writer_search.py --mode steermap).

score(head) = MIS fix rate - 2 * C moved rate (single head, +beta toward the target).
STEER1/3/6/10 = top 1/3/6/10 heads by score. Writes $V4_RES/stage2_sets.json.
(The Llama sets in results/v4/stage2_sets.json were made with the same rule.)
"""
import json
import os
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent.parent / os.environ.get("V4_RES", "results/v4")
d = np.load(R / "steermap.npz")
cls = d["cls"]
fixM = d["flip"][cls == "M"].mean(0)
movC = d["flip"][cls == "C"].mean(0)
sc = fixM - 2 * movC
H = sc.shape[1]
idx = np.argsort(-sc.ravel())[:10]
names = [f"L{i // H}H{i % H}" for i in idx]
for n, i in zip(names, idx):
    print(f"{n}  MIS fix {fixM.ravel()[i]:.3f}  C moved {movC.ravel()[i]:.3f}")
sets = {"STEER1": names[:1], "STEER3": names[:3], "STEER6": names[:6], "STEER10": names[:10]}
json.dump(sets, open(R / "stage2_sets.json", "w"), indent=1)
print(sets)
