"""Head sets from the literature, as steering baselines for the mover set (STEER10), TRAIN rows only.

RETR10  retrieval heads (Wu et al., ICLR 2025): while the model writes the answer, a head "retrieves" at a step
        when its most-attended prompt token lies in the evidence source and is the token being generated.
        score = hits / steps, over steps whose next token occurs in the evidence span (copy steps).
QRH10   query-focused retrieval heads (QRHead, Zhang et al., EMNLP 2025), adapted: our question comes before
        the sources, so query tokens cannot attend to them; the query-side position is the last prompt token
        (pre). score = mean attention share on the evidence source (5-way normalized), TRAIN C + MIS rows.
PASTA   (Zhang et al., ICLR 2024) profiles heads by steering each one alone and scoring the task: that is the
        steering map behind STEER10 already, and adding +b to the target span at one position equals PASTA's
        scaling of all other tokens by e^-b. So it is not a separate set here.

  CUDA_VISIBLE_DEVICES=0 V4_RES=results/v4 V4_GEN=data/popqa_v4 venv/bin/python src/popqa_v4/20_baseline_head_sets.py
  -> $V4_RES/baseline_head_sets.json (read by 19_mover_necessity.head_sets)
"""
import argparse
import importlib.util
import json
import os
import random
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
ROOT = Path(__file__).resolve().parent.parent.parent

R = ROOT / os.environ.get("V4_RES", "results/v4")
D = ROOT / os.environ.get("V4_GEN", "data/popqa_v4")


def qrhead(top):
    z = np.load(R / "attn_chat_pre.npz", allow_pickle=True)
    raw = z["raw"].astype(np.float64)
    ok = z["tf_ok"] & (z["split"] == "train") & np.isin(z["label"], ["CORRECT", "MISATTRIBUTION"]) & (z["evidence"] > 0)
    idx = np.where(ok)[0]
    P = raw[idx] / np.clip(raw[idx].sum(-1, keepdims=True), 1e-12, None)          # n L H 5
    ev = z["evidence"][idx] - 1
    score = np.take_along_axis(P, ev[:, None, None, None].repeat(P.shape[1], 1).repeat(P.shape[2], 2), -1)[..., 0].mean(0)
    order = np.argsort(-score.ravel())[:top]
    L, H = score.shape
    return [f"L{j // H}H{j % H}" for j in order], score, int(len(idx))


def retrieval(a, top):
    import torch
    torch.set_grad_enabled(False)
    s = importlib.util.spec_from_file_location("p2", ROOT / "src/popqa_pilot/07_phase2_decision_state.py")
    p2 = importlib.util.module_from_spec(s)
    s.loader.exec_module(p2)
    model = p2.load_model(a.device)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    dev = model.cfg.device
    rows = []
    for l in open(D / "full_gen_chat.judged.jsonl"):
        r = json.loads(l)
        if r.get("tf_ok") and r["split"] == "train" and r["label_final"] == "CORRECT" and r.get("cit_tok"):
            rows.append(r)
    random.Random(0).shuffle(rows)
    rows = rows[: a.n]
    hits = np.zeros((L, H))
    steps = 0
    t0 = time.time()
    for n, r in enumerate(rows):
        ids = r["prompt_ids"] + r["gen_ids"][: r["cit_tok"]]
        P0 = len(r["prompt_ids"])
        s0, s1 = r["spans"][str(r["evidence_position"])]
        ev_tok = set(ids[s0:s1])
        # decoding steps i -> token ids[i + 1], over the answer before the citation
        qs = [i for i in range(P0 - 1, len(ids) - 1) if ids[i + 1] in ev_tok]
        if not qs:
            continue
        q = torch.tensor(qs, device=dev)
        tgt = torch.tensor([ids[i + 1] for i in qs], device=dev)
        idt = torch.tensor(ids, device=dev)
        cap = {}

        def mk(l):
            def f(pat, hook):
                am = pat[0][:, q, :P0].argmax(-1)                                 # H x steps (prompt positions)
                cap[l] = ((am >= s0) & (am < s1) & (idt[am] == tgt[None])).float().sum(-1).cpu().numpy()
                return pat
            return f
        model.run_with_hooks(torch.tensor([ids], device=dev),
                             fwd_hooks=[(f"blocks.{l}.attn.hook_pattern", mk(l)) for l in range(L)])
        for l in range(L):
            hits[l] += cap[l]
        steps += len(qs)
        if n % 100 == 0:
            print(f"  {n + 1}/{len(rows)}  steps {steps}  {(time.time() - t0) / 60:.1f} min", flush=True)
    score = hits / max(1, steps)
    order = np.argsort(-score.ravel())[:top]
    return [f"L{j // H}H{j % H}" for j in order], score, len(rows), steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="TRAIN CORRECT rows for the retrieval score")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    out = R / "baseline_head_sets.json"
    res = json.load(open(out)) if out.exists() else {}
    if "QRH10" not in res:
        heads, sc, n = qrhead(a.top)
        res.update({"QRH10": heads, "QRH_score": {h: round(float(sc[int(h[1:].split("H")[0]), int(h.split("H")[1])]), 4) for h in heads},
                    "QRH_n_rows": n})
        json.dump(res, open(out, "w"), indent=1)
        print("QRH10", heads, flush=True)
    if "RETR10" not in res:
        heads, sc, n, steps = retrieval(a, a.top)
        res.update({"RETR10": heads, "RETR_score": {h: round(float(sc[int(h[1:].split("H")[0]), int(h.split("H")[1])]), 4) for h in heads},
                    "RETR_n_rows": n, "RETR_steps": steps})
        json.dump(res, open(out, "w"), indent=1)
        print("RETR10", heads, flush=True)
    st = json.load(open(R / "stage2_sets.json"))["STEER10"]
    for k in ("QRH10", "RETR10"):
        print(f"{k} overlap with STEER10: {sorted(set(res[k]) & set(st))}")


if __name__ == "__main__":
    main()
