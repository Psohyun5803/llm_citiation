"""Source-ablation verification: does the answer actually come from a given source?

For each instance, with answer = the model's generated text up to the answer citation
(the "[" of the analysed marker):
  lp_full   = log P(answer | prompt with all 3 sources)
  lp_minus_k = log P(answer | prompt with source k's text emptied, label "[k]" kept)
  delta_k   = lp_full - lp_minus_k          (how much the answer relies on source k)
Summed over answer tokens (nats); the per-token mean is also stored.
Instances: those whose dominance D(c) (critical heads L13H18, L17H24, L13H1) is below
--tau-quantile of the TRAIN distribution, for --split train or test; instances whose
answer citation comes before any answer text cannot be verified and are marked so.
Uses the HF model (no hooks needed); resumable (one JSON line per instance).

  venv/bin/python src/popqa_pilot/35_source_ablation.py --split test --device cuda:0
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
_s = importlib.util.spec_from_file_location("p21", Path(__file__).with_name("21_head_selection.py"))
p21 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p21)
_t = importlib.util.spec_from_file_location("p2", Path(__file__).with_name("07_phase2_decision_state.py"))
p2 = importlib.util.module_from_spec(_t)
_t.loader.exec_module(p2)
CRIT = [(13, 18), (17, 24), (13, 1)]


def dominance(d):
    s = d["raw"] / np.maximum(d["A"][..., None], 1e-8)
    sh = np.mean([s[:, l, h] for l, h in CRIT], 0)
    c = d["cited"] - 1
    o = sh.copy()
    o[np.arange(len(c)), c] = -1
    return sh[np.arange(len(c)), c] - o.max(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--tau-quantile", type=float, default=0.20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-instances", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    out = Path(args.out or ROOT / f"results/full/source_ablation_{args.split}.jsonl")

    tr = p21.load("train")
    tau = float(np.quantile(dominance(tr), args.tau_quantile))
    d = tr if args.split == "train" else p21.load(args.split)
    D = dominance(d)
    flagged = {k: float(x) for k, x in zip(d["instance_key"], D) if x < tau}
    rows = [json.loads(l) for l in open(ROOT / f"data/popqa_full/llama_outcomes_v3_analysis_{args.split}.jsonl")]
    rows = [r for r in rows if r["instance_key"] in flagged]
    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["instance_key"])
            except json.JSONDecodeError:
                pass
    todo = [r for r in rows if r["instance_key"] not in done]
    print(f"tau (train {args.tau_quantile:.0%} quantile) = {tau:+.3f}; {args.split}: {len(rows)} flagged, "
          f"{len(done)} done, {len(todo)} to run", flush=True)

    tok = AutoTokenizer.from_pretrained(p2.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(p2.MODEL_ID, dtype=torch.bfloat16, device_map=args.device,
                                                 attn_implementation="sdpa")
    model.eval()
    f = open(out, "a")

    def prompt_of(r, drop=None):
        docs = [("" if drop == k else s) for k, s in enumerate(r["sources"], 1)]
        return p2.PROMPT_TEMPLATE.format(question=r["question"], doc1=docs[0], doc2=docs[1], doc3=docs[2])

    for b in range(0, len(todo), args.batch_instances):
        chunk = todo[b : b + args.batch_instances]
        seqs, meta = [], []
        for r in chunk:
            answer = r["generated_text"][: r["answer_citation"]["char_start"]].rstrip()
            if not answer.strip():
                f.write(json.dumps({"instance_key": r["instance_key"], "D": flagged[r["instance_key"]],
                                    "verifiable": False}) + "\n")
                continue
            for drop in (None, 1, 2, 3):
                pr = prompt_of(r, drop)
                n_p = len(tok(pr)["input_ids"])
                ids = tok(pr + " " + answer)["input_ids"]
                seqs.append(ids)
                meta.append((r, drop, n_p))
        if not seqs:
            continue
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.eos_token_id)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            att[i, : len(s)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits
        lp = {}
        for i, (r, drop, n_p) in enumerate(meta):
            n = len(seqs[i])
            pos = torch.arange(n_p - 1, n - 1, device=logits.device)       # positions predicting answer tokens
            tgt = ids[i, n_p:n].to(logits.device)
            ll = torch.log_softmax(logits[i, pos].float(), -1).gather(1, tgt[:, None]).squeeze(1)
            lp[(r["instance_key"], drop)] = (float(ll.sum()), int(len(tgt)))
        del logits
        for r in chunk:
            k = r["instance_key"]
            if (k, None) not in lp:
                continue
            full, ntok = lp[(k, None)]
            delta = [full - lp[(k, j)][0] for j in (1, 2, 3)]
            f.write(json.dumps({"instance_key": k, "D": flagged[k], "verifiable": True, "outcome": r["citation_outcome"],
                                "cited": r["cited_position"], "n_answer_tokens": ntok, "lp_full": full,
                                "delta": delta, "delta_per_token": [x / ntok for x in delta]}) + "\n")
        f.flush()
        if (b // args.batch_instances) % 100 == 0:
            print(f"  {b + len(chunk)}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
