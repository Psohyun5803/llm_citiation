"""Extract source-attention features at every judged citation in the ALCE-ASQA generations.

For each answer: one forward pass (TransformerLens, fp16) on prompt + " " + answer.
For each judged citation marker "[k]" in the answer, at the token right before the
digit k:
  raw[l, h, j]  attention of head (l, h) summed over the token span of test document j
                (j = 1..5; only the test question's documents, not the in-context demos)
  p_digits      softmax restricted to the digit tokens 1..5 at that position
  agree         argmax of p_digits == k (the forward pass reproduces the citation)
Saves every head so other head sets can be checked offline.

  venv/bin/python src/alce/32_alce_extract.py --device cuda:0
"""

import argparse
import importlib.util
import json
import os
import re
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
_s = importlib.util.spec_from_file_location("p2", ROOT / "src/popqa_pilot/07_phase2_decision_state.py")
p2 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p2)
_j = importlib.util.spec_from_file_location("j31", Path(__file__).with_name("31_alce_judge.py"))
j31 = importlib.util.module_from_spec(_j)
_j.loader.exec_module(j31)
CITE = re.compile(r"\[(\d+)\]")


def doc_char_spans(prompt, question, n):
    """Char spans of the n test documents: from 'Document [k]' to the next one / '\\nAnswer:'."""
    qpos = prompt.rindex(f"Question: {question}")
    starts = [prompt.index(f"Document [{k}]", qpos) for k in range(1, n + 1)]
    end = prompt.index("\nAnswer:", starts[-1])
    return [(starts[i], starts[i + 1] if i + 1 < n else end) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=str(ROOT / "data/alce/asqa_llama_generations.jsonl"))
    ap.add_argument("--labels", default=str(ROOT / "data/alce/asqa_citations_labeled.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/alce/asqa_attn.npz"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-ctx", type=int, default=4096)
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    gens = {json.loads(l)["sample_id"]: json.loads(l) for l in open(args.gen)}
    labels = {}
    for l in open(args.labels):
        r = json.loads(l)
        labels[(r["sample_id"], r["sent_idx"], r["occurrence_in_sentence"])] = r

    # ALCE prompts (2 demos x 5 docs + 5 docs) are ~3k tokens; TransformerLens defaults Llama to n_ctx 2048
    from transformer_lens import HookedTransformer
    model = HookedTransformer.from_pretrained_no_processing(p2.MODEL_ID, dtype=torch.float16, device=args.device,
                                                           n_ctx=args.n_ctx)
    model.eval()
    tok = model.tokenizer
    L, H = model.cfg.n_layers, model.cfg.n_heads
    ND = 5
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[0] for k in range(1, ND + 1)]

    recs, RAW, PD = [], [], []
    n_skip = 0
    for gi, (sid, g) in enumerate(gens.items()):
        ans, prompt = g["generated_text"], g["prompt"]
        # locate every judged marker: sentence offsets in the answer, then marker offsets
        cur, targets = 0, []
        for si, s in enumerate(j31.split_sentences(ans)):
            off = ans.find(s, cur)
            if off < 0:
                continue
            cur = off + len(s)
            for occ, m in enumerate(CITE.finditer(s)):
                key = (sid, si, occ)
                if key in labels:
                    targets.append((key, off + m.start() + 1))  # char index of the digit in the answer
        if not targets:
            continue
        full = prompt + " " + ans
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]

        def tok_at(ch):
            return next((i for i, (a, b) in enumerate(offs) if a <= ch < b), None)
        spans = []
        for a, b in doc_char_spans(prompt, g["question"], ND):
            ta = tok_at(a)
            tb = next((i for i, (x, y) in enumerate(offs) if x >= b), len(ids))
            spans.append((ta, tb))
        tpos, keep = [], []
        for key, dch in targets:
            ti = tok_at(len(prompt) + 1 + dch)
            if ti is None or ti == 0 or tok.decode([ids[ti]]).strip() != str(labels[key]["cited_position"]):
                n_skip += 1
                continue
            tpos.append(ti - 1)
            keep.append(key)
        if not keep:
            continue
        ind = torch.zeros(ND, len(ids), device=model.cfg.device)
        for j, (a, b) in enumerate(spans):
            ind[j, a:b] = 1
        tp = torch.tensor(tpos, device=model.cfg.device)
        cap = {}

        def mk(l):
            def hook(pat, hook):
                cap[l] = torch.einsum("hts,js->thj", pat[0][:, tp, :].float(), ind).cpu().numpy()  # [t, H, 5]
                return pat
            return hook
        with torch.no_grad():
            logits = model.run_with_hooks(torch.tensor([ids], device=model.cfg.device),
                                          fwd_hooks=[(f"blocks.{l}.attn.hook_pattern", mk(l)) for l in range(L)])
            pd = torch.softmax(logits[0, tp][:, digit_ids].float(), -1).cpu().numpy()
        del logits
        raw = np.stack([cap[l] for l in range(L)], 1)  # [t, L, H, 5]
        for i, key in enumerate(keep):
            r = labels[key]
            recs.append({"sample_id": key[0], "sent_idx": key[1], "occ": key[2], "cited": r["cited_position"],
                         "outcome": r["citation_outcome"], "n_markers": r["n_markers_in_sentence"],
                         "supported_by": r["supported_by"]})
            RAW.append(raw[i].astype(np.float32))
            PD.append(pd[i])
        if gi % 100 == 0:
            print(f"  {gi + 1}/{len(gens)} answers, {len(recs)} citations, skipped {n_skip}", flush=True)

    RAW, PD = np.stack(RAW), np.stack(PD)
    cited = np.array([r["cited"] for r in recs])
    agree = PD.argmax(1) + 1 == cited
    np.savez_compressed(args.out, raw=RAW, p_digits=PD, cited=cited, agree=agree,
                        outcome=np.array([r["outcome"] for r in recs]), occ=np.array([r["occ"] for r in recs]),
                        n_markers=np.array([r["n_markers"] for r in recs]),
                        sample_id=np.array([r["sample_id"] for r in recs]),
                        supported_by=np.array([json.dumps(r["supported_by"]) for r in recs]))
    print(f"{len(recs)} citations extracted ({n_skip} markers skipped: digit token not found); "
          f"forward reproduces the cited digit: {agree.mean():.3f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
