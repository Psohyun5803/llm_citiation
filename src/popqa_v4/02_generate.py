"""Greedy generation in the ANALYSIS engine (TransformerLens, fp16, batch 1, KV cache), resumable.

Stores prompt ids, generated ids, source token spans, and a teacher-forced check: one full
forward over prompt+response, does argmax reproduce every generated token up to (and including)
the citation digit? (tf_ok). Rows with tf_ok are exactly reproducible by later analyses.

  CUDA_VISIBLE_DEVICES=GPU-... venv/bin/python src/popqa_v4/02_generate.py \
      --instances data/popqa_v4/pilot_instances.jsonl --variant raw --out data/popqa_v4/pilot_gen_raw.jsonl
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import CIT_RE, build_prompt, label  # noqa: E402

ROOT = HERE.parent.parent


def load_p2():
    s = importlib.util.spec_from_file_location("p2", ROOT / "src/popqa_pilot/07_phase2_decision_state.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--variant", choices=["raw", "chat"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-stop-at-citation", dest="stop_at_citation", action="store_false")
    a = ap.parse_args()

    import torch
    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as HookedTransformerKeyValueCache
    torch.set_grad_enabled(False)
    p2 = load_p2()
    model = p2.load_model(a.device)
    tok = model.tokenizer
    eos = {tok.convert_tokens_to_ids(t) for t in ("<|end_of_text|>", "<|eot_id|>", "<|im_end|>", "<|endoftext|>")
           if t in tok.get_vocab()} | {tok.eos_token_id}

    rows = [json.loads(l) for l in open(a.instances)]
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    done = {json.loads(l)["instance_key"] for l in open(out)} if out.exists() else set()
    f = open(out, "a")
    t0 = time.time()
    for n, inst in enumerate(rows):
        if inst["instance_key"] in done:
            continue
        ids, spans = build_prompt(tok, inst, a.variant)
        x = torch.tensor([ids], device=model.cfg.device)
        cache = HookedTransformerKeyValueCache.init_cache(model.cfg, model.cfg.device, 1)
        logits = model(x, past_kv_cache=cache)
        gen = []
        for _ in range(a.max_new_tokens):
            nxt = int(logits[0, -1].argmax())
            if nxt in eos:
                break
            gen.append(nxt)
            if a.stop_at_citation and CIT_RE.search(tok.decode(gen[-4:]) if len(gen) >= 1 else ""):
                break                                   # analysis only needs the response up to the first [k]
            logits = model(torch.tensor([[nxt]], device=model.cfg.device), past_kv_cache=cache)
        text = tok.decode(gen)
        lab = label(text, inst)
        # teacher-forced full forward: does argmax reproduce the response up to the citation digit?
        tf_ok, tf_first_mismatch, cit_tok = None, None, None
        if gen:
            full = torch.tensor([ids + gen], device=model.cfg.device)
            am = model(full)[0, len(ids) - 1: len(ids) + len(gen) - 1].argmax(-1).tolist()
            mism = [i for i, (p, g) in enumerate(zip(am, gen)) if p != g]
            tf_first_mismatch = mism[0] if mism else None
            if lab["cit_char"] is not None:
                # index (within gen) of the token holding the citation digit
                for i in range(len(gen)):
                    # decode the prefix (per-token decode drops SentencePiece leading spaces, e.g. Mistral)
                    if len(tok.decode(gen[: i + 1])) > lab["cit_char"] + 1:
                        cit_tok = i
                        break
            limit = cit_tok if cit_tok is not None else len(gen) - 1
            tf_ok = tf_first_mismatch is None or tf_first_mismatch > limit
        f.write(json.dumps({**{k: inst[k] for k in ("instance_key", "id", "evidence_position", "split", "relation")},
                            "variant": a.variant, "text": text, **lab, "prompt_ids": ids, "gen_ids": gen,
                            "spans": spans, "cit_tok": cit_tok, "tf_ok": tf_ok, "tf_first_mismatch": tf_first_mismatch}) + "\n")
        if n % 50 == 0:
            f.flush()
            el = time.time() - t0
            print(f"  {n + 1}/{len(rows)}  {el / 60:.1f} min", flush=True)
    f.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
