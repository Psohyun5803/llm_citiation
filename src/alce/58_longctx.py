"""Long-context citation correction: NQ with 20 documents (Lost in the Middle), all four models.

Unlike 44_litm_steer.py this script never reads the citation number from the next-token logits, so it works for
models that write numbers >= 10 as two tokens (Qwen, Mistral, Gemma): the base response is generated greedily,
the citation is parsed from the text, and at every ' [' the reader heads' (CITE3) source shares are recorded
(the same signal as in 44; the correction rule is a rewrite of the cited number, which in the single-citation
setting equals steering, see report 6). The PRE3 shares at the last prompt token are recorded too.

  CUDA_VISIBLE_DEVICES=0 CITE_MODEL_ID=... CITE_DTYPE=... V4_RES=results/v4_qwen \
      venv/bin/python src/alce/58_longctx.py --tag qwen --files 20:0,20:9,20:19 --limit 1000
Output results/longctx/<tag>/nq{ndoc}g{gold}.jsonl (resumable).
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
sys.path.insert(0, str(ROOT / "src/popqa_v4"))
import common as cm  # noqa: E402


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def run(a):
    import torch
    torch.set_grad_enabled(False)
    from transformer_lens import HookedTransformer
    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as KVC
    import transformer_lens.loading_from_pretrained as _lp
    lt = mod("lt", "src/alce/44_litm_steer.py")
    p2 = mod("p2", "src/popqa_pilot/07_phase2_decision_state.py")
    if p2.MODEL_ID not in _lp.OFFICIAL_MODEL_NAMES:
        _lp.OFFICIAL_MODEL_NAMES.append(p2.MODEL_ID)
        _lp.MODEL_ALIASES[p2.MODEL_ID] = []
    model = HookedTransformer.from_pretrained_no_processing(p2.MODEL_ID, dtype=p2.model_dtype(), device=os.environ.get("LC_DEVICE", "cuda"),
                                                            n_ctx=8192)
    model.eval()
    tok = model.tokenizer
    cite3, pre3 = cm.reader_heads()

    def by_layer(heads):
        g = {}
        for l, h in heads:
            g.setdefault(l, []).append(h)
        return g
    bracket = {i for i in range(len(tok)) if tok.decode([i]).strip() == "["}
    stop = {tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<end_of_turn>")
                                 if t in tok.get_vocab()}
    out_dir = ROOT / "results/longctx" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    def shares(cap, heads, spans, K):
        raw = np.array([[cap[l][hs_i, spans[k][0]:spans[k][1]].sum().item() for k in range(1, K + 1)]
                        for l, hs in by_layer(heads).items() for hs_i in range(len(hs))])
        P = raw / np.maximum(raw.sum(-1, keepdims=True), 1e-8)
        return [round(float(x), 4) for x in P.mean(0)]

    def hooks(heads, cap):
        def mk(l, hs):
            def fn(pat, hook):
                cap[l] = pat[0, hs, -1].float()
                return pat
            return fn
        return [(f"blocks.{l}.attn.hook_pattern", mk(l, hs)) for l, hs in by_layer(heads).items()]

    for fs in a.files.split(","):
        ndoc, gold = (int(x) for x in fs.split(":"))
        setting = f"nq{ndoc}g{gold}"
        insts = lt.load_instances(ndoc, gold)[: a.limit]
        out_p = out_dir / f"{setting}.jsonl"
        done = cm.done_keys(out_p)
        f = open(out_p, "a")
        t0, n = time.time(), 0
        for inst in insts:
            if inst["instance_key"] in done:
                continue
            ids, spans = cm.build_prompt(tok, inst, "chat")
            K = len(inst["sources"])
            cache = KVC.init_cache(model.cfg, model.cfg.device, 1)
            cap = {}
            lg = model.run_with_hooks(torch.tensor([ids], device=model.cfg.device), past_kv_cache=cache, fwd_hooks=hooks(pre3, cap))
            pre_share = shares(cap, pre3, spans, K)
            gen, events = [], []
            for _ in range(a.max_new):
                nxt = int(lg[0, -1].argmax().item())
                if nxt in stop:
                    break
                gen.append(nxt)
                inp = torch.tensor([[nxt]], device=model.cfg.device)
                if nxt in bracket:
                    cap = {}
                    lg = model.run_with_hooks(inp, past_kv_cache=cache, fwd_hooks=hooks(cite3, cap))
                    events.append({"tok_idx": len(gen), "share": shares(cap, cite3, spans, K)})
                else:
                    lg = model(inp, past_kv_cache=cache)
            text = tok.decode(gen).strip()
            lab = lt.label(text, inst)
            f.write(json.dumps({"instance_key": inst["instance_key"], "ndoc": ndoc, "gold_at": gold,
                                "evidence_position": inst["evidence_position"], "text": text, "label": lab,
                                "events": events, "pre_share": pre_share}, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                f.flush()
                print(f"  {setting}: {n}  {(time.time() - t0) / 60:.1f} min", flush=True)
        f.close()
        print(f"finished {setting}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--files", default="20:0,20:9,20:19")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--max-new", type=int, default=100)
    run(ap.parse_args())
