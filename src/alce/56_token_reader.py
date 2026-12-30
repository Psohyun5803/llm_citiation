"""Per-token source attention over the whole base response (teacher forcing), for a multi-citation rule.

For every base response of the HotpotQA multi-citation runs (46_hotpot_multicite.py; 9 paragraphs for all models,
10 for Llama) and of the 9-source NQ runs (44_litm_steer.py), the prompt + the response text are run in one pass,
and at every response token the attention of three head groups to each source span is summed and normalised
over sources (as the reader share at a bracket):
  CITE3 (reader heads at ' [')   PRE3 (reader heads before the answer)   STEER10 (movers)
Output per row: response tokens and, per group, a [T, K] share matrix (3 decimals).

  CUDA_VISIBLE_DEVICES=0 CITE_MODEL_ID=... CITE_DTYPE=... V4_RES=results/v4 \
      venv/bin/python src/alce/56_token_reader.py --tag llama --sets hotpot9,hotpot10,nq9
Resumable (rows already written are skipped).
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
sys.path.insert(0, str(ROOT / "src/popqa_v4"))
import common as cm  # noqa: E402

OUT = ROOT / "results/token_reader"


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def parse(n):
    return tuple(int(x) for x in n[1:].split("H"))


def items(a, lt, hm):
    """(set name, instance, base text, multi-citation instruction?)"""
    for s in a.sets.split(","):
        if s in ("hotpot9", "hotpot10"):
            nd = 9 if s == "hotpot9" else 10
            d = ROOT / (f"results/hotpot9/{a.tag}" if nd == 9 else "results/hotpot_multicite")
            insts = {x["instance_key"]: x for x in lt.load_hotpot(nd)}
            for f in sorted(glob.glob(str(d / "hotpot_multi.*.jsonl"))):
                for l in open(f):
                    x = json.loads(l)
                    yield s, insts[x["instance_key"]], x["resp"]["base"]["text"], True
        elif s == "nq9":
            for g in (0, 4, 8):
                insts = {x["instance_key"]: x for x in lt.load_instances(9, g)}
                for f in sorted(glob.glob(str(ROOT / f"results/litm9/{a.tag}/nq9g{g}.*.jsonl"))):
                    for l in open(f):
                        x = json.loads(l)
                        yield f"nq9g{g}", insts[x["instance_key"]], x["text"], False


def run(a):
    import torch
    torch.set_grad_enabled(False)
    from transformer_lens import HookedTransformer
    import transformer_lens.loading_from_pretrained as _lp
    lt = mod("lt", "src/alce/44_litm_steer.py")
    hm = mod("hm", "src/alce/46_hotpot_multicite.py")
    p2 = mod("p2", "src/popqa_pilot/07_phase2_decision_state.py")
    if p2.MODEL_ID not in _lp.OFFICIAL_MODEL_NAMES:
        _lp.OFFICIAL_MODEL_NAMES.append(p2.MODEL_ID)
        _lp.MODEL_ALIASES[p2.MODEL_ID] = []
    model = HookedTransformer.from_pretrained_no_processing(p2.MODEL_ID, dtype=p2.model_dtype(), device="cuda",
                                                            n_ctx=8192)
    model.eval()
    tok = model.tokenizer
    cite3, pre3 = cm.reader_heads()
    steer = [parse(n) for n in json.load(open(R / "stage2_sets.json"))["STEER10"]]
    groups = {"CITE3": cite3, "PRE3": pre3, "STEER10": steer}
    if a.ctl:   # controls: same-layer random heads (19_mover_necessity RANDM_0) and the mean over every head
        nec = mod("nec", "src/popqa_v4/19_mover_necessity.py")
        L, H = model.cfg.n_layers, model.cfg.n_heads
        groups = {"RANDM_0": nec.head_sets(L, H)["RANDM_0"], "ALLH": [(l, h) for l in range(L) for h in range(H)]}
    layers = sorted({l for g in groups.values() for l, _ in g})
    base_instr = cm.INSTR
    out_dir = OUT / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    files, done = {}, {}
    t0, n = time.time(), 0
    for sname, inst, text, multi in items(a, lt, hm):
        if a.limit and n >= a.limit:
            break
        if sname not in files:
            p = out_dir / (f"{sname}_ctl.jsonl" if a.ctl else f"{sname}.jsonl")
            done[sname] = cm.done_keys(p)
            files[sname] = open(p, "a")
        if inst["instance_key"] in done[sname]:
            continue
        cm.INSTR = hm.MULTI_INSTR if multi else base_instr
        ids, spans = cm.build_prompt(tok, inst, "chat")
        rid = tok.encode(text, add_special_tokens=False) if text else []
        if not rid:
            files[sname].write(json.dumps({"instance_key": inst["instance_key"], "skip": "empty"}) + "\n")
            continue
        P = len(ids)
        seq = torch.tensor([ids + rid], device="cuda")
        cap = {}

        K = len(inst["sources"])

        def mk(l):
            def fn(pat, hook):   # row i = the query position that predicts token i; keep per-source sums [H, T, K]
                q = pat[0, :, P - 1: P - 1 + len(rid)]
                cap[l] = torch.stack([q[:, :, spans[k][0]:spans[k][1]].sum(-1) for k in range(1, K + 1)], -1).float()
                return pat
            return fn
        model.run_with_hooks(seq, fwd_hooks=[(f"blocks.{l}.attn.hook_pattern", mk(l)) for l in layers])
        rec = {"instance_key": inst["instance_key"], "tokens": [tok.decode([t]) for t in rid]}
        for gname, heads in groups.items():
            M = torch.stack([cap[l][h] for l, h in heads]).mean(0)   # [T, K], as before: raw sums averaged, then normalised
            M = M / M.sum(-1, keepdim=True).clamp_min(1e-8)
            rec[gname] = [[round(float(v), 3) for v in row] for row in M]
        files[sname].write(json.dumps(rec) + "\n")
        n += 1
        if n % 200 == 0:
            for f in files.values():
                f.flush()
            print(f"  {n} rows  {(time.time() - t0) / 60:.1f} min", flush=True)
    for f in files.values():
        f.close()
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", default="hotpot9,nq9")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: stop after N new rows")
    ap.add_argument("--ctl", action="store_true", help="control head groups (RANDM_0, ALLH) -> <set>_ctl.jsonl")
    run(ap.parse_args())
