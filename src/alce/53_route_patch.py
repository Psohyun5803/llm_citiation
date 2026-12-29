"""Reader -> mover handoff: is the reader's target carried into the mover heads' QUERY at the citation bracket?

Rows (from the 9-source NQ runs of 44_litm_steer.py, $LITM_OUT, all three gold positions):
  A  handoff failure : MISATTRIBUTION and the reader target (CITE3 argmax) == gold document
  B  reading failure : MISATTRIBUTION and the reader target != gold document (capped)
  C  correct         : CORRECT (sampled)
For each row the base response is regenerated greedily up to its first ' [' (no KV cache afterwards: the prefix
is run in one pass). a = reader target; b = cited source if != a, else the source the movers attend most besides a.

1. Mover attention: mover (STEER10) attention mass on every source at the bracket.
2. Score attribution: every mover's pre-softmax score at the bracket is linear in its query, and its query is linear
   in the residual stream (RMS scale frozen). The residual is split into embed, each attention head's output
   (z @ W_O), each MLP and the biases; each component's push toward a over b is
   sum_j w_j(a) s_c(j) - sum_j w_j(b) s_c(j)   (w = within-source softmax of the base scores: first-order change of
   the log attention mass on the source). Summed over the 10 movers; checked against the real query.
3. Path patching (frozen RMS scale, only the readers' direct path into the movers' queries at the bracket; a reader
   can only reach a mover in a later layer):
     abl:CITE3      remove that path                 (necessity: does a C row keep its citation?)
     abl:RANDC      the same for random heads of the readers' layers (control)
     knock:CITE3    zero the readers' output at the bracket (every downstream path)
     amp:CITE3:<a>  multiply that path by a          (sufficiency: does an A row switch to its target?)
     same with READ6 = CITE3 + PRE3.

  CUDA_VISIBLE_DEVICES=1 CITE_MODEL_ID=... V4_RES=results/v4 LITM_OUT=results/litm9/llama \
      venv/bin/python src/alce/53_route_patch.py --tag llama
  venv/bin/python src/alce/53_route_patch.py --tag llama --summary
Resumable (rows already written are skipped). Gemma-2 (post-attention norm) is refused: z @ W_O is not its residual
contribution.
"""
import argparse
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
R = ROOT / os.environ.get("V4_RES", "results/v4")
LITM = ROOT / os.environ.get("LITM_OUT", "results/litm9/llama")
sys.path.insert(0, str(ROOT / "src/popqa_v4"))
import common as cm  # noqa: E402

AMPS = (2.0, 4.0, 8.0)


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def parse(n):
    return tuple(int(x) for x in n[1:].split("H"))


def pick_rows(a, lt):
    rows = []
    for g in (0, 4, 8):
        insts = {x["instance_key"]: x for x in lt.load_instances(9, g)}
        recs = [json.loads(l) for p in sorted(LITM.glob(f"nq9g{g}.*.jsonl")) for l in open(p)]
        A, B, C = [], [], []
        for r in recs:
            if not r["events"]:
                continue
            o, e = r["label"]["base"]["outcome"], r["events"][0]
            if o == "MISATTRIBUTION":
                (A if e["target"] == r["evidence_position"] else B).append(r)
            elif o == "CORRECT":
                C.append(r)
        rng = random.Random(f"route{g}")
        rng.shuffle(B)
        rng.shuffle(C)
        for grp, lst in (("A", A), ("B", B[: a.n_b]), ("C", C[: a.n_c])):
            for r in lst:
                rows.append((grp, f"nq9g{g}", r, insts[r["instance_key"]]))
    return rows


def run(a):
    import torch
    torch.set_grad_enabled(False)
    from transformer_lens import HookedTransformer
    from transformer_lens.cache.key_value_cache import TransformerLensKeyValueCache as KVC
    import transformer_lens.loading_from_pretrained as _lp
    lt = mod("lt", "src/alce/44_litm_steer.py")
    p2 = mod("p2", "src/popqa_pilot/07_phase2_decision_state.py")
    if "gemma" in p2.MODEL_ID.lower():
        raise SystemExit("Gemma-2: post-attention norm, z @ W_O is not the residual contribution (not supported)")
    if p2.MODEL_ID not in _lp.OFFICIAL_MODEL_NAMES:
        _lp.OFFICIAL_MODEL_NAMES.append(p2.MODEL_ID)
        _lp.MODEL_ALIASES[p2.MODEL_ID] = []
    model = HookedTransformer.from_pretrained_no_processing(p2.MODEL_ID, dtype=p2.model_dtype(), device=os.environ.get("ROUTE_DEVICE", "cuda"),
                                                            n_ctx=8192)
    model.eval()
    cfg = model.cfg
    L, H = cfg.n_layers, cfg.n_heads
    cite3, pre3 = cm.reader_heads()
    movers = [parse(n) for n in json.load(open(R / "stage2_sets.json"))["STEER10"]]
    rng = random.Random(7)
    excl = set(cite3) | set(pre3) | set(movers)
    randc = [(l, rng.choice([h for h in range(H) if (l, h) not in excl])) for l, _ in cite3]
    read6 = list(dict.fromkeys(cite3 + pre3))
    SETS = {"CITE3": cite3, "READ6": read6, "RANDC": randc}
    mlayers = sorted({l for l, _ in movers})
    mby = {l: [h for ll, h in movers if ll == l] for l in mlayers}
    print(f"CITE3 {cite3}  PRE3 {pre3}  RANDC {randc}\nmovers {movers}", flush=True)
    for nm in ("CITE3", "READ6"):
        reach = [(r, m) for r in SETS[nm] for m in movers if r[0] < m[0]]
        print(f"  {nm}: {len(reach)} reader->mover pairs with reader layer < mover layer; movers reached: "
              f"{sorted({m for _, m in reach})}", flush=True)

    tok = model.tokenizer
    bracket = {i for i in range(len(tok)) if tok.decode([i]).strip() == "["}
    stop = {tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>")
                                 if t in tok.get_vocab()}
    K = 9
    digit_ids = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(1, K + 1)]
    W_O = [model.blocks[l].attn.W_O.float() for l in range(L)]          # [H, d_head, d_model]
    b_O = [model.blocks[l].attn.b_O.float() for l in range(L)]
    W_Q = {l: model.blocks[l].attn.W_Q[mby[l]].float() for l in mlayers}  # [h, d_model, d_head]
    w_ln = {l: model.blocks[l].ln1.w.float() for l in mlayers}
    rep = H // (cfg.n_key_value_heads or H)
    # component names: embed, L{l}H{h} for all l < max mover layer, MLP{l}, bias
    top = max(mlayers)
    names = ["embed"] + [f"L{l}H{h}" for l in range(top) for h in range(H)] + [f"MLP{l}" for l in range(top)] + ["biasO"]
    idx_head = lambda l, h: 1 + l * H + h  # noqa: E731
    idx_mlp = lambda l: 1 + top * H + l    # noqa: E731

    out_dir = ROOT / "results/route_patch" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / ("rows_up.jsonl" if a.stage == "up" else "rows.jsonl")
    done = cm.done_keys(out_p)
    rows = [r for r in pick_rows(a, lt) if r[2]["instance_key"] not in done]
    if a.stage == "up":   # heads chosen on the C rows of the selection half: test C rows only on the other half
        up = json.load(open(out_dir / "upstream_sets.json"))
        UPS = {k: [tuple(x) for x in v] for k, v in up["sets"].items()}
        SETS.update(UPS)
        rows = [r for r in rows if not (r[0] == "C" and in_sel(r[2]["instance_key"]))]
        print(f"stage up: sets {UPS}", flush=True)
    print(f"{len(rows)} rows to do ({len(done)} done)", flush=True)
    f = open(out_p, "a")
    t0 = time.time()
    for n, (grp, setting, rec, inst) in enumerate(rows, 1):
        ids, spans = cm.build_prompt(tok, inst, "chat")
        cache = KVC.init_cache(cfg, cfg.device, 1)
        lg = model(torch.tensor([ids], device=cfg.device), past_kv_cache=cache)
        gen = []
        for _ in range(100):
            nxt = int(lg[0, -1].argmax().item())
            if nxt in stop:
                break
            gen.append(nxt)
            if nxt in bracket:
                break
            lg = model(torch.tensor([[nxt]], device=cfg.device), past_kv_cache=cache)
        del cache
        if not gen or gen[-1] not in bracket:
            f.write(json.dumps({"instance_key": rec["instance_key"], "group": grp, "skip": "no bracket"}) + "\n")
            continue
        seq = torch.tensor([ids + gen], device=cfg.device)
        T = seq.shape[1]
        st = {}

        def keep(name, fn):
            def h(x, hook):
                st[name] = fn(x)
                return x
            return h
        hooks = [("hook_embed", keep("embed", lambda x: x[0, -1].float()))]
        for l in range(L):
            hooks += [(f"blocks.{l}.attn.hook_z", keep(f"z{l}", lambda x: x[0, -1].float())),
                      (f"blocks.{l}.hook_mlp_out", keep(f"mlp{l}", lambda x: x[0, -1].float()))]
        for l in mlayers:
            hooks += [(f"blocks.{l}.ln1.hook_scale", keep(f"sc{l}", lambda x: x[0, -1].float())),
                      (f"blocks.{l}.attn.hook_q", keep(f"q{l}", lambda x: x[0, -1].float())),
                      (f"blocks.{l}.attn.hook_rot_k", keep(f"k{l}", lambda x: x[0].float())),
                      (f"blocks.{l}.attn.hook_attn_scores", keep(f"s{l}", lambda x: x[0, :, -1].float())),
                      (f"blocks.{l}.attn.hook_pattern", keep(f"p{l}", lambda x: x[0, :, -1].float()))]
        lg = model.run_with_hooks(seq, fwd_hooks=hooks)
        base = int(torch.argmax(lg[0, -1, digit_ids]).item()) + 1

        def mass(l, h, pat):
            return torch.stack([pat[h, spans[k][0]:spans[k][1]].sum() for k in range(1, K + 1)])
        M = torch.stack([mass(l, h, st[f"p{l}"]) for l, h in movers])        # [10, K]
        Mm = M.mean(0)
        tgt = rec["events"][0]["target"]
        aa = tgt
        bb = base if base != aa else int(torch.argmax(torch.where(torch.arange(1, K + 1, device=Mm.device) == aa,
                                                                  -1.0, Mm)).item()) + 1
        # ---- attribution
        comps = torch.zeros(len(names), cfg.d_model, device=cfg.device)
        comps[0] = st["embed"]
        for l in range(top):
            comps[idx_head(l, 0): idx_head(l, 0) + H] = torch.einsum("hd,hdm->hm", st[f"z{l}"], W_O[l])
            comps[idx_mlp(l)] = st[f"mlp{l}"]
        comps[-1] = sum(b_O[l] for l in range(top))
        push = torch.zeros(len(names), device=cfg.device)
        per_mover, recon = {}, []
        for l in mlayers:
            hs = mby[l]
            nl = 1 + l * H                                            # components upstream of layer l
            upto = list(range(nl)) + [idx_mlp(x) for x in range(l)] + [len(names) - 1]
            if l < top:   # biasO of layers >= l must not count
                bias_l = sum(b_O[x] for x in range(l)) if l > 0 else torch.zeros(cfg.d_model, device=cfg.device)
            C = comps[upto].clone()
            if l < top:
                C[-1] = bias_l
            Xn = C / st[f"sc{l}"] * w_ln[l]                          # frozen RMS scale
            qc = torch.einsum("cm,hmd->chd", Xn, W_Q[l])              # [c, h, d_head]
            qsum = qc.sum(0) + model.blocks[l].attn.b_Q[hs].float()
            recon.append(float((qsum - st[f"q{l}"][hs]).norm() / st[f"q{l}"][hs].norm()))
            qr = model.blocks[l].attn.apply_rotary(qc[:, None].to(cfg.dtype), T - 1)[:, 0].float()  # [c, h, d]
            kr = st[f"k{l}"]                                          # [T, n_kv, d]
            sc_base = st[f"s{l}"]                                     # [H, T]
            for j, h in enumerate(hs):
                kh = kr[:, h // rep]
                def wts(k):
                    s0, s1 = spans[k]
                    return torch.softmax(sc_base[h, s0:s1], 0), s0, s1
                wa, a0, a1 = wts(aa)
                wb, b0_, b1 = wts(bb)
                ka = (wa[:, None] * kh[a0:a1]).sum(0)
                kb = (wb[:, None] * kh[b0_:b1]).sum(0)
                pc = (qr[:, j] @ (ka - kb)) / model.blocks[l].attn.attn_scale
                full = torch.zeros(len(names), device=cfg.device)
                full[upto] = pc
                push += full
                per_mover[f"L{l}H{h}"] = round(float(pc.sum()), 3)
        # ---- path patching via the movers' queries
        qread = {}

        def q_delta(heads, l):
            """direct contribution of `heads` (layer < l) to the queries of layer-l movers, pre-rotation."""
            v = torch.zeros(cfg.d_model, device=cfg.device)
            for (rl, rh) in heads:
                if rl < l:
                    v = v + st[f"z{rl}"][rh] @ W_O[rl][rh]
            Xn = v / st[f"sc{l}"] * w_ln[l]
            return torch.einsum("m,hmd->hd", Xn, W_Q[l])

        def run_q(heads, coef):
            hk = []
            for l in mlayers:
                dq = q_delta(heads, l)
                if float(dq.abs().sum()) == 0:
                    continue

                def fn(q, hook, l=l, dq=dq):
                    q[0, -1, mby[l]] += (coef * dq).to(q.dtype)
                    return q
                hk.append((f"blocks.{l}.attn.hook_q", fn))
            capm = {}
            for l in mlayers:
                hk.append((f"blocks.{l}.attn.hook_pattern", keep(f"pp{l}", lambda x: x[0, :, -1].float())))
            lo = model.run_with_hooks(seq, fwd_hooks=hk)
            Mx = torch.stack([mass(l, h, st[f"pp{l}"]) for l, h in movers]).mean(0)
            return int(torch.argmax(lo[0, -1, digit_ids]).item()) + 1, round(float(Mx[aa - 1]), 4)

        def knock(heads):
            by = {}
            for l, h in heads:
                by.setdefault(l, []).append(h)
            hk = []
            for l, hs in by.items():
                def fn(z, hook, hs=hs):
                    z[0, -1, hs] = 0
                    return z
                hk.append((f"blocks.{l}.attn.hook_z", fn))
            lo = model.run_with_hooks(seq, fwd_hooks=hk)
            return int(torch.argmax(lo[0, -1, digit_ids]).item()) + 1

        cond = {}
        if a.stage == "up":
            for nm in UPS:
                cond[f"abl:{nm}"] = run_q(SETS[nm], -1.0)
                cond[f"knock:{nm}"] = knock(SETS[nm])
                for al in (2.0, 4.0):
                    cond[f"amp:{nm}:{al:g}"] = run_q(SETS[nm], al - 1.0)
        for nm in (() if a.stage == "up" else ("CITE3", "READ6", "RANDC")):
            cond[f"abl:{nm}"] = run_q(SETS[nm], -1.0)
        for nm in (() if a.stage == "up" else ("CITE3", "READ6")):
            cond[f"knock:{nm}"] = knock(SETS[nm])
            for al in AMPS:
                cond[f"amp:{nm}:{al:g}"] = run_q(SETS[nm], al - 1.0)
        if a.stage != "up":
            cond["amp:RANDC:8"] = run_q(randc, 7.0)
        grp_push = {
            "CITE3": float(sum(push[idx_head(l, h)] for l, h in cite3 if l < top)),
            "PRE3": float(sum(push[idx_head(l, h)] for l, h in pre3 if l < top)),
            "movers_upstream": float(sum(push[idx_head(l, h)] for l, h in movers if l < top)),
            "all_heads": float(push[1: 1 + top * H].sum()),
            "mlp": float(push[1 + top * H: -1].sum()), "embed": float(push[0]), "biasO": float(push[-1]),
            "total": float(push.sum())}
        o = {"instance_key": rec["instance_key"], "setting": setting, "group": grp,
             "evidence_position": inst["evidence_position"], "rec_base": rec["events"][0]["base_digit"],
             "base": base, "a": aa, "b": bb, "mover_mass": [round(float(x), 4) for x in Mm],
             "q_recon_err": round(max(recon), 4), "push_groups": {k: round(v, 3) for k, v in grp_push.items()},
             "per_mover": per_mover, "push": [round(float(x), 3) for x in push], "cond": cond}
        f.write(json.dumps(o) + "\n")
        if n % 20 == 0:
            f.flush()
            print(f"  {n}/{len(rows)}  {(time.time() - t0) / 60:.1f} min  recon {o['q_recon_err']}", flush=True)
    f.close()
    json.dump(names, open(out_dir / "component_names.json", "w"))
    print("done", flush=True)


def in_sel(key):
    """selection half for choosing upstream heads (stable hash of the row key)"""
    import hashlib
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 2 == 0


def select(a, k=10):
    """UP+ / UP-: the k heads (not reader, not mover) with the largest mean push toward / away from the reader target
    in the movers' queries, on the C rows of the selection half; RANDUP: random heads of the same layers."""
    d = ROOT / "results/route_patch" / a.tag
    rows = [json.loads(l) for l in open(d / "rows.jsonl")]
    names = json.load(open(d / "component_names.json"))
    C = [r for r in rows if "skip" not in r and r["group"] == "C" and in_sel(r["instance_key"])]
    P = np.array([r["push"] for r in C]).mean(0)
    cite3, pre3 = cm.reader_heads()
    movers = {parse(n) for n in json.load(open(R / "stage2_sets.json"))["STEER10"]}
    excl = set(cite3) | set(pre3) | movers
    heads = [(i, parse(n)) for i, n in enumerate(names) if n.startswith("L") and parse(n) not in excl]
    order = sorted(heads, key=lambda x: -P[x[0]])
    upp, upn = [h for _, h in order[:k]], [h for _, h in order[::-1][:k]]
    H = max(h for _, (l, h) in heads) + 1
    rng = random.Random(11)
    used = excl | set(upp) | set(upn)
    rnd = []
    for l, _ in upp:
        c = rng.choice([h for h in range(H) if (l, h) not in used and (l, h) not in rnd])
        rnd.append((l, c))
    out = {"n_sel_rows": len(C), "sets": {"UPPOS": upp, "UPNEG": upn, "RANDUP": rnd},
           "mean_push": {f"L{l}H{h}": round(float(P[i]), 3) for i, (l, h) in heads if (l, h) in set(upp) | set(upn)}}
    json.dump(out, open(d / "upstream_sets.json", "w"), indent=1)
    print(json.dumps(out))


def summary(a):
    d = ROOT / "results/route_patch" / a.tag
    rows = [json.loads(l) for l in open(d / ("rows_up.jsonl" if a.stage == "up" else "rows.jsonl"))]
    rows = [r for r in rows if "skip" not in r]
    names = json.load(open(d / "component_names.json"))
    rs = np.random.default_rng(0)

    def ci(v):
        v = np.asarray(v, float)
        if len(v) == 0:
            return None
        bs = [v[rs.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    res = {"n_rows": len(rows), "base_matches_recorded": float(np.mean([r["base"] == r["rec_base"] for r in rows])),
           "max_q_recon_err": max(r["q_recon_err"] for r in rows), "groups": {}}
    print(f"rows {len(rows)}  base == recorded {res['base_matches_recorded']:.3f}  max q recon err {res['max_q_recon_err']}")
    for g in ("A", "B", "C"):
        G = [r for r in rows if r["group"] == g and r["base"] == r["rec_base"]]
        if not G:
            continue
        o = {"n": len(G)}
        o["mover_mass_a"] = ci([r["mover_mass"][r["a"] - 1] for r in G])
        o["mover_mass_b"] = ci([r["mover_mass"][r["b"] - 1] for r in G])
        o["movers_attend_a_more"] = ci([r["mover_mass"][r["a"] - 1] > r["mover_mass"][r["b"] - 1] for r in G])
        o["push"] = {k: ci([r["push_groups"][k] for r in G]) for k in G[0]["push_groups"]}
        P = np.array([r["push"] for r in G])
        mp = P.mean(0)
        o["top_toward_a"] = [(names[i], round(float(mp[i]), 3)) for i in np.argsort(-mp)[:8]]
        o["top_toward_b"] = [(names[i], round(float(mp[i]), 3)) for i in np.argsort(mp)[:8]]
        conds = list(G[0]["cond"])
        o["cond"] = {}
        for c in conds:
            dig = [r["cond"][c][0] if isinstance(r["cond"][c], list) else r["cond"][c] for r in G]
            o["cond"][c] = {"keeps_base": ci([x == r["base"] for x, r in zip(dig, G)]),
                            "cites_a": ci([x == r["a"] for x, r in zip(dig, G)]),
                            "cites_gold": ci([x == r["evidence_position"] for x, r in zip(dig, G)])}
        res["groups"][g] = o
        print(f"\n== group {g}  n {o['n']}")
        print(f"   mover mass a {o['mover_mass_a']}  b {o['mover_mass_b']}  P(a > b) {o['movers_attend_a_more']}")
        print("   push toward a over b: " + "  ".join(f"{k} {v[0]:+.2f}" for k, v in o["push"].items()))
        print(f"   top toward a: {o['top_toward_a']}")
        print(f"   top toward b: {o['top_toward_b']}")
        for c, v in o["cond"].items():
            print(f"   {c:16s} keeps {v['keeps_base'][0]:.3f}  cites a {v['cites_a'][0]:.3f}  gold {v['cites_gold'][0]:.3f}")
    json.dump(res, open(d / ("summary_up.json" if a.stage == "up" else "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="llama")
    ap.add_argument("--n-b", type=int, default=60, help="reading-failure rows per position")
    ap.add_argument("--n-c", type=int, default=100, help="correct rows per position")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N rows")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--select", action="store_true", help="choose upstream head sets from rows.jsonl")
    ap.add_argument("--stage", default="reader", choices=["reader", "up"],
                    help="up: patch the selected upstream sets (rows_up.jsonl)")
    a = ap.parse_args()
    if a.select:
        select(a)
    elif a.summary:
        summary(a)
    else:
        if a.limit:
            _pick = pick_rows

            def pick_rows(a_, lt_):  # noqa: F811
                return _pick(a_, lt_)[: a.limit]
        run(a)
