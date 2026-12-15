"""Inference-time features of the ANSWER tokens (before the citation), to find a second axis
that separates FABRICATION (answer from parametric memory?) from MISATTRIBUTION (answer
taken from a source, wrong number). Everything is label-free and computable during
generation: one teacher-forced pass over prompt + the model's own greedy response (equal to
the generation-time computation) and, for PMI only, one short extra pass without sources.

Answer positions Q: generated tokens before the first "(" / "[" of the response (the answer
sentence), keeping only "novel" tokens (token id not in the question); a feature at answer
token i is read at position i-1 (the position that produced it).

Per instance:
  src_mass[l,h]  mean over Q of attention mass on the 3 source spans          (A)
  copy[l,h]      mean over Q of attention on source tokens equal to the produced token (B)
  dla_attn[l], dla_mlp[l]  direct logit attribution of each layer's attn / MLP output to
                 the produced token (centred unembedding, final-norm scale), mean over Q (C)
  lp_open, ent   mean log-prob / entropy of the produced tokens                (D')
  lp_closed      mean log-prob of the same answer text after a prompt WITHOUT sources;
                 pmi = lp_open - lp_closed                                     (E)
  lex            fraction of novel answer tokens whose id occurs in the sources (baseline)
"""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("p2", HERE / "07_phase2_decision_state.py")
p2 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p2)

CB_PROMPT = """You are given a question.
Question: {question}
Answer the question.
Answer:"""


def answer_cut(gen):
    last = list(p2.CITATION_RE.finditer(gen))[-1]
    tg = gen[: last.end()]
    cut = last.start()
    for ch in "([":
        i = tg.find(ch)
        if 0 <= i < cut:
            cut = i
    return cut


def first_sentence(t, cap=200):
    """Leading answer sentence of the text that follows the citation (citation-first responses)."""
    end = min(len(t), cap)
    for sep in (". ", ".\n", "\n", " [", " ("):
        i = t.find(sep, 1)
        if 0 < i < end:
            end = i
    return t[:end]


def build(tok, r, after=False):
    """after=False: answer = response text BEFORE the citation (default).
    after=True : citation-first responses ("[2] X was ..."): answer = first sentence AFTER the
                 citation, read from generated_text_full (still inference-time, after generation)."""
    inst = p2.build_instance(tok, r)
    if inst is None:
        return None
    prompt = p2.PROMPT_TEMPLATE.format(question=r["question"], doc1=r["sources"][0], doc2=r["sources"][1], doc3=r["sources"][2])
    gen = r["generated_text"]
    tg = gen[: list(p2.CITATION_RE.finditer(gen))[-1].end()]
    cut = answer_cut(gen)
    if not after:
        ans_text = gen[:cut]
        full = prompt + " " + tg
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
        assert enc["input_ids"] == inst["ids"]
        lo, hi = len(prompt), len(prompt) + 1 + cut
        lim = inst["target_pos"]
    else:
        fulltext = r.get("generated_text_full") or gen
        if cut != 0 or not fulltext.startswith(tg):
            return None
        ans_text = first_sentence(fulltext[len(tg):])
        if not ans_text.strip():
            return None
        full = prompt + " " + tg + ans_text
        enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
        if enc["input_ids"][: len(inst["ids"])] != inst["ids"]:
            return None
        lo, hi = len(prompt) + 1 + len(tg), len(full)
        lim = len(enc["input_ids"]) - 1
        ans_text = ans_text.strip()
    ans = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s >= lo and e <= hi and 0 < i <= lim and e > s]
    qids = set(tok(r["question"], add_special_tokens=False)["input_ids"]) | set(tok(" " + r["question"], add_special_tokens=False)["input_ids"])
    ids = enc["input_ids"]
    novel = [i for i in ans if ids[i] not in qids and tok.decode([ids[i]]).strip() not in ("", ".", ",", "'", '"')]
    src = np.zeros(len(ids), bool)
    for k in (1, 2, 3):
        s, e = inst["spans"][k]
        src[s:e] = True
    src_ids = set(np.array(ids)[src].tolist())
    # closed-book pass: same answer text after a prompt without sources
    cbp = CB_PROMPT.format(question=r["question"])
    cenc = tok(cbp + " " + ans_text, return_offsets_mapping=True, add_special_tokens=True)
    cans = [i for i, (s, e) in enumerate(cenc["offset_mapping"]) if s >= len(cbp) and e > s and i > 0]
    oans = [i for i in ans]
    return {"ids": ids, "Q": novel, "Qall": oans, "src": src, "spans": inst["spans"],
            "lex": float(np.mean([ids[i] in src_ids for i in novel])) if novel else np.nan,
            "cb_ids": cenc["input_ids"], "cb_ans": cans,
            "key": r["instance_key"], "outcome": r["citation_outcome"], "cite_first": cut == 0}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--after-citation", action="store_true", help="only citation-first responses; answer = first sentence after the citation")
    ap.add_argument("--mem-frac", type=float, default=0.8, help="cap this process's GPU memory (shared GPU)")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.generations)]
    rows = [r for r in rows if r["citation_outcome"] in ("CORRECT", "MISATTRIBUTION", "FABRICATION")]
    if a.limit:
        rows = [r for r in rows if r["citation_outcome"] != "CORRECT"][: a.limit] + [r for r in rows if r["citation_outcome"] == "CORRECT"][: a.limit]
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, torch.device(a.device))
    model = p2.load_model(a.device)
    tok = model.tokenizer
    L, H = model.cfg.n_layers, model.cfg.n_heads
    dev = model.cfg.device
    insts = [x for x in (build(tok, r, after=a.after_citation) for r in rows) if x is not None]
    N = len(insts)
    print(f"{N} instances ({len(rows) - N} dropped); no answer tokens: {sum(not x['Q'] for x in insts)}", flush=True)

    WU = model.W_U                                          # [d, V], kept in model dtype (memory)
    WU_mean = torch.stack([WU[:, i:i + 16384].float().sum(1) for i in range(0, WU.shape[1], 16384)]).sum(0) / WU.shape[1]
    lnw = model.ln_final.w.float()
    F = {k: np.full((N, L, H), np.nan, np.float32) for k in ("src_mass", "copy")}
    F |= {k: np.full((N, L), np.nan, np.float32) for k in ("dla_attn", "dla_mlp")}
    F |= {k: np.full(N, np.nan, np.float32) for k in ("lp_open", "ent", "lp_open_all", "lp_closed_all", "n_q")}

    order = sorted(range(N), key=lambda i: len(insts[i]["ids"]))
    t0 = time.time()
    for b in range(0, N, a.batch_size):
        idx = [i for i in order[b: b + a.batch_size] if insts[i]["Q"]]
        if not idx:
            continue
        ch = [insts[i] for i in idx]
        tokens, mask = p2.pad_batch(ch, tok.eos_token_id)
        tokens, mask = tokens.to(dev), mask.to(dev)
        B, S = tokens.shape
        m = max(len(c["Q"]) for c in ch)
        qpos = torch.zeros(B, m, dtype=torch.long, device=dev)
        qm = torch.zeros(B, m, device=dev)
        for j, c in enumerate(ch):
            qpos[j, : len(c["Q"])] = torch.tensor(c["Q"]) - 1
            qm[j, : len(c["Q"])] = 1
        ar = torch.arange(B, device=dev)[:, None]
        tgt = tokens[ar, qpos + 1]                                           # [B, m]
        src = torch.zeros(B, S, device=dev)
        for j, c in enumerate(ch):
            src[j, : len(c["src"])] = torch.tensor(c["src"], dtype=torch.float32)
        copym = (tokens[:, None, :] == tgt[:, :, None]).float() * src[:, None, :]   # [B, m, S]
        dirs = (WU[:, tgt].float() - WU_mean[:, None, None]).permute(1, 2, 0) * lnw   # [B, m, d] centred unembedding x final-norm weight
        cap = {}

        def pat_hook(l):
            def f(p, hook):
                r_ = p.permute(0, 2, 1, 3)[ar, qpos].float()                 # [B, m, H, S]
                sm = torch.einsum("bmhs,bs->bmh", r_, src)
                cp = torch.einsum("bmhs,bms->bmh", r_, copym)
                cap[("src", l)] = ((sm * qm[..., None]).sum(1) / qm.sum(1, keepdim=True)).cpu().numpy()
                cap[("copy", l)] = ((cp * qm[..., None]).sum(1) / qm.sum(1, keepdim=True)).cpu().numpy()
            return f

        def out_hook(kind, l):
            def f(x, hook):
                cap[(kind, l)] = (x[ar, qpos].float() * dirs).sum(-1)       # [B, m]
            return f

        def scale_hook(x, hook):
            cap["scale"] = x[ar, qpos].float().squeeze(-1)                   # [B, m]

        hooks = [(f"blocks.{l}.attn.hook_pattern", pat_hook(l)) for l in range(L)]
        hooks += [(f"blocks.{l}.hook_attn_out", out_hook("attn", l)) for l in range(L)]
        hooks += [(f"blocks.{l}.hook_mlp_out", out_hook("mlp", l)) for l in range(L)]
        hooks += [("ln_final.hook_scale", scale_hook)]
        logits = model.run_with_hooks(tokens, attention_mask=mask, fwd_hooks=hooks)
        lq = torch.log_softmax(logits[ar, qpos].float(), -1)                # [B, m, V] (answer positions only)
        lpq = lq.gather(-1, tgt[..., None]).squeeze(-1)                      # [B, m]
        entq = -(lq.exp() * lq).sum(-1)
        del lq
        n = qm.sum(1)
        for j, i in enumerate(idx):
            c = ch[j]
            for l in range(L):
                F["src_mass"][i, l] = cap[("src", l)][j]
                F["copy"][i, l] = cap[("copy", l)][j]
                for kind in ("attn", "mlp"):
                    F[f"dla_{kind}"][i, l] = float(((cap[(kind, l)][j] / cap["scale"][j]) * qm[j]).sum() / n[j])
            F["lp_open"][i] = float((lpq[j] * qm[j]).sum() / n[j])
            F["ent"][i] = float((entq[j] * qm[j]).sum() / n[j])
            F["n_q"][i] = float(n[j])
            qa = torch.tensor(c["Qall"], device=dev)
            F["lp_open_all"][i] = float(torch.log_softmax(logits[j, qa - 1].float(), -1).gather(-1, tokens[j, qa][:, None]).mean())
        del logits
        # closed-book pass (PMI): same answer text after a prompt without sources
        cb = [{"ids": c["cb_ids"]} for c in ch]
        ct, cmask = p2.pad_batch(cb, tok.eos_token_id)
        ct, cmask = ct.to(dev), cmask.to(dev)
        cl = model(ct, attention_mask=cmask)
        for j, i in enumerate(idx):
            ca = torch.tensor(ch[j]["cb_ans"], device=dev)
            F["lp_closed_all"][i] = float(torch.log_softmax(cl[j, ca - 1].float(), -1).gather(-1, ct[j, ca][:, None]).mean())
        del cl
        if (b // a.batch_size) % 200 == 0:
            print(f"  {min(b + a.batch_size, N)}/{N}  {time.time() - t0:.0f}s", flush=True)

    np.savez_compressed(a.out, instance_key=np.array([x["key"] for x in insts]), outcome=np.array([x["outcome"] for x in insts]),
                        lex=np.array([x["lex"] for x in insts], np.float32),
                        cite_first=np.array([x["cite_first"] for x in insts]), **F)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
