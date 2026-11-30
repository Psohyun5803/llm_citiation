"""Per-token PMI of the answer (label-free, inference-time): stores token-level log-probs so the
answer can be summarised by its entity tokens instead of the mean over a whole sentence
(42 averaged over every non-question token, which mixes in boilerplate like "According to the
information provided").

Per row, for the answer text (default: response text before the citation; citation-first
responses: first sentence after the citation, as 42 --after-citation):
  open  : prompt WITH sources + " " + response   (teacher-forced = generation-time computation)
  closed: "You are given a question..." WITHOUT sources + " " + answer text
Tokens are aligned by their character offsets relative to the answer start and kept only if the
two tokenisations agree. Per kept token: id, text, lp_open, lp_closed, in_question (token id occurs
in the question), in_sources (token id occurs in the 3 sources).

Output: JSONL, one row per instance (resumable).
  CITE_MODEL_ID=... venv/bin/python src/popqa_pilot/45_token_pmi.py --generations <jsonl> --out <jsonl> --device cuda:0
"""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import torch

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("p2", HERE / "07_phase2_decision_state.py")
p2 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p2)
_s = importlib.util.spec_from_file_location("af", HERE / "42_answer_features.py")
af = importlib.util.module_from_spec(_s)
_s.loader.exec_module(af)


def segments(tok, r):
    """-> (open_text, open_ans_start, closed_text, closed_ans_start, ans_len, mode) or None."""
    prompt = p2.PROMPT_TEMPLATE.format(question=r["question"], doc1=r["sources"][0], doc2=r["sources"][1], doc3=r["sources"][2])
    gen = r["generated_text"]
    ms = list(p2.CITATION_RE.finditer(gen))
    if not ms:
        return None
    tg = gen[: ms[-1].end()]
    cut = af.answer_cut(gen)
    cbp = af.CB_PROMPT.format(question=r["question"])
    if cut > 0:
        ans = gen[:cut].rstrip()
        return prompt + " " + ans, len(prompt) + 1, cbp + " " + ans, len(cbp) + 1, len(ans), "before"
    full = r.get("generated_text_full") or gen
    if not full.startswith(tg):
        return None
    ans = af.first_sentence(full[len(tg):]).strip()
    if not ans:
        return None
    sep = full[len(tg):][: len(full[len(tg):]) - len(full[len(tg):].lstrip())]   # whitespace after the citation
    otext = prompt + " " + tg + sep + ans
    return otext, len(prompt) + 1 + len(tg) + len(sep), cbp + " " + ans, len(cbp) + 1, len(ans), "after"


def ans_tokens(tok, text, start, n):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    out = {}
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if i == 0 or e <= s:
            continue
        rs, re_ = s - start, e - start
        if re_ <= 0 or rs >= n:
            continue
        out[(max(rs, 0), min(re_, n))] = (i, enc["input_ids"][i])
    return enc["input_ids"], out


@torch.no_grad()
def lp_at(model, seqs, positions, dev):
    """log p(token at pos | prefix) for each seq; positions = list of lists of token indices."""
    t, m = p2.pad_batch([{"ids": s} for s in seqs], model.tokenizer.eos_token_id)
    t, m = t.to(dev), m.to(dev)
    lg = model(t, attention_mask=m)
    res = []
    for j, pos in enumerate(positions):
        if not pos:
            res.append([])
            continue
        p = torch.tensor(pos, device=dev)
        lsm = torch.log_softmax(lg[j, p - 1].float(), -1)
        res.append(lsm.gather(-1, t[j, p][:, None]).squeeze(-1).tolist())
    del lg
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--mem-frac", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out):
            try:
                done.add(json.loads(l)["instance_key"])
            except json.JSONDecodeError:
                pass
    rows = [json.loads(l) for l in open(a.generations)]
    rows = [r for r in rows if r["citation_outcome"] in ("CORRECT", "MISATTRIBUTION", "FABRICATION") and r["instance_key"] not in done]
    if a.limit:
        rows = [r for r in rows if r["citation_outcome"] != "CORRECT"][: a.limit] + [r for r in rows if r["citation_outcome"] == "CORRECT"][: a.limit]
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, torch.device(a.device))
    model = p2.load_model(a.device)
    tok = model.tokenizer
    dev = model.cfg.device

    items = []
    for r in rows:
        sg = segments(tok, r)
        if sg is None:
            items.append((r, None))
            continue
        otext, os_, ctext, cs, n, mode = sg
        oids, otok = ans_tokens(tok, otext, os_, n)
        cids, ctok = ans_tokens(tok, ctext, cs, n)
        keys = [k for k in sorted(otok) if k in ctok and otok[k][1] == ctok[k][1]]
        items.append((r, {"oids": oids, "cids": cids, "keys": keys, "opos": [otok[k][0] for k in keys],
                          "cpos": [ctok[k][0] for k in keys], "tids": [otok[k][1] for k in keys], "mode": mode,
                          "n_ans_tok_open": len(otok), "n_ans_tok_closed": len(ctok)}))
    items.sort(key=lambda x: len(x[1]["oids"]) if x[1] else 0)
    print(f"{len(items)} rows ({len(done)} already done); unusable {sum(x[1] is None for x in items)}", flush=True)

    t0 = time.time()
    with open(out, "a") as f:
        for b in range(0, len(items), a.batch_size):
            ch = items[b: b + a.batch_size]
            ok = [c for c in ch if c[1] and c[1]["keys"]]
            if ok:
                lo = lp_at(model, [c[1]["oids"] for c in ok], [c[1]["opos"] for c in ok], dev)
                lc = lp_at(model, [c[1]["cids"] for c in ok], [c[1]["cpos"] for c in ok], dev)
            res = {c[0]["instance_key"]: (x, y) for c, x, y in zip(ok, lo, lc)} if ok else {}
            for r, it in ch:
                rec = {"instance_key": r["instance_key"], "outcome": r["citation_outcome"]}
                if it is None or not it["keys"]:
                    rec |= {"mode": it["mode"] if it else None, "tokens": []}
                else:
                    x, y = res[r["instance_key"]]
                    qids = set(tok(r["question"], add_special_tokens=False)["input_ids"]) | set(tok(" " + r["question"], add_special_tokens=False)["input_ids"])
                    src = set(tok(" ".join(r["sources"]), add_special_tokens=False)["input_ids"])
                    rec |= {"mode": it["mode"], "n_ans_tok_open": it["n_ans_tok_open"], "n_ans_tok_closed": it["n_ans_tok_closed"],
                            "tokens": [{"t": tok.decode([tid]), "id": tid, "lo": round(lo_, 4), "lc": round(lc_, 4),
                                        "q": tid in qids, "s": tid in src}
                                       for tid, lo_, lc_ in zip(it["tids"], x, y)]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (b // a.batch_size) % 500 == 0:
                print(f"  {min(b + a.batch_size, len(items))}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
