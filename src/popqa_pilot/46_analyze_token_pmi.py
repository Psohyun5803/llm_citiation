"""Summarise per-token PMI (45) with several label-free answer summaries, per model.

Rows: model_agrees rows of attn_{train,test}.npz (same rows as dominance_eval). D needs no
error labels and none of these summaries are fitted, so AUCs are reported on TRAIN, TEST and
TRAIN+TEST (bootstrap 95% CI, 1000x).

Summaries over the answer tokens (novel = token id not in the question; punctuation dropped):
  pmi_mean_all     mean PMI over all answer tokens          (~ the 42 definition)
  pmi_mean_novel   mean over novel tokens
  pmi_first_novel  PMI of the first novel token
  pmi_min_novel    min PMI over novel tokens                (least source-supported token)
  pmi_entity3      mean PMI of the 3 novel tokens with the lowest closed-book log-prob
                   (hardest to guess without sources = most likely the answer entity)
  pmi_nonsrc_frac  fraction of novel tokens whose id never occurs in the sources
  lp_closed_ent3   closed-book log-prob of those 3 tokens (parametric familiarity)
Length control: AUC within strata of the number of novel tokens (1-3, 4-8, 9+).
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
_s = importlib.util.spec_from_file_location("de", Path(__file__).with_name("dominance_eval.py"))
de = importlib.util.module_from_spec(_s)
_s.loader.exec_module(de)
CLS = ("CORRECT", "MISATTRIBUTION", "FABRICATION")
PUNCT = set(" .,;:!?\"'()[]-")
# instruction-template words + generic function / boilerplate words ("According to the information provided ...")
STOP = set("""you are given a an question and set of candidate sources source answer the using provided
according information based inferred infer mentioned stated states state can be from this these that as we refer to
in on at is was were are by for with it its which who what whom whose where when there their his her he she they
also known not no or but if so than then into about provide providing context passage text document documents
following above below given here mention mentions describes described indicates indicated listed""".split())


def is_content(t):
    w = t["t"].strip().lower()
    return (not t["q"]) and w and not set(w) <= PUNCT and w not in STOP and (len(w) > 1 or w.isdigit())


def summarise(toks):
    nov = [t for t in toks if not t["q"] and t["t"].strip() and not set(t["t"].strip()) <= PUNCT]
    f = {k: np.nan for k in ("pmi_mean_all", "pmi_mean_novel", "pmi_first_novel", "pmi_min_novel", "pmi_entity3",
                             "pmi_nonsrc_frac", "lp_closed_ent3")}
    if toks:
        f["pmi_mean_all"] = np.mean([t["lo"] - t["lc"] for t in toks])
    if nov:
        p = [t["lo"] - t["lc"] for t in nov]
        f["pmi_mean_novel"], f["pmi_first_novel"], f["pmi_min_novel"] = np.mean(p), p[0], np.min(p)
        e = sorted(nov, key=lambda t: t["lc"])[:3]
        f["pmi_entity3"] = np.mean([t["lo"] - t["lc"] for t in e])
        f["lp_closed_ent3"] = np.mean([t["lc"] for t in e])
        f["pmi_nonsrc_frac"] = np.mean([not t["s"] for t in nov])
    con = [t for t in toks if is_content(t)]
    f |= {"pmi_content_mean": np.nan, "pmi_content_first": np.nan, "pmi_content_ent3": np.nan}
    if con:
        p = [t["lo"] - t["lc"] for t in con]
        f["pmi_content_mean"], f["pmi_content_first"] = np.mean(p), p[0]
        e = sorted(con, key=lambda t: t["lc"])[:3]
        f["pmi_content_ent3"] = np.mean([t["lo"] - t["lc"] for t in e])
    return f, len(nov)


def parse(h):
    l, hh = h[1:].split("H")
    return int(l), int(hh)


def auc_ci(y, x):
    m = ~np.isnan(x)
    y, x = y[m], x[m]
    if len(set(y)) < 2:
        return np.nan, np.nan, np.nan, int(y.sum())
    a = roc_auc_score(y, x)
    lo, hi = de.boot(y, x)
    return a, lo, hi, int(y.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    a = ap.parse_args()
    res = Path(a.res)
    ev = json.load(open(res / "dominance_eval.json"))
    crit = [parse(h) for h in ev["critical_heads"]]
    data = {}
    for sp in ("train", "test"):
        att, _ = de.load(str(res / f"attn_{sp}.npz"))
        D = dict(zip(att["instance_key"], de.dominance(att, crit)))
        F, keys = [], []
        for l in open(res / f"token_pmi/tok_{sp}.jsonl"):
            r = json.loads(l)
            if r["instance_key"] not in D:
                continue
            f, n = summarise(r["tokens"])
            f |= {"n_novel": n, "D": D[r["instance_key"]], "outcome": r["outcome"], "mode": r.get("mode")}
            F.append(f)
        data[sp] = F
    data["train+test"] = data["train"] + data["test"]
    feats = ["D", "pmi_mean_all", "pmi_mean_novel", "pmi_first_novel", "pmi_min_novel", "pmi_entity3",
             "pmi_content_mean", "pmi_content_first", "pmi_content_ent3", "pmi_nonsrc_frac", "lp_closed_ent3", "n_novel"]
    L = [f"Per-token PMI summaries, {res.name}  (lower = more error-like unless noted; AUC oriented so FAB/err = positive class with score = -feature, except pmi_nonsrc_frac)", ""]
    out = {}
    for sp in ("train", "test", "train+test"):
        F = data[sp]
        o = np.array([f["outcome"] for f in F])
        L.append(f"===== {sp}: n " + str({c[:4]: int((o == c).sum()) for c in CLS}) + f"  modes {dict(zip(*np.unique([str(f['mode']) for f in F], return_counts=True)))}")
        L.append(f"{'feature':18s} {'median C / MIS / FAB':>28s}   {'FAB vs MIS':>22s} {'FAB vs C':>22s} {'MIS vs C':>22s}")
        for k in feats:
            x = np.array([f[k] for f in F], float)
            sgn = 1.0 if k == "pmi_nonsrc_frac" else -1.0
            med = " / ".join(f"{np.nanmedian(x[o == c]):+.2f}" for c in CLS)
            cells = []
            for pos, neg in (("FABRICATION", "MISATTRIBUTION"), ("FABRICATION", "CORRECT"), ("MISATTRIBUTION", "CORRECT")):
                m = np.isin(o, [pos, neg])
                aa, lo, hi, n = auc_ci((o[m] == pos).astype(int), sgn * x[m])
                cells.append(f"{aa:.3f} [{lo:.2f},{hi:.2f}]")
                out[f"{sp}|{k}|{pos[:3]}v{neg[:3]}"] = [aa, lo, hi]
            L.append(f"{k:18s} {med:>28s}   " + " ".join(f"{c:>22s}" for c in cells))
        L.append("")
    # length-stratified FAB vs MIS / FAB vs C on train+test
    F = data["train+test"]
    o = np.array([f["outcome"] for f in F])
    n = np.array([f["n_novel"] for f in F])
    L.append("length control (train+test): AUC within strata of #novel answer tokens  [n FAB / MIS / C]")
    for k in ("pmi_mean_novel", "pmi_entity3", "pmi_content_mean", "pmi_content_ent3"):
        x = -np.array([f[k] for f in F], float)
        row = []
        for lo_, hi_ in ((1, 3), (4, 8), (9, 10 ** 6)):
            s = (n >= lo_) & (n <= hi_)
            cnt = [int(((o == c) & s).sum()) for c in ("FABRICATION", "MISATTRIBUTION", "CORRECT")]
            r = []
            for pos, neg in (("FABRICATION", "MISATTRIBUTION"), ("FABRICATION", "CORRECT")):
                m = s & np.isin(o, [pos, neg]) & ~np.isnan(x)
                y = (o[m] == pos).astype(int)
                r.append(f"{roc_auc_score(y, x[m]):.2f}" if 0 < y.sum() < len(y) else " nan")
            row.append(f"[{lo_}-{hi_ if hi_ < 10 ** 6 else '+'}] FvM {r[0]} FvC {r[1]} {cnt}")
        L.append(f"  {k:16s} " + "   ".join(row))
    # Llama: by response format
    modes = {f["mode"] for f in F}
    if "after" in modes:
        L.append("")
        L.append("by response format (train+test), pmi_content_ent3 median C / MIS / FAB and FAB vs MIS AUC:")
        for md in ("before", "after"):
            s = np.array([f["mode"] == md for f in F])
            x = np.array([f["pmi_content_ent3"] for f in F], float)
            med = " / ".join(f"{np.nanmedian(x[s & (o == c)]):+.2f}" for c in CLS)
            m = s & np.isin(o, ["FABRICATION", "MISATTRIBUTION"])
            aa = auc_ci((o[m] == "FABRICATION").astype(int), -x[m])
            L.append(f"  {md:6s} n {[int((s & (o == c)).sum()) for c in CLS]}  median {med}  FvM {aa[0]:.3f} [{aa[1]:.2f},{aa[2]:.2f}]")
    txt = "\n".join(L)
    print(txt)
    (res / "token_pmi/summary.log").write_text(txt + "\n")
    json.dump(out, open(res / "token_pmi/summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
