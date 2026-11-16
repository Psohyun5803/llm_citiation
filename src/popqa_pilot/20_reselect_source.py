"""Re-select the cited source from internal signals, without intervening on the model.

Step A  source re-selector: a conditional-logit model over the 3 sources,
        score_k = w . f_k + b_k, where f_k are per-source internal features at the
        position before the citation digit (same features for every k, so the model
        is position-agnostic apart from the bias b_k). Fit on TRAIN, L2 picked by
        3-fold GroupKFold (question id).
          attn      per head: attention share on source k, raw attention on source k   (2048)
          attn_dla  attn + per-head / per-layer DLA to digit k + logit lens for digit k (3169)
        Variants
          all3      trained on all train instances, label = gold evidence position
          mis_only  trained on train MIS only, choosing among the 2 non-cited sources,
                    label = judge-v3 supporting source
        Baselines (no fitting): model's own runner-up digit; argmax of mean attention
        share over the 3 source-tracking heads / over all heads (among non-cited); random.
Step B  pipeline on TEST: rank instances by an error-risk score (attn_all probe from
        19, refit here), flag the top q%, and for flagged instances either
          abstain   drop the citation
          switch    cite the re-selector's choice among the non-cited sources
          hybrid    switch if re-selector confidence >= tau, otherwise abstain
        A switched citation counts as correct iff it is in judge-v3 supported_by
        (MIS rows; CORRECT rows judged by v3 also carry it). CORRECT rows without
        that field are counted as broken when switched (conservative).
"""

import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent
_spec = importlib.util.spec_from_file_location("p19", Path(__file__).with_name("19_probe_internals.py"))
p19 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p19)
TRACK3 = [(13, 18), (17, 24), (13, 1)]
LAMS = (1e-4, 1e-3, 1e-2, 1e-1)
SKIP = {"resid_tgt", "resid_pend"}


def load(split):
    fs = sorted(glob.glob(str(ROOT / f"results/full/internals_{split}/chunk_*.npz")))
    parts = []
    for f in fs:
        z = np.load(f)
        parts.append({k: z[k] for k in z.files if k not in SKIP})
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    a = dict(np.load(ROOT / f"results/full/attn_{split}.npz", allow_pickle=True))
    pos = {k: i for i, k in enumerate(a["instance_key"])}
    idx = np.array([pos.get(k, -1) for k in d["instance_key"]])
    keep = (idx >= 0) & (d["final"][:, 9:12].argmax(1) + 1 == d["cited"])
    d = {k: v[keep] for k, v in d.items()}
    idx = idx[keep]
    d["attnH"], d["attnA"], d["attnraw"] = a["H"][idx], a["A"][idx], a["raw"][idx]
    rows = {}
    for l in open(ROOT / f"data/popqa_full/llama_outcomes_v3_analysis_{split}.jsonl"):
        r = json.loads(l)
        rows[r["instance_key"]] = (r.get("judge_v3") or {}).get("supported_by")
    d["supported_by"] = [rows.get(k) for k in d["instance_key"]]
    return d


def per_source(d, kind):
    n = len(d["cited"])
    share = d["attnraw"] / np.maximum(d["attnA"][..., None], 1e-8)      # [n, L, H, 3]
    f = [share.reshape(n, -1, 3), d["attnraw"].reshape(n, -1, 3)]
    if kind == "attn_dla":
        f += [d["head_dla"].reshape(n, -1, 3), d["attn_dla"], d["mlp_dla"], d["lens_digits"]]
    return np.concatenate(f, 1).transpose(0, 2, 1).astype(np.float32)   # [n, 3, D]


class CLogit:
    def __init__(self, dev):
        self.dev = dev

    def fit(self, X, y, lam, avail=None, sw=None):
        X = torch.as_tensor(X, device=self.dev)
        self.mu, self.sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        X = (X - self.mu) / self.sd
        y = torch.as_tensor(y, device=self.dev)
        av = torch.ones(X.shape[:2], dtype=torch.bool, device=self.dev) if avail is None else torch.as_tensor(avail, device=self.dev)
        sw = torch.ones(len(y), device=self.dev) if sw is None else torch.as_tensor(sw, dtype=torch.float32, device=self.dev)
        w = torch.zeros(X.shape[-1], device=self.dev, requires_grad=True)
        b = torch.zeros(3, device=self.dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            s = (X @ w + b).masked_fill(~av, -1e9)
            loss = (sw * torch.nn.functional.cross_entropy(s, y, reduction="none")).sum() / sw.sum() + lam * (w ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        self.w, self.b = w.detach(), b.detach()
        return self

    def proba(self, X, avail=None):
        X = (torch.as_tensor(X, device=self.dev) - self.mu) / self.sd
        s = X @ self.w + self.b
        if avail is not None:
            s = s.masked_fill(~torch.as_tensor(avail, device=self.dev), -1e9)
        return torch.softmax(s, -1).cpu().numpy()


def cv_clogit(X, y, g, dev, avail=None, sw=None):
    best, ba = None, -1
    for lam in LAMS:
        acc = []
        for i, j in GroupKFold(3).split(X, y, g):
            m = CLogit(dev).fit(X[i], y[i], lam, None if avail is None else avail[i], None if sw is None else sw[i])
            acc.append((m.proba(X[j], None if avail is None else avail[j]).argmax(1) == y[j]).mean())
        if np.mean(acc) > ba:
            best, ba = lam, float(np.mean(acc))
    return CLogit(dev).fit(X, y, best, avail, sw), best, ba


def noncited(d):
    av = np.ones((len(d["cited"]), 3), bool)
    av[np.arange(len(av)), d["cited"] - 1] = False
    return av


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default=str(ROOT / "results/full/reselect_source.json"))
    args = ap.parse_args()
    dev = args.device
    tr, te = load("train"), load("test")
    res = {}
    oc_te = te["outcome"]
    mis_te = oc_te == "MISATTRIBUTION"
    av_tr, av_te = noncited(tr), noncited(te)

    def mis_fix(choice):
        """fraction of test MIS whose new choice (1..3) is a supporting source"""
        ok = [c in (te["supported_by"][i] or []) for i, c in zip(np.where(mis_te)[0], choice[mis_te])]
        return float(np.mean(ok)), int(np.sum(ok)), int(mis_te.sum())

    def report(name, P):
        """P [n,3] scores over sources; choice = argmax among non-cited sources"""
        ch = np.where(av_te, P, -np.inf).argmax(1) + 1
        r = {"mis_fix": mis_fix(ch),
             "evidence_acc_3way_correct": float((P[oc_te == "CORRECT"].argmax(1) + 1 == te["evidence"][oc_te == "CORRECT"]).mean()),
             "evidence_acc_3way_mis": float((P[mis_te].argmax(1) + 1 == te["evidence"][mis_te]).mean())}
        res[name] = r
        print(f"  {name:28s} MIS fixed (non-cited choice) = {r['mis_fix'][0]:.3f} ({r['mis_fix'][1]}/{r['mis_fix'][2]})  "
              f"| 3-way evidence acc: CORRECT {r['evidence_acc_3way_correct']:.3f}, MIS {r['evidence_acc_3way_mis']:.3f}", flush=True)
        return ch

    n_te = len(oc_te)
    print(f"test: {dict(zip(*np.unique(oc_te, return_counts=True)))}")
    print("\n== source re-selection on TEST ==")
    rng = np.random.default_rng(0)
    report("random", rng.random((n_te, 3)))
    report("model_runner_up_digit", te["final"][:, 9:12])
    share = te["attnraw"] / np.maximum(te["attnA"][..., None], 1e-8)
    report("track3_mean_share", np.mean([share[:, l, h] for l, h in TRACK3], 0))
    report("allheads_mean_share", share.reshape(n_te, -1, 3).mean(1))

    selectors = {}
    ytr = tr["evidence"] - 1
    for kind in ("attn", "attn_dla"):
        Xtr, Xte = per_source(tr, kind), per_source(te, kind)
        m, lam, cv = cv_clogit(Xtr, ytr, tr["qid"], dev)
        print(f"  [all3/{kind}] lam={lam} train-CV evidence acc={cv:.3f}")
        selectors[f"all3_{kind}"] = report(f"all3_{kind}", m.proba(Xte)), m.proba(Xte, av_te)
        selectors[f"all3_{kind}_3way"] = m.proba(Xte)
        # MIS-only: choose among the 2 non-cited sources, label = supporting source
        mi = np.where(tr["outcome"] == "MISATTRIBUTION")[0]
        lab = np.array([next((s for s in (tr["supported_by"][i] or []) if s != tr["cited"][i]), -1) for i in mi])
        mi, lab = mi[lab > 0], lab[lab > 0] - 1
        m2, lam2, cv2 = cv_clogit(Xtr[mi], lab, tr["qid"][mi], dev, avail=av_tr[mi])
        print(f"  [mis_only/{kind}] n={len(mi)} lam={lam2} train-CV acc={cv2:.3f}")
        selectors[f"mis_only_{kind}"] = report(f"mis_only_{kind}", m2.proba(Xte, av_te)), m2.proba(Xte, av_te)

    # ---- pipeline ----
    print("\n== pipeline on TEST (risk = attn_all error probe) ==")
    Gtr, Gte = p19.groups(tr), p19.groups(te)
    yerr = (tr["outcome"] != "CORRECT").astype(int)
    probe, lam, cv = p19.cv_fit(Gtr["attn_all"], yerr, tr["qid"], dev)
    risk = probe.score(Gte["attn_all"])
    print(f"  risk probe: lam={lam}, train-CV AUC={cv:.3f}, test AUC={p19.auc((oc_te != 'CORRECT').astype(int), risk):.3f}")
    order = np.argsort(-risk)
    base_ok = (oc_te == "CORRECT")
    print(f"  baseline: {n_te} citations, {base_ok.sum()} correct, {(~base_ok).sum()} wrong "
          f"(precision {base_ok.mean():.4f})")
    res["pipeline"] = {}

    def run(name, choice, conf, tau):
        rows = []
        for q in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
            fl = np.zeros(n_te, bool)
            fl[order[: int(round(q * n_te))]] = True
            ok, wrong, abst, fixed, broken = 0, 0, 0, 0, 0
            for i in range(n_te):
                if not fl[i]:
                    ok += base_ok[i]; wrong += not base_ok[i]
                    continue
                if tau is None or conf[i] < tau:
                    if tau is not None or name == "abstain":
                        abst += 1
                        continue
                new_ok = choice[i] in (te["supported_by"][i] or [])
                ok += new_ok; wrong += not new_ok
                fixed += (not base_ok[i]) and new_ok
                broken += base_ok[i] and not new_ok
            r = {"flag_frac": q, "correct": ok, "wrong": wrong, "abstain": abst, "fixed": fixed, "broken": broken,
                 "precision": ok / max(ok + wrong, 1)}
            rows.append(r)
            print(f"  {name:34s} flag {q*100:4.1f}%: correct {ok} wrong {wrong} abstain {abst} "
                  f"fixed {fixed} broken {broken} precision {r['precision']:.4f}", flush=True)
        res["pipeline"][name] = rows

    dummy = np.zeros(n_te, int)
    run("abstain", dummy, np.zeros(n_te), None)
    for sname in ("mis_only_attn", "all3_attn", "all3_attn_dla"):
        ch, P = selectors[sname]
        conf = P.max(1)
        run(f"switch[{sname}]", ch, conf, None)
        for tau in (0.7, 0.8, 0.9):
            run(f"hybrid[{sname}] tau={tau}", ch, conf, tau)
    run("switch[model_runner_up_digit]", np.where(av_te, te["final"][:, 9:12], -np.inf).argmax(1) + 1, np.ones(n_te), None)

    # ---- disagreement policies: switch only when the 3-way re-selector prefers
    # another source over the cited one by margin >= delta ----
    print("\n== disagreement policies (3-way re-selector vs cited) ==")
    res["disagree"] = {}
    cited = te["cited"]
    ar = np.arange(n_te)

    def evaluate(new):  # new: 0 = abstain, else cited source after the policy
        ok = wrong = abst = fixed = broken = 0
        for i in range(n_te):
            if new[i] == 0:
                abst += 1
                continue
            good = base_ok[i] if new[i] == cited[i] else new[i] in (te["supported_by"][i] or [])
            ok += good; wrong += not good
            fixed += good and not base_ok[i]
            broken += base_ok[i] and not good
        return {"correct": ok, "wrong": wrong, "abstain": abst, "fixed": fixed, "broken": broken,
                "precision": ok / max(ok + wrong, 1)}

    for kind in ("attn", "attn_dla"):
        P3 = selectors[f"all3_{kind}_3way"]
        alt = np.where(av_te, P3, -np.inf).argmax(1) + 1
        margin = P3[ar, alt - 1] - P3[ar, cited - 1]
        for gate in ("none", "risk10", "risk30"):
            fl = np.ones(n_te, bool) if gate == "none" else np.zeros(n_te, bool)
            if gate != "none":
                fl[order[: int(round(int(gate[4:]) / 100 * n_te))]] = True
            for delta in (0.0, 0.2, 0.4, 0.6):
                sw = fl & (margin > delta)
                for mode in ("keep", "abstain"):  # what to do with flagged-but-not-switched
                    if gate == "none" and mode == "abstain":
                        continue
                    new = np.where(sw, alt, cited)
                    if mode == "abstain":
                        new = np.where(fl & ~sw, 0, new)
                    r = evaluate(new)
                    key = f"{kind}|gate={gate}|delta={delta}|rest={mode}"
                    res["disagree"][key] = r
                    print(f"  {key:44s} switched {sw.sum():4d}: correct {r['correct']} wrong {r['wrong']} "
                          f"abstain {r['abstain']} fixed {r['fixed']} broken {r['broken']} precision {r['precision']:.4f}", flush=True)

    Path(args.out).write_text(json.dumps(res, indent=2, default=str))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
