"""Where do the late readout heads look at the citation position?

Path patching (56) showed the cited digit is written mainly by late heads that are the same in
every outcome group: L28H18, L31H24, L31H1, L28H5 push toward the cited digit, L28H17, L31H25
toward another one. Before steering them we need to know what they attend to.

For every row used in 56 (all MIS + FAB, 300 test CORRECT) one clean forward pass; at the
token before the citation digit (t) the attention of each head in HEADS is split into regions:
  label_k : the "[k]" tokens of source k   body_k : the rest of source k's span
  question, instr (template text), answer (generated text before t), bos, self (t itself)
Source regions are reported relative to the row: cited / crit (the source the 3 critical heads
look at most, when it differs from cited) / other.

  venv/bin/python src/popqa_pilot/57_readout_attention.py --device cuda:0
  venv/bin/python src/popqa_pilot/57_readout_attention.py --summarize
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CRIT = [(13, 18), (17, 24), (13, 1)]
READOUT = [(28, 18), (28, 17), (28, 5), (31, 24), (31, 25), (31, 1)]
HEADS = CRIT + READOUT
OUT = ROOT / "results/llama31_8b_fixed/readout_attention/readout_attn.jsonl"


def load(name):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def regions(tok, row, inst, p2):
    """Token index lists per region of the prompt + generated prefix."""
    prompt = p2.PROMPT_TEMPLATE.format(question=row["question"], doc1=row["sources"][0],
                                       doc2=row["sources"][1], doc3=row["sources"][2])
    off = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)["offset_mapping"]
    n_prompt = len(off)
    t = inst["target_pos"]
    reg = {"bos": [0], "self": [t]}
    q0 = prompt.index("Question:") + len("Question: ")
    q1 = q0 + len(row["question"])
    reg["question"] = [i for i, (s, e) in enumerate(off) if i > 0 and s < q1 and e > q0]
    used = set(reg["question"]) | {0}
    for k in (1, 2, 3):
        s0, s1 = inst["spans"][k]
        lab = prompt.index(f"[{k}]")
        label = [i for i in range(s0, s1) if off[i][0] < lab + 3 and off[i][1] > lab]
        reg[f"label_{k}"] = label
        reg[f"body_{k}"] = [i for i in range(s0, s1) if i not in label]
        used |= set(range(s0, s1))
    reg["instr"] = [i for i in range(1, n_prompt) if i not in used]
    reg["answer"] = [i for i in range(n_prompt, t)]
    return reg


def run(a):
    import torch
    torch.set_grad_enabled(False)
    p2 = load("07_phase2_decision_state")
    pp = load("56_path_patching_mis")
    rows = pp.select_rows(argparse.Namespace(seed=0, n_correct=300))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["instance_key"] for l in open(out)} if out.exists() else set()
    model = p2.load_model(a.device)
    tok = model.tokenizer
    digit = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3)]
    layers = sorted({l for l, _ in HEADS})
    f = open(out, "a")
    for n, r in enumerate(rows):
        if r["instance_key"] in done:
            continue
        inst = p2.build_instance(tok, r)
        if inst is None or int(r["cited_position"]) not in (1, 2, 3):
            continue
        t = inst["target_pos"]
        cap = {}

        def hook(pat, hook):
            cap[hook.layer()] = pat[0, :, t, :].float().cpu().numpy()

        lg = model.run_with_hooks(torch.tensor([inst["ids"]], device=model.cfg.device),
                                  fwd_hooks=[(f"blocks.{l}.attn.hook_pattern", hook) for l in layers])[0, t]
        p = torch.softmax(lg[digit].float(), -1).cpu().numpy()
        reg = regions(tok, r, inst, p2)
        att = {}
        for l, h in HEADS:
            row_ = cap[l][h]
            att[f"L{l}H{h}"] = {k: round(float(row_[v].sum()), 5) for k, v in reg.items()}
        f.write(json.dumps({"instance_key": r["instance_key"], "split": r["_split"], "outcome": r["citation_outcome"],
                            "cited": int(r["cited_position"]), "support": sorted(pp.support(r)),
                            "p": p.round(5).tolist(), "att": att}) + "\n")
        if n % 100 == 0:
            print(f"  {n + 1}/{len(rows)}", flush=True)
            f.flush()
    f.close()
    print("done", flush=True)


def summarize(a):
    xs = [json.loads(l) for l in open(a.out)]
    xs = [x for x in xs if int(np.argmax(x["p"])) + 1 == x["cited"]]       # forward reproduces the citation
    for x in xs:
        share = np.zeros(3)
        for l, h in CRIT:
            m = x["att"][f"L{l}H{h}"]
            s = np.array([m[f"label_{k}"] + m[f"body_{k}"] for k in (1, 2, 3)])
            share += s / max(s.sum(), 1e-9)
        x["crit_src"] = int(np.argmax(share)) + 1
    print(f"rows {len(xs)} (argmax == cited)")
    for g in ("CORRECT", "MISATTRIBUTION", "FABRICATION"):
        v = [x for x in xs if x["outcome"] == g]
        agree = np.mean([x["crit_src"] == x["cited"] for x in v])
        print(f"\n== {g}  n {len(v)}   critical heads' top source == cited: {agree:.1%}")
        print(f"   {'head':8s} {'lab_cit':>7s} {'bod_cit':>7s} {'lab_crit':>8s} {'bod_crit':>8s} {'lab_oth':>7s} {'bod_oth':>7s}"
              f" {'quest':>6s} {'instr':>6s} {'answer':>6s} {'bos':>6s} {'self':>6s}   (crit = critical heads' top source when != cited)")
        for l, h in HEADS:
            cols = {c: [] for c in ("lab_cit", "bod_cit", "lab_crit", "bod_crit", "lab_oth", "bod_oth")}
            rest = {c: [] for c in ("question", "instr", "answer", "bos", "self")}
            for x in v:
                m = x["att"][f"L{l}H{h}"]
                c, k2 = x["cited"], x["crit_src"]
                oth = [k for k in (1, 2, 3) if k not in (c, k2)]
                cols["lab_cit"].append(m[f"label_{c}"])
                cols["bod_cit"].append(m[f"body_{c}"])
                if k2 != c:
                    cols["lab_crit"].append(m[f"label_{k2}"])
                    cols["bod_crit"].append(m[f"body_{k2}"])
                cols["lab_oth"].append(np.mean([m[f"label_{k}"] for k in oth]))
                cols["bod_oth"].append(np.mean([m[f"body_{k}"] for k in oth]))
                for k in rest:
                    rest[k].append(m[k])
            fmt = lambda xs_: f"{np.mean(xs_):.3f}" if xs_ else "  -  "
            print(f"   L{l}H{h:<5d} " + " ".join(f"{fmt(cols[c]):>7s}" if "crit" not in c else f"{fmt(cols[c]):>8s}" for c in cols)
                  + " " + " ".join(f"{fmt(rest[k]):>6s}" for k in rest))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize(a) if a.summarize else run(a)


if __name__ == "__main__":
    main()
