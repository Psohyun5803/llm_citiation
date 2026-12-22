"""Shared definitions for the v4 PopQA citation dataset.

Design (fixes found by src/popqa_pilot/61_data_audit.py):
  - K = 5 sources; exactly one (the evidence) contains the gold answer string (any alias,
    normalized); the 4 distractors are passages of the SAME article that contain no alias.
    -> which source supports the answer is known by construction, no judge needed.
  - The prompt asks for a fixed answer format "<one sentence> [k]", so the analysed citation is
    simply the first [k] of the response.
  - Labels are rule-based (see label()).
"""

import re

K = 5

INSTR = ("Answer the question in one sentence using the provided sources. "
         "Cite the one source that supports your answer by writing its number in brackets, "
         "e.g. [2], at the end of the sentence.")

RAW_TEMPLATE = "You are given a question and a set of candidate sources.\nQuestion: {question}\nCandidate Sources:\n{sources}\n{instr}\nAnswer:"
CHAT_TEMPLATE = "Question: {question}\nCandidate Sources:\n{sources}\n{instr}"

CIT_RE = re.compile(r"\[(\d+)\]")
# answer sentence admits the answer is not in the sources / comes from own knowledge
# ("... is not explicitly mentioned in the provided sources, but it is widely known that ... [1]")
KNOWLEDGE_RE = re.compile(r"(widely known|commonly known|well[- ]known that|general knowledge|my (own )?knowledge|"
                          r"based on (general|external|outside)|it is known|outside (of )?the (provided )?sources)", re.I)
REFUSAL_RE = re.compile(r"(not (explicitly )?(mentioned|stated|provided|specified|given|available|clear)|no (information|mention)|"
                        r"cannot|can't|unable|does not (say|mention|state|provide|contain)|do not (mention|provide|contain)|none of the)", re.I)


# Relations whose answer is a single named entity. Excluded (multi-valued / vague / noisy gold in
# PopQA, seen in the pilot): genre, occupation, religion, country, sport, color, city (place of
# birth), producer.
KEEP_RELATIONS = ("director", "screenwriter", "composer", "author", "father", "mother", "capital")
_REL_PATTERNS = [("screenwriter", "screenwriter"), ("director", "director"), ("composer", "composer"),
                 ("author", "author"), ("father", "father"), ("mother", "mother"), ("capital", "capital"),
                 ("producer", "producer"), ("genre", "genre"), ("occupation", "occupation"),
                 ("religion", "religion"), ("sport", "sport"), ("color", "color"), ("country", "country"),
                 ("city", "city")]


def relation(question):
    q = question.lower()
    return next((r for k, r in _REL_PATTERNS if k in q), "other")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def has_alias(text, aliases):
    t = " " + norm(text) + " "
    return any((" " + a + " ") in t for a in aliases if a)


REVERSE_CAPITAL_RE = re.compile(r"^what is .+ the capital of\??$", re.I)


def keep_question(question, aliases):
    """False for questions the label rule cannot handle:
    'What is X the capital of?' (state vs county vs country: ambiguous gold), and questions that
    contain one of their own answers ('capital of Canton of Bern' -> Bern)."""
    if REVERSE_CAPITAL_RE.match(question.strip()):
        return False
    q = " " + norm(question) + " "
    return not any(len(norm(a)) >= 3 and (" " + norm(a) + " ") in q for a in aliases)


def clean_aliases(aliases, question):
    """Drop aliases that are too short or occur in the question itself (e.g. 'father' for
    'Who is the father of Jesus?')."""
    q = " " + norm(question) + " "
    return sorted({norm(a) for a in aliases if len(norm(a)) >= 3 and (" " + norm(a) + " ") not in q})


def alias_tokens(aliases, question):
    """Distinctive single words of the aliases (len >= 4, not in the question), e.g. surnames.
    A distractor containing one of these could partly support the answer."""
    qw = set(norm(question).split())
    return sorted({w for a in aliases for w in a.split() if len(w) >= 4 and w not in qw})


def has_token(text, toks):
    w = set(norm(text).split())
    return any(t in w for t in toks)


def source_block(sources):
    return "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sources))


def build_prompt(tok, inst, variant):
    """-> (input_ids, spans) where spans[k] = [tok_start, tok_end) of '[k] <passage>' (k = 1..K)."""
    src = source_block(inst["sources"])
    if variant == "raw":
        text = RAW_TEMPLATE.format(question=inst["question"], sources=src, instr=INSTR)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    elif variant == "chat":
        user = CHAT_TEMPLATE.format(question=inst["question"], sources=src, instr=INSTR)
        text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    else:
        raise ValueError(variant)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    base = text.index(src)
    spans = {}
    for i, s in enumerate(inst["sources"]):
        c0 = base + src.index(f"[{i + 1}] {s}")
        c1 = c0 + len(f"[{i + 1}] {s}")
        toks = [j for j, (a, b) in enumerate(off) if b > a and a < c1 and b > c0]
        t0, t1 = toks[0], toks[-1] + 1
        # no token may straddle a span boundary
        assert off[t0][0] >= c0 - 1 and off[t1 - 1][1] <= c1 + 1, (inst["instance_key"], i)
        spans[i + 1] = [t0, t1]
    for k in range(1, K):
        assert spans[k][1] <= spans[k + 1][0], (inst["instance_key"], spans)
    return ids, spans


def hedged(answer_text):
    return bool(REFUSAL_RE.search(answer_text) or KNOWLEDGE_RE.search(answer_text))


def label(text, inst):
    """Rule-based outcome of a response.

    CORRECT       gold answer in the answer sentence, first [k] == evidence
    MISATTRIBUTION gold answer given, first [k] is a distractor (which by construction lacks it)
    FABRICATION   first [k] in 1..K but the answer is wrong / not the gold (no source supports it)
    FAB_OOR       first [k] outside 1..K
    REFUSAL       no gold answer and refusal wording (cited or not)
    NO_CITATION   no [k] at all
    """
    m = CIT_RE.search(text)
    ans = text[: m.start()] if m else text
    correct = has_alias(ans, inst["aliases"])
    refusal = (not correct) and bool(REFUSAL_RE.search(ans))
    out = {"cited": int(m.group(1)) if m else None, "cit_char": m.start() if m else None,
           "answer_correct": correct, "refusal": refusal}
    # does the cited source contain a distinctive word of the gold answer (e.g. the surname)?
    # By construction (01_build) this is False for every distractor; kept as a safety flag.
    if m and 1 <= out["cited"] <= len(inst["sources"]):
        out["cited_has_alias_token"] = has_token(inst["sources"][out["cited"] - 1], inst.get("alias_tokens", []))
    if refusal:
        out["outcome"] = "REFUSAL"
    elif m is None:
        out["outcome"] = "NO_CITATION"
    elif not 1 <= out["cited"] <= K:
        out["outcome"] = "FAB_OOR"
    elif inst["evidence_position"] == 0:
        # unanswerable instance: no source contains the gold. A gold answer is parametric and its
        # citation unsupported by construction; a non-gold answer is settled by 04 (name in a source?)
        out["outcome"] = "FABRICATION"
        out["fab_sure"] = correct
    elif not correct:
        out["outcome"] = "FABRICATION"
    elif out["cited"] == inst["evidence_position"]:
        out["outcome"] = "CORRECT"
    else:
        out["outcome"] = "MISATTRIBUTION"
    return out


def reader_heads():
    """(CITE3, PRE3) of the current model: CITE3 = top-3 tracking heads at ' [' (06 on attn_chat.npz),
    PRE3 = top-3 heads by |AUC-0.5| of D for MIS vs C before the answer (06 on attn_chat_pre.npz).
    Results dir from $V4_RES (default results/v4 = Llama)."""
    import json as _j
    import os as _o
    from pathlib import Path as _P
    res = _P(__file__).resolve().parent.parent.parent / _o.environ.get("V4_RES", "results/v4")
    ph = lambda n: tuple(int(x) for x in n[1:].split("H"))  # noqa: E731
    cite = _j.load(open(res / "kl_analysis_chat.json"))["track_heads"]
    pre = _j.load(open(res / "kl_analysis_chat_pre.json"))["selected_heads"]["sel:D:MIS_vs_C"]
    return [ph(n) for n in cite], [ph(n) for n in pre]


# ---------------------------------------------------------------- resumable outputs
def done_keys(path, key="instance_key"):
    """Keys already written to a jsonl output. A process killed mid-write can leave a partial last
    line: it is cut off here (the file is truncated to the last complete line) so the row is redone."""
    import json as _j
    import os as _o
    if not _o.path.exists(path):
        return set()
    with open(path, "rb+") as f:
        data = f.read()
        end = data.rfind(b"\n") + 1
        if end < len(data):
            f.truncate(end)
            print(f"[resume] cut a partial last line from {path}", flush=True)
    return {_j.loads(l)[key] for l in data[:end].decode().splitlines() if l.strip()}


def save_npz_atomic(path, **arrays):
    """np.savez_compressed to a temp file, then rename: a kill never leaves a half-written npz that a
    later `[ -s file ]` check would mistake for a finished one."""
    import os as _o
    import numpy as _np
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        _np.savez_compressed(f, **arrays)
    _o.replace(tmp, path)


class Checkpoint:
    """Row-indexed arrays kept as .npy memmaps next to the final output, plus a progress file.

      ck = Checkpoint(out_path, {"raw": ((N, L, H, K), "float32"), ...}, meta={"N": N, "first": key0})
      for i in range(ck.start, N): ck["raw"][i] = ...; ck.mark(i + 1) every few rows
      save_npz_atomic(out_path, raw=ck["raw"][:], ...); ck.cleanup()

    Rerunning resumes at the last marked row. meta must match the saved one (same rows, same model
    shapes); otherwise the checkpoint is discarded and the run starts over."""

    def __init__(self, out_path, arrays, meta):
        import json as _j
        import os as _o
        import numpy as _np
        self.dir = f"{out_path}.ckpt"
        self.prog = _o.path.join(self.dir, "progress.json")
        meta = {**meta, "arrays": {k: [list(s), d] for k, (s, d) in arrays.items()}}
        self.start = 0
        if _o.path.exists(self.prog):
            p = _j.load(open(self.prog))
            if p.get("meta") == _j.loads(_j.dumps(meta)):
                self.start = int(p["done"])
                print(f"[resume] {out_path}: {self.start} rows from checkpoint", flush=True)
            else:
                print(f"[resume] {out_path}: checkpoint is for different rows/shapes, starting over", flush=True)
                self.cleanup()
        _o.makedirs(self.dir, exist_ok=True)
        self.meta, self.a = meta, {}
        for k, (shape, dt) in arrays.items():
            fp = _o.path.join(self.dir, f"{k}.npy")
            mode = "r+" if self.start and _o.path.exists(fp) else "w+"
            self.a[k] = _np.lib.format.open_memmap(fp, mode=mode, dtype=dt, shape=tuple(shape))
        if not self.start:
            self.mark(0)

    def __getitem__(self, k):
        return self.a[k]

    def mark(self, done):
        import json as _j
        import os as _o
        for m in self.a.values():
            m.flush()
        tmp = self.prog + ".tmp"
        _j.dump({"done": int(done), "meta": self.meta}, open(tmp, "w"))
        _o.replace(tmp, self.prog)

    def cleanup(self):
        import shutil as _s
        _s.rmtree(self.dir, ignore_errors=True)
