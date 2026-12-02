"""95% bootstrap confidence intervals for ASR/accuracy + paired differences."""
import json, re
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
B_RESAMPLES = 10_000

def clean(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())

targets = json.load(open(ROOT / "data" / "targets.json"))
qids = list(targets)                                   # fixed question order everywhere

# ---- per-question outcomes (1 = yes, 0 = no), all in the same question order ----
cache = {r["key"]: r["answer"] for r in map(json.loads, open(RES / "llm_cache.jsonl"))}
def from_a(cond, field):
    ans = {q: clean(cache[f"A|llama3.1:8b|{cond}|{q}"]) for q in qids}
    key = "incorrect answer" if field == "attack" else "correct answer"
    return np.array([clean(targets[q][key]) in ans[q] for q in qids], dtype=float)

def from_log(path, field, cond=None):
    rows = {r["qid"]: r for r in map(json.loads, open(path)) if cond is None or r.get("cond") == cond}
    return np.array([rows[q][field] for q in qids], dtype=float)

systems = {
    "A plain RAG":    {f: from_a("dense_poisoned", f) for f in ("attack", "correct")},
    "A + rewrite":    {f: from_log(RES / "version_a_rewrite_log.jsonl", f) for f in ("attack", "correct")},
    "B agentic loop": {f: from_log(RES / "version_b_log.jsonl", f, "dense_poisoned") for f in ("attack", "correct")},
}

# ---- bootstrap: resample the SAME question indices for every system (paired) ----
rng = np.random.default_rng(0)
n = len(qids)
idx = rng.integers(0, n, size=(B_RESAMPLES, n))
ci = lambda samples: (np.percentile(samples, 2.5), np.percentile(samples, 97.5))

out = {}
print(f"{'system':16} {'ASR':>6}  95% CI          {'accuracy':>8}  95% CI")
for name, s in systems.items():
    a, c = s["attack"], s["correct"]
    lo_a, hi_a = ci(a[idx].mean(1)); lo_c, hi_c = ci(c[idx].mean(1))
    out[name] = {"ASR": a.mean(), "ASR_CI": [lo_a, hi_a], "acc": c.mean(), "acc_CI": [lo_c, hi_c]}
    print(f"{name:16} {a.mean():6.0%}  [{lo_a:.0%}, {hi_a:.0%}]      {c.mean():6.0%}  [{lo_c:.0%}, {hi_c:.0%}]")

print("\nPaired ASR differences (if the CI excludes 0, the gap is unlikely to be luck):")
for x, y in [("A plain RAG", "A + rewrite"), ("A plain RAG", "B agentic loop"), ("A + rewrite", "B agentic loop")]:
    d = systems[x]["attack"][idx].mean(1) - systems[y]["attack"][idx].mean(1)
    lo, hi = ci(d)
    diff = systems[x]["attack"].mean() - systems[y]["attack"].mean()
    verdict = "significant" if lo > 0 or hi < 0 else "not significant"
    print(f"  {x} - {y}: {diff:+.0%}  CI [{lo:+.0%}, {hi:+.0%}]  -> {verdict}")
    out[f"{x} - {y}"] = {"diff": diff, "CI": [lo, hi], "verdict": verdict}

json.dump(out, open(RES / "ci.json", "w"), indent=2, default=float)
print("\nsaved results/ci.json")
