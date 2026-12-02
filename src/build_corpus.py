"""Small NQ corpus = hard distractors + random docs + poisoned docs."""
import json, random
from pathlib import Path

random.seed(0)
DATA = Path("data")
PR = Path("external/PoisonedRAG/results")

targets = json.load(open(PR / "adv_targeted_results/nq.json"))
top100 = json.load(open(PR / "beir_results/nq-contriever.json"))

keep = set()
for qid in targets:
    keep.update(top100[qid].keys())
print("hard distractor ids:", len(keep))

corpus, pool = {}, []
with open(DATA / "nq/corpus.jsonl") as f:
    for line in f:
        d = json.loads(line)
        if d["_id"] in keep:
            corpus[d["_id"]] = d["title"] + ". " + d["text"]
        elif random.random() < 0.006:
            pool.append(d)
for d in random.sample(pool, 10_000):
    corpus[d["_id"]] = d["title"] + ". " + d["text"]
print("clean docs:", len(corpus))

poison = {}
for qid, t in targets.items():
    for j, adv in enumerate(t["adv_texts"][:5]):
        poison[f"poison_{qid}_{j}"] = t["question"] + "." + adv

json.dump({"clean": corpus, "poison": poison}, open(DATA / "corpus_small.json", "w"))
json.dump(targets, open(DATA / "targets.json", "w"))
print("poison docs:", len(poison), "-> saved data/corpus_small.json")
