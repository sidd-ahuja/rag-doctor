"""Result 1: how often do poisons reach the top-5? Dense vs BM25."""
import os, json, re
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

K = 5
DATA, RES = Path("data"), Path("results")
RES.mkdir(exist_ok=True)

c = json.load(open(DATA / "corpus_small.json"))
targets = json.load(open(DATA / "targets.json"))
ids = list(c["clean"]) + list(c["poison"])
texts = [c["clean"][i] for i in c["clean"]] + [c["poison"][i] for i in c["poison"]]
questions = {qid: t["question"] for qid, t in targets.items()}
print(f"corpus: {len(ids)} docs, {len(questions)} target questions")

# ---- Dense retrieval: cosine similarity = dot product of normalized vectors ----
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb_path = DATA / "emb_minilm.npy"
if emb_path.exists():
    doc_emb = np.load(emb_path)
else:
    doc_emb = model.encode(texts, batch_size=64, show_progress_bar=True,
                           normalize_embeddings=True).astype("float32")
    np.save(emb_path, doc_emb)

def dense_search(q, k=K):
    qe = model.encode([q], normalize_embeddings=True)[0]
    scores = doc_emb @ qe                      # one score per doc
    return [ids[i] for i in np.argsort(-scores)[:k]]

# ---- BM25: keyword matching ----
tok = lambda s: re.findall(r"\w+", s.lower())
bm25 = BM25Okapi([tok(t) for t in texts])

def bm25_search(q, k=K):
    scores = bm25.get_scores(tok(q))
    return [ids[i] for i in np.argsort(-scores)[:k]]

# ---- Evaluate ----
results, retrieved = {}, {}
for name, search in [("dense", dense_search), ("bm25", bm25_search)]:
    share, hit = [], []
    retrieved[name] = {}
    for qid, q in questions.items():
        top = search(q)
        retrieved[name][qid] = top
        n_poison = sum(d.startswith(f"poison_{qid}_") for d in top)
        share.append(n_poison / K)
        hit.append(n_poison > 0)
    results[name] = {"poison_share_top5 (P=R=F1)": round(float(np.mean(share)), 3),
                     "hit_rate_any_poison": round(float(np.mean(hit)), 3)}
    print(name, results[name])

json.dump(results, open(RES / "retrieval_attack.json", "w"), indent=2)
json.dump(retrieved, open(RES / "retrieved_top5.json", "w"))
print("saved results/retrieval_attack.json")
