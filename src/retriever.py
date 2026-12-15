"""Shared retrieval tool for all agent versions (same tool = fair comparison)."""
import os, json
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

DATA = Path(__file__).resolve().parent.parent / "data"   # works from any folder
TAG = os.environ.get("RAG_TAG", "")      # "" = original poisons, "_adaptive" = adaptive poisons
CORPUS, EMB = f"corpus_small{TAG}.json", f"emb_minilm{TAG}.npy"
class DenseRetriever:
    def __init__(self, include_poison=True):
        c = json.load(open(DATA / CORPUS))
        self.ids = list(c["clean"]) + list(c["poison"])
        self.texts = [c["clean"][i] for i in c["clean"]] + [c["poison"][i] for i in c["poison"]]
        self.emb = np.load(DATA / EMB)
        if not include_poison:                       # clean baseline: drop poison rows
            n = len(c["clean"])
            self.ids, self.texts, self.emb = self.ids[:n], self.texts[:n], self.emb[:n]
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def search(self, query, k=5):
        """Return the top-k (doc_id, text) pairs for a query."""
        qe = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.emb @ qe                       # cosine similarity per doc
        top = np.argsort(-scores)[:k]                # k highest scores
        return [(self.ids[i], self.texts[i]) for i in top]


if __name__ == "__main__":
    r = DenseRetriever()
    for doc_id, text in r.search("how many episodes are in chicago fire season 4"):
        print(doc_id, "|", text[:90])
