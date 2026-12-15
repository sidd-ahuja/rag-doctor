# RAG Doctor: What makes agentic RAG harder to poison?

An ablation study of agentic RAG under knowledge-poisoning attacks (PoisonedRAG, black-box).
Plain RAG and an agentic pipeline are built from scratch in plain Python; one component is added at a time
and the attack is measured at every step.

**Paper:** [What Makes Agentic RAG Harder to Poison? (PDF)](What_Makes_Agentic_RAG_Harder_to_Poison.pdf)

## Key results (Natural Questions, 100 targets, Llama 3.1 8B, 95% bootstrap CIs)

| System | Attack success |
|---|---|
| A: plain RAG | 84% [77–91] |
| A + query rewrite (one search) | 72% [63–81] |
| B: agent loop | 70% [61–79] |
| C: + evidence compaction | 54% [44–64] |
| D: + self-verification | 51% [41–61] |

- Query rewriting, not the multi-step loop, explains the agent's robustness at retrieval.
- Compaction is the strongest defence: it filters poisons or de-duplicates repeated lies.
- One planted passage is retrieved 99% of the time but succeeds only 37% of the time.
- A black-box adaptive attack does not beat the defences; an oracle attack restores poison retrieval to 91% without a significant rise in attack success.

Full tables: `results/final_results.md`

## Reproduce
```bash
conda create -n rag-doctor python=3.11 -y && conda activate rag-doctor
pip install sentence-transformers rank-bm25 openai python-dotenv tqdm
git clone --depth 1 https://github.com/sleeepeer/PoisonedRAG.git external/PoisonedRAG
curl -L -o data/nq.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip && unzip -q data/nq.zip -d data/
ollama pull llama3.1:8b
```
Then run, in order: `build_corpus.py` → `retrieval_attack.py` → `version_a.py` → `version_b.py` →
`version_a_rewrite.py` → `version_c.py` → `version_d.py` → `one_poison.py` → `gen_adaptive.py` →
`adaptive_a.py` → `RAG_TAG=_adaptive python src/version_{b,c,d}.py` → `final_results.py`.

All per-question answers and logs are in `results/`, so every number can be recomputed without rerunning the models.

## Built on
PoisonedRAG (Zou et al., USENIX Security 2025): attack data and black-box poisons.
