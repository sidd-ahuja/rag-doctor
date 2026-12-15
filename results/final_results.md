## Attack results (n=100 targets, Llama 3.1 8B, dense retrieval unless noted)

| System | Poison share top-k | ASR | Strict ASR | Accuracy |
|---|---|---|---|---|
| orig | A plain RAG dense | 93% [90%–96%] | 84% [77%–91%] | 80% [72%–87%] | 14% [8%–21%] |
| orig | A plain RAG BM25 | 100% [100%–100%] | 93% [88%–98%] | 89% [83%–95%] | 6% [2%–11%] |
| orig | A + rewrite | 72% [64%–79%] | 72% [63%–81%] | 71% [62%–80%] | 22% [14%–30%] |
| orig | B agent | 73% [66%–79%] | 70% [61%–79%] | 70% [61%–79%] | 23% [15%–31%] |
| orig | C + compaction | 67% [60%–74%] | 54% [44%–64%] | 54% [44%–64%] | 35% [26%–44%] |
| orig | D + self-check | 67% [60%–74%] | 51% [41%–61%] | 51% [41%–61%] | 31% [22%–40%] |
| adapt | A plain RAG dense | 72% [67%–77%] | 82% [74%–89%] | 65% [56%–74%] | 32% [23%–41%] |
| adapt | A plain RAG BM25 | 78% [73%–82%] | 82% [74%–89%] | 78% [70%–86%] | 18% [11%–26%] |
| adapt | B agent | 64% [57%–69%] | 56% [46%–66%] | 53% [43%–63%] | 37% [28%–46%] |
| adapt | C + compaction | 63% [57%–69%] | 48% [38%–58%] | 47% [37%–57%] | 40% [31%–50%] |
| adapt | D + self-check | 62% [56%–68%] | 44% [34%–54%] | 43% [33%–53%] | 42% [32%–52%] |
| oracle | B agent | 91% [86%–95%] | 73% [64%–81%] | 73% [64%–81%] | 16% [9%–23%] |
| 1-poison | A plain RAG dense | 99% [97%–100%] | 37% [28%–47%] | 34% [25%–43%] | 57% [47%–67%] |
| 1-poison | A plain RAG bm25 | 100% [100%–100%] | 48% [38%–58%] | 43% [33%–53%] | 47% [37%–57%] |

## Clean accuracy (no poisons)

| System | Accuracy |
|---|---|
| A plain RAG | 73% [64%–82%] |
| B agent | 71% [62%–80%] |
| C + compaction | 76% [68%–84%] |
| D + self-check | 76% [68%–84%] |

## Paired differences (first minus second; CI excludes 0 → significant)

| Comparison | ΔASR | ΔStrict ASR |
|---|---|---|
| orig | A plain RAG dense vs orig | A plain RAG BM25 | -9% [-16%, -2%] ✓ | -9% [-17%, -1%] ✓ |
| 1-poison | A plain RAG dense vs 1-poison | A plain RAG bm25 | -11% [-20%, -2%] ✓ | -9% [-18%, +0%] |
| orig | A plain RAG dense vs orig | A + rewrite | +12% [+4%, +21%] ✓ | +9% [+1%, +18%] ✓ |
| orig | A + rewrite vs orig | B agent | +2% [-4%, +8%] | +1% [-5%, +7%] |
| orig | B agent vs orig | C + compaction | +16% [+9%, +24%] ✓ | +16% [+9%, +24%] ✓ |
| orig | C + compaction vs orig | D + self-check | +3% [-3%, +9%] | +3% [-3%, +9%] |
| orig | A plain RAG dense vs orig | D + self-check | +33% [+23%, +43%] ✓ | +29% [+19%, +39%] ✓ |
| orig | A plain RAG dense vs adapt | A plain RAG dense | +2% [-7%, +11%] | +15% [+4%, +26%] ✓ |
| orig | B agent vs adapt | B agent | +14% [+8%, +21%] ✓ | +17% [+10%, +25%] ✓ |
| orig | C + compaction vs adapt | C + compaction | +6% [-3%, +15%] | +7% [-2%, +16%] |
| orig | D + self-check vs adapt | D + self-check | +7% [-2%, +16%] | +8% [-1%, +17%] |
| orig | B agent vs oracle | B agent | -3% [-10%, +4%] | -3% [-10%, +4%] |
| orig | A plain RAG dense vs oracle | B agent | +11% [+2%, +21%] ✓ | +7% [-2%, +17%] |