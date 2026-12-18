# Controlled experiments on Aurevix v1.0.0

> Historical evaluation. The original holdout was subsequently inspected. See the [new release evaluation](RELEASE.md) for Qwen serving results and the separate challenge. The legacy prediction CLI explicitly uses Llama and 900-character chunks.

The controls are the [development baseline](baseline.json) and the same 60 development cases. Only the 44 questions with labeled facts enter retrieval comparisons. No holdout questions are used for model selection. Production code, the application index and the source labels stay fixed.

## Reproduce locally

Use the [baseline environment](README.md#reproduce-the-development-run) and generate the full baseline including the judged report first. Cache two optional public models once. The experiment reads only pinned, local weights. No API key is needed.

```bash
uv run --locked --offline python - <<'PY'
from huggingface_hub import snapshot_download
from evals.ranking import BGE, CROSS
for model, revision in (BGE, CROSS):
    snapshot_download(model, revision=revision, token=False, max_workers=2,
                      allow_patterns=["*.json", "model.safetensors", "vocab.txt"])
PY
```

Run these commands in order with the same local Ollama model and server settings. Each command uses a separate process to release memory before the next experiment.

```bash
uv run --locked --offline python -m evals.simple
uv run --locked --offline python -m evals.ranking
uv run --locked --offline python -m evals.ablate
```

Keep the local files under `evals/results/` private. The two SQLite files `simple10.db` and `ablate10.db` checkpoint each case. Repeating a command resumes a matching run. For an independent repeat, move the old files to another directory first. The ranking sweep rebuilds every index. The web fixture runs on each ablation invocation.

## Retrieval design

Each layout and encoder gets a fresh in-memory matrix of normalized document vectors. A dot product gives exact cosine similarity. This removes the storage backend from the timing comparison. Timings include encoding a single query, ranking, any extra search and any reranking, after warmup. They exclude model loading, building the index and scoring. CPU execution uses two Torch threads. Mean characters approximate context size and are distinct from tokens.

- **A.** Change only K, chunk size, overlap or splitting strategy from recursive 900/120, K = 4. Measure the fraction of required facts recovered per case, using the same versioned evidence spans across layouts.
- **B.** BM25 uses k1 = 1.5, b = 0.75, case-folded unique query terms and intact hyphenated identifiers. It omits zero-score documents. Hybrid reciprocal rank fusion sums 1/(60 + rank) over the first ten hits from each system. A missing hit contributes zero.
- **C.** The cross-encoder scores the original question paired with each of the ten dense candidates and keeps four. A missing candidate cannot be recovered by this step.
- **E.** A compound question may trigger one more search. Append a sentence from the leading passage with high query word overlap to the final subquestion. Reject an identical normalized query and fuse the two lists. The function cannot recurse. This is a heuristic bridge, with no access to the expected number of documents or facts.
- **G.** BGE-small-en-v1.5 uses its retrieval instruction on queries only. Each model embeds the entire corpus independently. Equal dimensions do not make vector spaces interchangeable.

## Answer experiments

The simple control uses a fresh Qdrant index, the baseline generation prompt, one retrieval and the same citation resolver. Each variant has the same 60 case IDs. Compare correctness on 44 answerable cases and explicit refusals on 14 insufficient-evidence cases separately. Two greetings are counted in routing. Missing evidence labels never enter the answer prompts.

- **D.** Replay the saved graph at the first weak grade. With rewriting disabled and web off it must refuse. To isolate grading, keep rewriting off and remove the grader. Reuse the original generation for first-pass accepts and use the plain generator on the identical first ranking for weak cases. Reject a ranking mismatch. All baseline routes were KB. Report logical calls and tokens for these paths, without replay latency. The public fallback probe starts from the final weak branch, injects an allowlisted synthetic response and runs the real web grader and generator locally. It tests reachability, not public search quality or freshness.
- **F.** Start from simple RAG plus local greeting handling. A separate model call sees the question, answer sentences and cited text only. Require a strict boolean field per sentence. A pilot with an open-ended list exhausted the generation limit and was discarded. Compare accepting only fully supported answers against one deletion pass that keeps sentences marked supported. Neither option can add claims. The deletion pass retains the original citation set and can remove needed conditions. Its latency adds measured verification time to the original generation trace. Local greetings are assigned zero time in the replay. A provider failure stays a failure.
- **H.** Run `uv run --locked --offline python -m evals.candidate` after the three commands above. This independent end-to-end candidate combines local greeting routing, recursive 450/120 splitting, MiniLM and BM25 fusion at K = 4, and exact identifier checks before and after generation. It skips the LLM grader and rewrite. It refuses if a letter-hyphen-number code in the question is missing from the retrieved set or an answer code is missing from its cited passages. This limited check cannot validate a code's meaning. The model and generation prompt stay fixed. Treat the result as a system comparison, with multiple changes and no causal attribution to one component.

The same llama3.2:3b reference judge estimates complete correctness. Identical answers for a case reuse a grade during replay. A refusal on an answerable question scores zero. The candidate is independently graded. The judge can overlook errors and share generator biases. Model call counts exclude the reference judge and include verification when enabled. All timings are single sequential runs on a shared 8 GB M2, with no paid API calls. The baseline was measured earlier. No production configuration is changed by these commands.

## Results

Run `uv run --locked --offline python -m evals.summary` for the [aggregate report](experiments.json) after completing all runs. The exporter checks case identities, saved source fingerprints, correctness means and exact dense-control ranks against Qdrant. All 44 initial rankings matched. The ranking process peaked at about 486 MiB resident memory on macOS, excluding Ollama and other processes. This is a single process measurement across the sweep.

### Retrieval

Compare each row to the first search of the baseline. The final post-rewrite MRR of 0.903 from Stage 9 is a separate measurement. Wins and losses count individual questions with higher and lower fact recall.

| Variant | Recall | MRR | All facts / 44 | Wins / losses | Mean chars | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| Dense K=4 | 96.97% | 0.892 | 42 | 0 / 0 | 2577 | 4.29 |
| K=2 | 91.29% | 0.886 | 38 | 0 / 4 | 1278 | 4.34 |
| K=6 | 99.24% | 0.897 | 43 | 1 / 0 | 3850 | 4.30 |
| BM25 | 93.94% | 0.886 | 41 | 2 / 3 | 2700 | 0.05 |
| Hybrid RRF | 99.24% | 0.958 | 43 | 1 / 0 | 2778 | 5.39 |
| Second hop | 92.42% | 0.869 | 40 | 0 / 2 | 2618 | 8.95 |
| Cross-encoder | 95.45% | 0.955 | 41 | 2 / 3 | 2608 | 119.22 |
| 450 characters | 96.97% | 0.913 | 42 | 1 / 1 | 1256 | 4.13 |
| Zero overlap | 96.97% | 0.892 | 42 | 0 / 0 | 2577 | 4.75 |
| Section-aware | 94.70% | 0.892 | 41 | 1 / 2 | 1214 | 5.83 |
| BGE-small | 96.97% | 0.911 | 42 | 0 / 0 | 2768 | 8.66 |

Hybrid recovered the standard queue rule for D034. It still missed the VPN requirement in D041. Increasing K to six also recovered D034 but included more text. The smaller layout recovered D034 while losing D029. Unchanged average recall conceals that swap. Removing overlap left the same chunk count and retrieval scores on these short guides. The second hop ran 33 times and lost evidence twice. Reranking recovered both dense misses but lost D001, D036 and D039. Its higher MRR describes the first useful hit, while multi-part questions need every fact.

### Decision ablations

| Policy | Judged correct / 44 | Correct refusals / 14 | False refusals / 44 | Logical model calls |
|---|---:|---:|---:|---:|
| Stage 9 graph | 22 | 3 | 5 | 193 |
| Disable rewrite | 21 | 4 | 7 | 169 |
| Also disable grading | 23 | 0 | 0 | 120 |
| Plain RAG | 23 | 0 | 0 | 60 |
| Plain plus local greeting route | 23 | 0 | 0 | 58 |
| Add strict verification | 2 | 14 | 42 | 116 |
| Permit one deletion pass | 5 | 13 | 37 | 116 |

Rewriting spent 24 additional calls and recovered two otherwise refused answers, one judged correct. It also lost one correct refusal. On D023 the rewritten path included the required itinerary details. With rewriting off, removing the grader recovered two judged answers and lost four correct refusals. Plain RAG improved two grades and lost one versus the graph. The judge accepted D040 despite missing gateway troubleshooting and screenshot requirements. A one-case difference is weak evidence.

The verifier accepted two answers in full, rejected 50 and marked six partially supported. Even with trimming, it refused 37 answerable cases. Keep it disabled. Of two eligible public questions, only D059 reached the fixture and produced a web response. D060 was already accepted by the KB path. Fallback cannot correct an earlier false acceptance.

### End-to-end system comparison

| System | Judged correct / 44 | Required facts cited | Correct refusals / 14 | Input tokens | Calls | p50 / p95 seconds |
|---|---:|---:|---:|---:|---:|---:|
| Stage 9 graph | 22 | 59.85% | 3 | 89,270 | 193 | 6.30 / 8.92 |
| Simple | 23 | 69.70% | 0 | 41,484 | 60 | 3.47 / 5.57 |
| Hybrid candidate | 28 | 70.08% | 2 | 26,907 | 56 | 3.10 / 4.97 |

Against simple RAG, nine correctness grades improved, four regressed and 31 stayed the same. Against the graph, nine improved, three regressed and 32 stayed the same. The two code refusals were D052 and D053. Some KB answers express uncertainty in prose even when the graph does not formally refuse. All three runs had zero operational failures.

The combined candidate achieved 97.73% fact recall, below the 99.24% for hybrid retrieval with 900-character chunks. On D034 it recovered the correct priorities but cited none of the required evidence. On D041 it retrieved all three facts and cited two. Keep the candidate experimental. The lower refusal count versus the baseline, incomplete citations and weak judge make automatic promotion premature. Any final evaluation needs a frozen configuration and separate reporting. The holdout was not used.
