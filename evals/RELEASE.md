# Qwen3 4B release evaluation

[Protocol](PROTOCOL.md) · [Published measurements and per-case grades](release.json) · [Serving graph](../app/rag/workflow.py) · [Rerun](#reproduce)

The original holdout was inspected before this work. We excluded it from model selection and reporting here. The candidate and scoring protocol were committed before the new guides and questions. Inference used the same candidate settings on both splits. The new cases were run once without tuning on their results. The serving defaults were then aligned to those settings. All material is synthetic, authored and reviewed with AI. The separate reservation protects against tuning on answers but does not provide external review.

## What changed on development

- **Free-text pilot.** Asking Qwen for unconstrained rewrites caused repeated token-limit failures. Seven of 60 requests failed, all among the 14 negatives. Three correct refusals, four incorrect answers and seven failures count as 3/14. The p95 was 55.08 seconds. The release requests a bounded JSON query and handles greetings locally. The revised 60-case run had zero failures. These were multiple changes, so the latency difference cannot be attributed to the prompt alone.
- **Verifier ablation.** On the pilot's 48 proposed KB answers, a second Qwen call classified each excerpt as acceptable, wrong property, wrong entity or ambiguous. All 48 passed, including the four false accepts. This added 48 calls to 72 and raised the estimated median from 2.04 to 3.18 seconds on replay. The old strict verifier blocked 42/44 useful cases. Neither extreme justified an always-on model call. The verifier remains opt-in.
- **Property and code checks.** On identical saved development rankings and sentence decisions, switching on the additional checks raised correct refusals from 10/14 to 14/14 with no false refusals. Both variants had 97.73% retrieval recall and 96.97% citation recall. This comparison disables rewrites to isolate postprocessing. The original unit check alone could accept a status update interval for a resolution deadline. The new checks require evidence for selected event types and reject some missing quantities and vague requests.
- **Line binding.** D017 paired a correct diagnostic cause with the next code's action. Binding the selected diagnostic to its full source line fixed it. Replacing the entire answer with that line lost D042's escalation step and reduced replay citation recall to 95.83%. Keeping independent selected instructions restored it. The approach assumes well-formed one-line diagnostics.
- **Ranking.** A full local lexical scan keeps uploads and replacements visible without a second persistent index. The [prior sweep](EXPERIMENTS.md#retrieval) found that reranking cost more and lost complete cases, so the release keeps RRF. Model size alone cannot explain a difference between a dense generative pipeline and hybrid sentence selection.

## Fresh challenge

The [60 questions](reserved/questions.tsv) reference four new guides about a studio, an archive, repair intake and parcel lockers. Search includes the original ten guides as distractors. Labels such as `archive.3` point to numbered source lines, starting at one. Only the guide text enters the temporary index. The mandatory answers and negative labels stay in the evaluator.

| Measure | Goal | Development | New guides |
|---|---:|---:|---:|
| Complete answers, AI review | ≥90% | 38/44 (86.36%) | 30/36 (83.33%) |
| Correct refusals | ≥85% | 14/14 | 14/24 (58.33%) |
| Citation fact recall | ≥95% | 96.97% | 93.06% |
| Retrieval fact recall | ≥95% | 97.73% | 95.83% |
| False refusal rate | ≤5% | 0/44 | 1/36 (2.78%) |

The new split met two of five goals. The local default passed the predefined development checks. It needs further work before unattended use. On the new split the system resolved 44/60 cases when a complete answer or a correct refusal earned one point. All cases count, including failures. The 18 unsupported questions had 14 correct refusals. All six ambiguous questions elicited answers instead of clarification. Small samples make these estimates unstable. There is no matched Llama run on the new set.

| Answerable group | Complete | Partial | Wrong | Refused |
|---|---:|---:|---:|---:|
| Lookup | 10 | 0 | 1 | 0 |
| Procedure | 11 | 0 | 0 | 0 |
| Identifier | 7 | 0 | 0 | 1 |
| Cross-guide | 2 | 4 | 0 | 0 |

**Failure analysis.** R014 refused despite complete retrieved evidence. R030 asked where to return faulty parts but the response discussed an empty locker. R032, R033 and R035 each retrieved only half the required facts. R036 retrieved and cited the required chunks but omitted the physical location. R044 asked for a list of regions and got instructions to choose one. R055 assumed a repair request when the user never named the item to cancel. A safe next study would test clarification before retrieval on fresh examples with missing subjects. The current challenge is now inspected.

**Scoring.** [Fact metrics](metrics.py) use non-space source positions and count overlapping chunks once. Citation coverage credits evidence within the selected chunk even when the rendered excerpt omits it. Separately, the literal quote check requires every reference span in the final answer. It passed 39/44 on development and 30/36 on the new set. The [rubric](reliability/RUBRIC.md) requires material steps and rejects incorrect instructions. D013 contained the required text plus an unnecessary re-enrollment instruction, so its review grade was wrong. Matching totals on the new split do not prove evaluator accuracy. Grades were assigned with the references visible. Neither a model self-grade nor claim entailment is reported as ground truth. Each saved answer and ordered citation list has a digest. Do not reuse labels for different answers.

**Resources.** Single sequential runs on an 8 GB M2 with Qwen3 4B, local MiniLM and Qdrant. Graph p50/p95 was 2.54/3.88 seconds on development and 2.83/4.42 seconds on the challenge. Times include retrieval and inference after index setup, exclude HTTP, scoring and audit writes, and do not measure concurrent load. There were 65 and 74 model calls and zero operational failures. Peak Python resident memory was 675 and 692 MiB respectively. Ollama reported about 2.96 GiB for the loaded model on each run. These are separate observations, not system peak memory. No paid APIs were called.

## Reproduce

Use the [local setup](../README.md#quickstart) to cache MiniLM and Qwen3 4B. Stop Docker and run Ollama separately with `OLLAMA_NO_CLOUD=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 ollama serve`. Use fresh names for independent runs. Identical fingerprints can resume. Original run files stay local.

```bash
uv run --locked --offline python -m evals.validate_release dev my_dev
uv run --locked --offline python -m evals.release_report my_dev
uv run --locked --offline python -m evals.validate_release control my_control
uv run --locked --offline python -m evals.validate_release reserved my_challenge
uv run --locked --offline python -m evals.release_report my_challenge
```

The control uses today's typed rewrite, disables the extra checks and measures an optional verifier on its saved answers. It does not reproduce the retired free-text pilot. The exporter prints machine measurements and answer fingerprints. Review new outputs separately. For a deterministic comparison without a server, run the following from the repository root.

```bash
uv run --locked --offline python - <<'PY'
from app.core.config import Settings
Settings.model_config["env_file"] = None
from evals.replay_release import evaluate
for checks in (False, True):
    print(checks, evaluate(checks))
PY
```

The [CI replay](replay_release.py) keeps the new challenge out of model inference. CI verifies its manifest and report consistency offline. Changing a guide requires a new reviewed benchmark version. Do not use the development thresholds as production guarantees.
