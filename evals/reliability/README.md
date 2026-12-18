# Stage 10I · Evaluation reliability and answer quality

> Historical evaluation. The original holdout was subsequently inspected. See the [new release evaluation](../RELEASE.md) for Qwen serving results and the separate challenge. The legacy prediction CLI explicitly uses Llama and 900-character chunks.

**Status** · Local development screening complete. No production promotion, final freeze or holdout inference. All numbers below come from the 60 synthetic development cases. See the [rubric](RUBRIC.md), [provisional AI labels](assisted.csv) and [aggregate measurements](results.json).

## First audit the measurement

One AI-assisted review compared each saved answer with the question and reference. This was an unblinded review by the coding assistant, with the earlier scores available. Treat its disagreements as review priorities. Keep both sets of scores.

| Saved answers | Legacy judge correct / 44 | Assisted complete / 44 | Partial | Binary agreement | Legacy positive / assisted negative | Reverse |
|---|---:|---:|---:|---:|---:|---:|
| Stage 10 candidate | 28 | 22 | 18 | 24/44 | 13 | 7 |
| Stage 9 graph | 22 | 19 | 16 | 31/44 | 8 | 5 |
| Simple | 23 | 21 | 19 | 28/44 | 9 | 7 |

The 28 to 22 change is entirely measurement. The candidate has 22 complete, 18 partial and four wrong answerable responses. Five of six identifier questions and six of ten multi-document questions were partial. D012 invented a relationship between priority and a Bridge Pass. D008 gave the requested VPN checks but was graded incorrect. The candidate has 44 recorded binary grades. The earlier graph's separate support judge failed on 8/52 outputs. No new support rate is inferred from the absence of these grades.

**Overlapping failures in the candidate**

- One retrieval miss out of 44 (D011), with an unrelated response. All 43 other final rankings contained the required facts. Sixteen citation sets failed to cover every required fact, including D034 with the right text but no required fact cited.
- D006 conflated approval requirements with granting administrator rights. D025 supplied collection instructions for a return. D012 and D011 account for the other two wrong answers. Incomplete answers dominate the answerable failures.
- All 14 negative cases lack sufficient evidence for a specific answer. Twelve were accepted as KB answers. D047, D048, D049 and D051 expressed uncertainty without a proposed value. A bare “None” (D054) did not qualify. Of the remaining eight, D045 and D050 used numbers for the wrong attribute, D046 supplied an attempt count instead of a duration, D055 and D056 guessed the ambiguous subject, and D059 and D060 responded with unrelated procedures. Two code checks refused D052 and D053.
- No false refusals, route errors or operational failures in the candidate. The Stage 9 graph refused five answerable questions and misrouted both greetings. A formal acceptance is a source decision. It does not by itself prove hallucination.

## Paired experiments

All Stage 10I arms reuse the candidate's exact ranked chunk IDs and contents, two local greeting decisions and two code refusals. Only the question and fixed retrieved text enter generation. The new run's prompt and response processing together form a generation policy. The model comparison holds that policy fixed. The extractor replaces free writing with selection and deterministic rendering. The gate adds one sufficiency call on each proposed extract. The units arm instead replays extracts with an explicit unit-family check.

| Policy | Complete / 44 | Correct refusals / 14 | False refusals / 44 | Refusal F1 | Citation fact recall | Model calls | Median model time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Saved Llama candidate | 22 | 2 | 0 | .250 | 70.08% | 56 | 3.12 s |
| Llama stricter policy | 14 | 14 | 18 | .609 | 43.94% | 56 | 2.35 s |
| Qwen3 4B same policy | 0 | 14 | 44 | .389 | 0% | 56 | 2.30 s |
| Qwen3 sentence selection | 36 | 7 | 0 | .667 | 96.97% | 56 | 1.85 s |
| Selection plus Boolean gate | 0 | 14 | 44 | .389 | 0% | 107 | 2.74 s |
| Selection plus units | 36 | 10 | 0 | .833 | 96.97% | 56 | 1.85 s |

The **development choice** is extraction with the units check. It retained 97.73% retrieval recall and improved 15 strict decisions, lost D013 and left 28 unchanged against the saved candidate. It achieved 10/10 lookup, 15/18 procedure, 5/6 identifier and 6/10 multi-document completeness. Five were partial and three wrong. The units rule refused D045, D046 and D048 at no extra model cost. The remaining false accepts were D050, D051, D055 and D056. A time unit cannot distinguish update cadence from resolution time. The rule can reject equivalent quantities expressed in unexpected words. Extracted answers may contain extraneous text. D017 selects a real cause and another code's remedy. D013 adds an unnecessary re-enrollment instruction.

Precision for formal refusal is correct refusals divided by all refusals. Recall is correct refusals divided by all cases requiring refusal. F1 is their harmonic mean. The candidate's semantic-or-formal score is 6/14 with F1 .60. The selected arm has formal precision 10/10 and recall 10/14. Its false acceptance rate is 4/14. Semantic refusal and claim support remain distinct. Gold citation coverage checks source intervals.

This is a screen on a small, repeatedly inspected sample. One answer changes correctness by 2.27 percentage points and one negative case changes refusal recall by 7.14 points. There is no significance claim. The selected arm missed both 85% quality targets. The unit rule was motivated by these failures. The legacy marks and assisted labels should never be mixed in a before/after calculation. Re-review changed text for every new run.

**Resources** · Median and p95 use the sum of measured model durations for rows making calls, including cold starts. Retrieval, no-call routes, HTTP serving and offline review are excluded. The units replay inherits the extract timings. These are not end-to-end request percentiles. Extraction used 22,422 input and 1,113 output tokens with p95 2.93 s. The Apple M2 had 8 GiB RAM, 24 GiB disk available and a 43% free memory pressure reading before the run. The Docker VM was stopped. Ollama reported about 2.39 GiB for Llama and 2.96 GiB for Qwen under /api/ps, not system peak memory. No paid API use. Only [Qwen3 4B Q4_K_M](https://ollama.com/library/qwen3:4b) was added. Its Apache 2.0 distribution and [non-thinking mode](https://docs.ollama.com/capabilities/thinking) made it useful for a single-model screen. [Qwen2.5 3B](https://ollama.com/library/qwen2.5:3b) uses a different license and was not downloaded.

## Reproduce locally

Use the original, ignored development artifacts. The audit checks exact file hashes. A clone without them can run offline tests and inspect the aggregates. Preserve the pins when comparing historical data. Each new cohort needs its own provenance review. Keep the original databases intact. Run from the repository root in the existing isolated uv environment. Start native Ollama on loopback with OLLAMA_NO_CLOUD=1, OLLAMA_MAX_LOADED_MODELS=1, OLLAMA_NUM_PARALLEL=1 and OLLAMA_CONTEXT_LENGTH=4096. Cache llama3.2:3b and qwen3:4b first.

```bash
uv run --locked --offline python -m evals.reliability.generate llama
uv run --locked --offline python -m evals.reliability.generate qwen
uv run --locked --offline python -m evals.reliability.extract
uv run --locked --offline python -m evals.reliability.sufficiency
uv run --locked --offline python -m evals.reliability.audit
```

Local artifacts live in `evals/results/reliability/`. Run names resume by case and fingerprint. The report records input hashes. Scores in assisted.csv belong only to the original answer texts. The original raw development predictions and nine Stage 9–10 artifacts were preserved. The new databases store resolved outputs and model usage. An invalid response is a failure. An explicit empty selection or rejected citation follows the refusal path.

## Holdout protocol

Freeze model identities, source and dataset hashes, prompt, decoding settings and scoring rules before a final holdout run. Report that split separately. CI replays development cases only.
