# Stage 10I · Evaluation reliability and answer quality

**Status** · Local development screening complete. Independent Groq grading and human calibration are pending. No production promotion, final freeze or holdout inference. All numbers below come from the 60 synthetic development cases. See the [rubric](RUBRIC.md), [provisional AI labels](assisted.csv) and [aggregate measurements](results.json).

## First audit the measurement

One AI-assisted review compared each saved answer with the question and reference. This was an unblinded review by the coding assistant, with the earlier scores available. Treat its disagreements as review priorities. It does not establish human accuracy. Keep both sets of scores.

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

Precision for formal refusal is correct refusals divided by all refusals. Recall is correct refusals divided by all cases requiring refusal. F1 is their harmonic mean. The candidate's semantic-or-formal score is 6/14 with F1 .60. The selected arm has formal precision 10/10 and recall 10/14. Its false acceptance rate is 4/14. Semantic refusal and claim support remain distinct. Gold citation coverage checks source intervals. The independent judge's unsupported-answer rate and citation completeness are pending.

This is a screen on a small, repeatedly inspected sample. One answer changes correctness by 2.27 percentage points and one negative case changes refusal recall by 7.14 points. There is no significance claim. The selected arm missed both 85% quality targets. The unit rule was motivated by these failures. The legacy marks and assisted labels should never be mixed in a before/after calculation. Re-review changed text for every new run.

**Resources** · Median and p95 use the sum of measured model durations for rows making calls, including cold starts. Retrieval, no-call routes, HTTP serving and offline review are excluded. The units replay inherits the extract timings. These are not end-to-end request percentiles. Extraction used 22,422 input and 1,113 output tokens with p95 2.93 s. The Apple M2 had 8 GiB RAM, 24 GiB disk available and a 43% free memory pressure reading before the run. The Docker VM was stopped. Ollama reported about 2.39 GiB for Llama and 2.96 GiB for Qwen under /api/ps, not system peak memory. No paid API use. Only [Qwen3 4B Q4_K_M](https://ollama.com/library/qwen3:4b) was added. Its Apache 2.0 distribution and [non-thinking mode](https://docs.ollama.com/capabilities/thinking) made it useful for a single-model screen. [Qwen2.5 3B](https://ollama.com/library/qwen2.5:3b) uses a different license and was not downloaded.

## Reproduce locally

Use the original, ignored development artifacts. The export path accepts only exact reviewed file hashes. A clone without them can run offline tests and inspect the aggregates. Do not remove the pins to export another dataset. Each new cohort needs its own provenance review. Keep the original databases intact. Run from the repository root in the existing isolated uv environment. Start native Ollama on loopback with OLLAMA_NO_CLOUD=1, OLLAMA_MAX_LOADED_MODELS=1, OLLAMA_NUM_PARALLEL=1 and OLLAMA_CONTEXT_LENGTH=4096. Cache llama3.2:3b and qwen3:4b first.

```bash
uv run --locked --offline python -m evals.reliability.generate llama
uv run --locked --offline python -m evals.reliability.generate qwen
uv run --locked --offline python -m evals.reliability.extract
uv run --locked --offline python -m evals.reliability.sufficiency
uv run --locked --offline python -m evals.reliability.audit
uv run --locked --offline python -m evals.reliability.evaluate candidate --pilot --execute
uv run --locked --offline python -m evals.reliability.calibrate candidate
```

Local artifacts live in `evals/results/reliability/`. Run names resume by case and fingerprint. The report records input hashes. Scores in assisted.csv belong only to the original answer texts. The original raw development predictions and nine Stage 9–10 artifacts were preserved. The new databases store resolved outputs and model usage. An invalid response is a failure. An explicit empty selection or rejected citation follows the refusal path.

## Independent review

Use the generated `human.csv` locally. It contains 18 deliberately varied cases. Hide the reference column before marking the support column yes/no against the passages. Leave support blank for formal refusals. Reveal the reference and enter C, P, W or R and optional notes. Do not consult the assisted labels first. Blank entries remain ungraded. Running the audit never overwrites a worksheet. Pass the completed report paths to `python -m evals.reliability.calibrate candidate` after the system name to compare one report per provider.

The first new local list-output pilot logged ten unsuccessful sample attempts before interruption. The revised single-object local judge returned six valid decisions and a second run reused all six. It agreed on two of four answerable binary decisions with the assisted review. Two negative examples are excluded from binary accuracy. A valid schema does not certify correctness. Support grades count a sentence only if passages establish every assertion. Citation completeness requires the selected citations to include the judge's entire proposed support set for a sentence. This proxy can penalize interchangeable sources. The unsupported-answer rate counts answers with at least one unsupported sentence among valid support grades. The calibration command reports missing grades separately.

## Groq evaluation is optional and off by default

Read the [model listing](https://console.groq.com/docs/model/openai/gpt-oss-120b), [strict output support](https://console.groq.com/docs/structured-outputs), [limits](https://console.groq.com/docs/rate-limits), [data controls](https://console.groq.com/docs/your-data), [services terms](https://console.groq.com/docs/legal/services-agreement) and [acceptable use policy](https://console.groq.com/docs/legal/ai-policy). Only fictional questions, generated text and the relevant reference or numbered passages are sent. Support requests exclude reference answers and chosen citations. Inline pairs use ordinary chat completions. No asynchronous batch uploads, keys in artifacts, account rotation or fallback provider. Reliability and abuse logs may be retained for up to 30 days, with legal exceptions. Review Zero Data Retention settings before use.

The published free ceilings for openai/gpt-oss-120b were 10 RPM, 100 RPD, 8,000 TPM and 200,000 TPD at review. Account-specific access and quotas are unverified. The API model listing checks availability but does not certify free billing. **Never enable execution on a paid or auto-upgrading account.** Verify the organization is free only and check the [actual limits](https://console.groq.com/settings/limits) and other usage first. Use one account with no concurrent clients. If the plan cannot be verified, leave execution disabled. The uv offline flag controls dependency fetching only.

```bash
uv run --locked --offline python -m evals.reliability.evaluate candidate --provider groq --batch 2
```

For a confirmed free-only account use the following in a local zsh session. Type the secret at the hidden prompt. Do not put it in chat, shell history, files or .env. Replace ceilings with lower account limits where applicable. Use a separate judge key from the same single account. No production provider configuration is reused.

```zsh
(
  read -rs 'GROQ_JUDGE_API_KEY?Groq judge key (hidden) '
  echo
  export GROQ_JUDGE_API_KEY GROQ_FREE_ONLY=yes
  export GROQ_FREE_RPM=10 GROQ_FREE_RPD=100 GROQ_FREE_TPM=8000 GROQ_FREE_TPD=200000
  uv run --locked --offline python -m evals.reliability.evaluate candidate --provider groq --batch 2 --execute
)
```

Prioritize candidate, then baseline, then simple as free capacity permits. Re-run the identical command after a pause. The driver saves successful decisions immediately, retries individual missing samples at most twice per execution, honors Retry-After and throttles with a shared rolling 60-second and 24-hour ledger. A crash leaves a conservative reservation. Do not delete the ledger to regain quota. The request planner reserves six daily requests and 5% of tokens for retries at the public limits. Reservations approximate prompt size with serialized bytes plus overhead and maximum completion. Actual reported usage replaces estimates. The candidate dry run projected 90 requests and 314,182 reserved tokens before reconciliation, possibly multiple days. Baseline plans 104 singles because a calibration item is absent. Simple plans 96 requests. These estimates exclude account discovery and assume a cold cache.

A pair is enabled only if all six individual decisions exactly match the three pilot pairs, including relevance. Pairing is restricted to quality decisions. A pilot mismatch falls back to singles, potentially requiring 115 candidate requests including pilot pairs. IDs and schema validation prevent accidental record swaps but cannot prove absence of model-level cross-item influence. Use `--batch 1` for full isolation. Reject duplicate, malformed and unrecognized outputs. Unresolved samples are missing, never zero or successful grades. The cache includes dataset and original run hashes, case, answer, citations, passage contents, judge identity, schema, rubric, prompt and pairing. Groq identifies a hosted model by its public ID, without an immutable backend weight digest. A provider revision may require a new cache version.

## Final holdout protocol

No freeze has been declared. First reconcile independent and human judgments, resolve material grading disagreements on development data, review remaining failure cases and decide whether the candidate is suitable. Before any holdout inference record an immutable release with source and dependency hashes, dataset manifest, retrieval and routing settings, exact model identities, prompt and rubric hashes, decoding limits, predeclared metrics, eligibility rules and failure policy. Lock a separate one-shot run name and the approved configuration. Run all 40 holdout cases once in an isolated local index, with restart only for previously unfinished rows. The development exporter cannot send holdout data. Keep holdout scoring separate and local unless separately authorized. Publish denominators, disagreements, resource usage and failures separately from development. Any subsequent tuning requires a fresh unseen test set.

After the three historical runs, `units` is an optional fourth development target for the same judge and calibration commands. It reconstructs the screened answers from the pinned extract database. Two of the six pilot questions already refuse, so it falls back to singles. The cold estimate is 96 requests for 48 answers, which can cross a daily budget after reserves. The assisted audit checks the saved review input hashes in [review_hashes.json](review_hashes.json) before publishing scores. If answers change, collect a new review instead of reusing historical grades.
