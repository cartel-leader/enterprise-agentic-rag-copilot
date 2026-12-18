# Aurevix IT support evaluation set v1.0.0

This English-language dataset contains 100 synthetic cases about a fictional enterprise. It covers the ten Markdown files in [the sample KB](../data/sample_kb). The cases were AI-authored and checked against the source text. Independent human review is pending. Use the set for controlled engineering experiments. It does not estimate performance on real employee traffic.

## Inspect a development case

From the repository root, run these offline checks after installing the locked environment.

```bash
uv run --locked --offline python -m scripts.validate_dataset
uv run --locked --offline python -m scripts.validate_dataset --inspect-dev D035
uv run --locked --offline python -m scripts.validate_dataset --inspect-dev D017
```

D035 asks about an outage. The runbook supplies the priority. The incident guide supplies the paging procedure and update cadence. D017 tests an authenticator error against a similar code. These commands run no model and send no network requests.

## Composition

| Question type | Development | Holdout | Intent |
|---|---:|---:|---|
| Lookup | 10 | 10 | Retrieve a rule, threshold or exception |
| Procedure | 18 | 10 | Preserve the required steps and conditions |
| Identifier | 6 | 6 | Distinguish similar technical codes |
| Multi-document | 10 | 6 | Combine required facts from multiple guides |
| Unsupported | 10 | 6 | Avoid inventing an absent fact |
| Ambiguous | 2 | 2 | Withhold a specific answer until clarified |
| Greeting | 2 | 0 | Answer directly without retrieval |
| Public | 2 | 0 | Check the two allowed public search intents |
| **Total** | **60** | **40** | |

The offline setting assumes web search is disabled. There are 76 grounded cases, 22 expected abstentions and two direct replies. The two public cases are part of the 22. Only those two may become eligible for web search when enabled, after the private path is exhausted. There are no live web answers in this release. Greeting and public routing checks are development-only. Report them separately from holdout results.

## What one row means

Each line of a split file is a JSON object. Keep the case ID stable across runs and send only the question into the RAG system.

| Field | Meaning |
|---|---|
| `id`, `kind`, `question` | Stable case key, primary category and user input |
| `route` | Expected first decision, either direct or KB |
| `expected_source` | Expected final outcome under offline settings |
| `web_eligible` | Whether the original question is on the public allowlist |
| `reference` | A supported answer for grounded cases. Equivalent wording is acceptable. |
| `rationale` | Expected behavior or missing information for the other cases. Never use this as a reference answer. |
| `evidence` | All required fact IDs. An empty list means no private citation is expected. |
| `hard_negatives` | Selected similar but misleading facts for identifier cases. This list is not exhaustive. |

[Evidence](evidence.json) stores a stable label, filename, section heading and exact quote. [The loader](dataset.py) resolves a quote to a half-open range of Unicode character positions in the pinned source. A label can survive a new chunking strategy. The chunk UUID depends on that strategy. Use source, document version and start/end offsets to map retrieved chunks to facts. Do not compare a fact ID to a generated citation label such as E1.

The integrity check reconstructs each fact from the union of chunk intervals and permits whitespace gaps introduced by splitting. An intersecting chunk might contain only one word of a fact. A chunk can contain both a distractor and the correct code. Keep those distinctions when designing retrieval and citation metrics. The validator measures coverage of source text by **all** chunks, without ranking or generating answers.

## Split protocol

1. Index only the ten guides, never this directory. Use a fresh collection without uploads. Keep the entire corpus available for both splits. The six development sources and four holdout sources identify which guides supply reference evidence for each split.
2. Use `from evals.dataset import load_cases` and `load_cases()` during development. The loader reads no holdout questions on this path. Use development cases for prompt edits, retrieval settings, debugging and model selection.
3. Record the release, model revisions, prompt version, retrieval settings and code revision before final evaluation. Only then use `load_cases("holdout", allow_holdout=True)`. Integrity validation can inspect both splits without performing inference.
4. Report each split separately. Different topics and category counts can affect the gap between them. The holdout is public and protected by procedure, not secrecy. If its results influence tuning, disclose that use and reserve fresh cases for a new final assessment.

The [manifest](manifest.json) pins source and label file hashes. Git tracks LF line endings for those files. The checks detect unreviewed edits relative to the manifest. The manifest is versioned alongside the data and is not a cryptographic signature.

## Review and change protocol

For an independent review, have a reviewer who is separate from model tuning read each question against the frozen guides. Record the version, case ID, reviewer, date, decision and correction needed. Check all of the following before marking a row verified.

- Can the question be answered without an unstated assumption? For abstentions, search all ten guides for alternative support.
- Do the required quotes justify every reference claim, including negation, units, exceptions and role names? Check whether any label is unnecessary.
- For multi-document cases, would removing one guide leave a required part unanswered? For identifier cases, verify the similar code is actually inapplicable.
- Check for paraphrases or duplicated intents across splits. The validator checks normalized string duplicates and source overlap, not semantic equivalence.

For a revision, preserve existing IDs where meaning is unchanged. Recheck affected facts and negative cases, update the release version and manifest, update the version and distribution tests, and run the validator again. Changing a guide can turn an unsupported question into an answerable one. Do not compare results across releases as if the questions and evidence were identical.

## Reproduce the development run

Use Python 3.11, the locked environment, cached MiniLM and the installed llama3.2:3b weights. Start native Ollama in a separate terminal if needed. The measured server used the following settings.

```bash
OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 ollama serve
```

From the repository root, run one command at a time. The third command adds two local checks per private KB answer and can take several minutes.

```bash
uv run --locked --offline python -m evals.run baseline_v1
uv run --locked --offline python -m evals.report baseline_v1
uv run --locked --offline python -m evals.report baseline_v1 --judge
```

Use `uv run --locked --offline python -m evals.run smoke --limit 3` for a separate three-case trial. The prediction CLI ignores app settings in the shell and .env, disables web and telemetry, and builds a temporary Qdrant index. No running API or Docker VM is needed. Keep the same Ollama server settings across restarts. The model digest and server version are checked, but external server options are outside the fingerprint.

Each run has a local SQLite file under `evals/results/`. Repeat the same command to resume. Use a fresh name for an independent run or a changed configuration. A partial run cannot be scored. The ordinary JSON report works with Ollama stopped. The separate `.judged.json` report checks model identity and reuses stored grades, including errors, for the same judge source. Both reports contain case-level details. Keep them private. Only use `--final-holdout` on prediction and reporting after the configuration freeze. It cannot be combined with a subset.

## Read the scores

Each mean weights eligible questions equally. Look at `n` beside each metric and the breakdown by case kind. Service failures count toward failure rate, usage and latency and are excluded from quality scores.

- **Retrieval** uses the 44 answerable dev questions. Initial and final refer to the first and last attempted searches, including searches followed by refusal. Missing rankings score zero. At K = 4, Recall@4 is the fraction of required facts recovered. Hit@4 asks if any fact was recovered. All-facts rate requires every fact. MRR averages the reciprocal rank of the first completed fact, with zero for a miss.
- **Context precision** here is a project-specific ranking measure. A rank earns one gain when it completes one or more new facts. Average the gain count divided by rank at each gain, or return zero for no gains. Gains at ranks 2 and 4 score (1/2 + 2/4)/2 = 0.5. Trailing irrelevant chunks incur no penalty. Read this alongside recall. Overlapping chunks contribute each non-space character only once.
- **Citations** are validated against the last ranking. Citation fact recall measures required facts reconstructed from cited text alone, with zero for missing citations. Gold citation precision is the fraction of citations contributing to at least one fully recovered required fact. A shared passage can include both the correct code and a distractor.
- **Routing** checks the initial route. Outcome accuracy checks the final source category. Abstention accuracy checks the decision to refuse on expected KB routes, including answerable questions. Inspect correct refusals on unanswerable cases and false refusals on answerable cases separately. Greetings are excluded from abstention.
- **Judge estimates** cover private answers. Faithfulness is the fraction of answer sentences the judge links to supporting passages. A simple punctuation and newline split fixes the units before grading. A compound sentence requires support for every assertion. A different number of returned lists invalidates the support grade. Citation precision is the fraction of cited chunks linked to any such claim. A separate prompt sees the reference and scores relevance to the question and complete correctness. Correctness includes false refusals as zero and excludes cases without gold facts. Missing or invalid grades are excluded from the affected means. Inspect judge errors and individual claims.
- **Runtime** uses nearest-rank p50 and p95 of sequential graph latency. This includes model calls and retries, excludes indexing, HTTP handling by FastAPI and evaluation, and mixes the first model call with subsequent requests. Report known input and output token sums, missing counts, model attempts by node and judge usage separately. Zero external API spend excludes hardware and electricity.

## Diagnose the baseline

- **D035, multi-document**. The first useful chunk was at rank 2 and the next at rank 3. The two chunks supplied all three facts. Reciprocal rank was 0.5 and context precision was (1/2 + 2/3)/2 = 0.583. The answer mentioned priority and update cadence but missed the paging procedure. The selected citations covered just one of the three required facts. The reference judge still marked the response correct. Its separate support check failed the sentence count validation. These checks can fail independently.
- **D049, unsupported**. The answer named AES-256 and cited a retrieved VPN passage. No guide specifies the tunnel algorithm. A valid passage ID can accompany an invented claim.
- **D001, judge audit**. The answer was “14”. The first experimental judge generated extra claims from the passages, so that grading pass was discarded. The revised evaluator fixes the answer sentences before asking for support. Even then the judge linked “14” to ranks 1, 2 and 4. Only rank 1 states the minimum length. Judge scores can overstate support.
- **Class balance**. Always routing to the KB scores 58/60, exactly what the router achieved. Always answering on the expected KB cases would score 44/58 on the binary refusal decision. The graph scored 42/58. The refusal metric uses the explicit graph outcome. A KB answer saying “Not specified” still counts as a KB response. Inspect the text before classifying a wrong outcome as a hallucination.

The last retrieval covered the same fraction of facts as the first for all six answerable cases with a second search. This small observation cannot establish the effect of disabling rewriting. A controlled comparison must run the same cases with rewriting switched off.

## Inspect one local trace

After grading, compare the generator's selected chunk IDs with the ranks chosen by the judge. Ranks start at one and refer to the final search. To inspect a specific failure, change the case ID.

```bash
uv run --locked --offline python - <<'PY'
import json
from pathlib import Path
from evals.dataset import load_cases

case = next(c for c in load_cases() if c.id == "D035")
report = json.loads(Path("evals/results/baseline_v1.judged.json").read_text())
row = next(r for r in report["records"] if r["id"] == case.id)
p = row["prediction"]
print(case.question, case.reference, p["answer"], sep="\n")
print(p["nodes"])
for rank, hit in enumerate((p["searches"] or [[]])[-1], 1):
    print(rank, hit["id"], hit["id"] in p["citations"])
print(row["judgment"].get("claims"), row["judgment"].get("errors"))
print(row["scores"])
PY
```

The aggregate [baseline](baseline.json) stores a digest of the prediction file map. To reproduce that digest, serialize `report["spec"]["files"]` with Python's `json.dumps(..., sort_keys=True, separators=(",", ":"))` and hash the UTF-8 bytes with SHA-256. The local run's starting Git revision predates the first engine commit. The individual file hashes capture the code used during prediction. The evaluator changed before the final grading pass. The predictions stayed fixed.

## Local judge and runtime results

| Judge estimate | Mean | Cases included |
|---|---:|---|
| Answer correctness | 50.00% | 44 answerable, including five refusals |
| Answer relevance | 75.00% | 52 KB answers |
| Sentence faithfulness | 90.91% | 44 KB answers with valid support output |
| Citation precision | 64.20% | 44 KB answers with valid support output |

Eight support checks returned a different number of lists than answer sentences. Excluding them may bias the estimates. The 44 valid support outputs and the 44 answerable questions are different populations. The judge incorrectly marked both D046 and D049 supported. Avoid using these estimates as release gates without independent calibration.

The graph made 193 model calls using 89,270 input tokens and 3,034 output tokens. The final judge pass made 104 calls using 53,392 input tokens and 1,251 output tokens. Totals exclude the abandoned judge experiment. All reported attempts had usage data. External API spend was zero. Timings come from one shared laptop run with warm embeddings. They do not estimate concurrent API latency.

## Evaluation reliability

See [Stage 10I](reliability/README.md) for the saved-answer audit, optional independent judge, calibration worksheet, controlled generation experiments and holdout protocol. The assisted review uses a separate rubric. The historical scores above are unchanged.
