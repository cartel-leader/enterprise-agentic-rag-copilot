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
