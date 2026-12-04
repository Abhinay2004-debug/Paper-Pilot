# Distance-gate investigation — measured results

Date: 2026-12-04. Production code, threshold, question labels, reference answers, and historical evaluation outputs were not changed. Added only a standalone diagnostic, tests, and this report/output artifact.

## Bottom line

A new chat or rewrite is not needed. The evidence points to three separate problems:

1. The current threshold is too permissive on the available saved sample.
2. Distance distributions overlap: topic similarity does not fully separate answerable questions from unsupported near-topic questions.
3. The reported in-scope hit rate and out-of-scope refusal rate are different measurements. The hit-rate heuristic can accept text that contains none of the answer's required values.

Dataset defects exist, but do not explain these findings away. Correcting positive reference-answer text alone cannot change the gate-only OOS score: the OOS evaluation branch uses only question retrieval and the distance threshold.

## What was actually run

### 1. Replayed all 20 saved question distances

Input: `answer_evaluation.jsonl`, 20 unique IDs, no failed latest attempts.

- Positives: Q1–Q10, all Transformer questions.
- Negatives: oos_001–oos_010, Transformer/BERT hard negatives.
- All saved hit lists are ordered by ascending distance.
- The known questionable OOS labels oos_018, oos_023, and oos_067 do not occur in this sample.

These are historical distances replayed with the current decision rule, NOT fresh embedding or generation results. The historical records omit original index/model/prompt versions and threshold, so full provenance cannot be reconstructed.

| Distance threshold | Supported accepted | Supported falsely refused | OOS refused |
|---|---:|---:|---:|
| 0.30 | 2/10 | 8/10 | 10/10 |
| 0.35 | 3/10 | 7/10 | 10/10 |
| 0.40 | 5/10 | 5/10 | 8/10 |
| 0.45 | 7/10 | 3/10 | 7/10 |
| 0.50 | 8/10 | 2/10 | 7/10 |
| 0.55 | 10/10 | 0/10 | 1/10 |
| 0.60 | 10/10 | 0/10 | 0/10 |
| **0.62 (current)** | **10/10** | **0/10** | **0/10** |
| 0.70 | 10/10 | 0/10 | 0/10 |

Distance summaries:

- Supported: minimum 0.203807, median 0.379893, maximum 0.533110.
- OOS: minimum 0.390973, median 0.514005, maximum 0.570366.
- Empirical acceptance AUC (lower distance predicts supported): 0.79 on these 20 questions only.

Interpretation: the scores carry some scope information, but 0.62 lies beyond both groups' observed maxima, accepting everything. This is strong evidence of threshold permissiveness on this sample, not a recommended replacement threshold for the full corpus. The sample is small, topic-biased, and not a held-out calibration set.

Perfect separation is impossible for a single cutoff on these observations. For example, unsupported oos_005 has distance 0.390973, while supported Q3 has distance 0.516236. A cutoff that rejects the former must reject the latter too.

The saved generator returned exact refusals on all ten negative questions and non-refusals on all ten positives. That is a historical observation, not a new LLM run or proof that positive answers are fully correct.

### 2. Tested real Chroma score semantics

Used the real LangChain Chroma wrapper and a real temporary Chroma collection with cosine metric, but supplied fixed unit vectors instead of a downloaded embedding model:

- Query `[1, 0]`.
- Document vectors `[1, 0]`, `[0.8, 0.6]`, `[0, 1]`, `[-1, 0]`.
- Actual returned distances: approximately **0, 0.2, 1, 2**, in that order.

This confirms that `similarity_search_with_score` returns the expected ascending cosine distances in the installed integration. The production comparison `distance > MAX_DISTANCE` is in the right direction for a cosine index. This test does not establish the metric or quality of the user's separate persisted index.

### 3. Tested the actual answer gate

Mocked retrieval/generation, while calling the real `ask.answer()`:

- Distances 0, 0.619, and 0.62 pass at threshold 0.62.
- Distances 0.621 and 1.0 refuse without calling generation.
- No hits refuse without generation.
- Existing missing-index propagation test still passes.

No off-by-one threshold or reversed-comparison bug was found.

### 4. Reproduced two missing safeguards

Both are captured as strict expected-failure tests, not silently described as passing functionality.

**Production relevance heuristic false positive:**

For an answer requiring model dimension 512, 8 heads, 6 layers, dimensions 64, and feed-forward size 2048, the production evaluator labels this text relevant:

> The model uses parallel attention.

It contains none of the requested values. Two generic answer words and the correct paper ID suffice. This can inflate the in-scope hit rate independently of gate quality. It does not itself cause low OOS refusal: the OOS branch does not use this relevance function.

**No validation of an existing collection's distance metric:**

Created an L2 collection named `papers_1200`. Production retrieval accepts it and does not reject its non-cosine configuration before interpreting returned values under cosine assumptions. Ingestion creates cosine collections correctly; the risk concerns stale or externally created collections. There is no evidence available here that the user's actual index is L2.

The new standalone live diagnostic checks the collection metric and refuses to run a cosine-threshold interpretation on an unverified metric. Production retrieval remains unchanged pending an agreed fix.

### 5. Attempted full fresh retrieval

Stopped with a missing-index error: this checkout has no `paperpilot/db`. The embedding model is also not provisioned, and the sandbox cannot fetch from its normal model host. No fresh 200-question result or reproduction of the full 8/80 run was obtained. No Gemini or Ragas evaluation was run; neither is required for the next retrieval-only diagnostic.

## Why the apparent high/low gap is misleading

`evaluate.py` reports:

- In-scope hit rate: whether any of four chunks passes paper-ID + word-overlap matching; it is computed even if the distance gate would refuse.
- OOS refusal: whether the nearest distance exceeds the threshold; no reference-answer overlap or generation is involved.

These numbers are not complementary classification accuracies. The saved 96.67% hit rate does not mean that 96.67% of supported questions pass the gate or receive correct answers. The 10% OOS rate does not mean that 90% receive hallucinated answers from the final system.

## Recommended next steps, in order

1. **Inspect the existing local index, do not assume it is broken.** Run the new diagnostic against it. If the metric is not cosine, explicitly rebuild using the current ingestion script before interpreting thresholds. Also record the embedding model and chunk configuration; an old index's model identity cannot be inferred reliably when it was never stored.
2. **Get fresh distances for all 200 questions, no Gemini needed.** Save settings and per-question distances. Compare supported acceptance versus OOS refusal and break OOS results down by category. Do not tune directly to the test set.
3. **Correct evaluation reporting and add the production metric check.** Keep retrieval-hit, gate-acceptance, and final-answer measures separate. Fix the weak relevance labeling before treating its hit rate as strong evidence quality.
4. **Calibrate a modest coarse-topic guard on a reviewed development subset.** Do not aim for maximal negative refusal while ignoring false refusal of valid questions. Do not set 0.50 simply because it looks better on this biased replay.
5. **Use the existing generator for evidence-sufficiency refusal.** Tighten the prompt's current "none of the excerpts are relevant" wording. Test final answer/refusal on a representative small sample before introducing another LLM gate.
6. **Consider optional reranking only after these measurements.** It may improve specific evidence selection, but is not guaranteed to classify near-topic negatives correctly. No hybrid search or advanced architecture is justified by this investigation.

Correct the known benchmark defects in parallel; do not block gate diagnostics on manually verifying all 200 questions. Do not treat an automated failure to retrieve evidence as proof that a question is unsupported.

## Reproduce

From the repository root, replay saved distances without third-party dependencies:

```bash
python paperpilot/diagnose_gate.py
```

From `paperpilot`, using the existing project environment and index:

```bash
python diagnose_gate.py --live --output gate_diagnostics_live.json
```

This does not call Gemini, generate answers, modify the index, change labels, or overwrite existing output files. If it reports a missing index, ingestion is required. If it reports an incompatible metric, inspect it and explicitly decide whether to rebuild. If the current index is valid, preserve it for this baseline run rather than needlessly rebuilding it first.

Tests, from repository root:

```bash
PYTHONPATH=paperpilot .venv/bin/python -m pytest paperpilot/tests -q -rx
```

Actual result: **28 passed, 2 xfailed**. The two expected failures document the weak relevance heuristic and absent production collection-metric validation. Remove/update those markers when implementing the corresponding fixes.

Files added: `diagnose_gate.py`, `gate_diagnostics_saved.json`, this report, and diagnostic/negative-control tests. Added boundary and real-Chroma tests to existing test files. No production behavior changed. No commit or push was performed.
