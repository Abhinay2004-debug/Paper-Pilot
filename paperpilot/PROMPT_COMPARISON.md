# Controlled grounding-prompt pilot

## What changed (and what did not)

`ask.py` now defaults to `evidence_v2`: specific evidence is required, not just
related subject matter. It asks for supported partial answers with explicit gaps,
and evidence-backed premise corrections instead of invented values. Citations
must use the supplied titles and PDF pages. These are instructions, **not a
verification guarantee**. `--prompt legacy_v1` preserves the previous prompt
verbatim for comparison. Both use the same LangChain message formatting.

The distance rule (`best distance > 0.62`), retrieval, embedding configuration,
index, benchmark, and generation model configuration are unchanged. No hybrid
search, reranker, new dependency, or automatic judge was introduced.

## Run locally (Windows PowerShell)

From your existing repository on `arena/67e3edac-paper-pilot`, pull the changes,
then enter the `paperpilot` directory and activate your existing environment.
The commands below assume that directory is your terminal's current directory.
Do not rebuild your existing index for this comparison. Keep the **same local
index and `PAPERPILOT_MODEL` setting** throughout both runs.

1. Preview the selected questions/settings without querying the index or Gemini:

   ```powershell
   python evaluate_answers.py --pilot --seed 42 --prompt evidence_v2 --dry-run
   ```

2. Run both prompts into different new files:

   ```powershell
   python evaluate_answers.py --pilot --seed 42 --prompt legacy_v1 --output baseline_answers.jsonl
   python evaluate_answers.py --pilot --seed 42 --prompt evidence_v2 --output grounded_answers.jsonl
   ```

   Each run selects the **same 24 questions**: one positive from each of the
   12 papers, 8 hard negatives, 2 adjacent-topic questions, and 2 unrelated
   questions. This is a coverage-balanced development pilot, not a representative
   accuracy estimate or held-out test. A pair has at most 48 initial generations;
   gate refusals use none, but existing provider retries can add calls. Quotas
   depend on your account/model; no free-tier capacity is assumed. Running the
   two files on different days is fine if the model/index/code stay unchanged.

3. If a run stops on quota/auth/index failure, fix the cause (or wait for quota),
   then resume **that exact command with `--resume`**. For example:

   ```powershell
   python evaluate_answers.py --pilot --seed 42 --prompt evidence_v2 --output grounded_answers.jsonl --resume
   ```

   Do not keep retrying a quota error immediately. Successful questions are
   skipped; failed/unattempted questions are retried. Existing output files are
   never silently overwritten. Use a new filename for a fresh experiment.
   No selection flag defaults to just 5 questions per scope; `--all` explicitly
   requests the full benchmark and can use substantially more quota.

4. Inspect the descriptive report:

   ```powershell
   python summarize_answers.py baseline_answers.jsonl --compare grounded_answers.jsonl
   ```

   The report separates gate refusals, generator exact refusals, responses not
   matching the exact refusal string, errors, and manual labels. It warns about
   unequal settings, selections, retrieved evidence, and incomplete runs.
   **Non-refusal is not correctness. An exact refusal is not necessarily good.**
   Semantically equivalent refusals are not detected by the exact-string flags.

## Review each answer against its actual evidence

Preserve the original files. To annotate, make copies (for example,
`baseline_reviewed.jsonl` and `grounded_reviewed.jsonl`). Each non-header line is
one question attempt. Set `manual_judgment` to one of the following and put your
explanation in `notes`. Keep each JSON object on one line; keep IDs, headers,
answers, evidence, and automatic flags unchanged. If there are retries, the
report uses the latest attempt for each ID, **including latest failures**.

| Label | Meaning |
| --- | --- |
| `correct` | Fully answers the requested parts; factual claims and citations are supported by the supplied excerpts. |
| `partial` | Supported useful answer, but incomplete; note whether missing parts were explicitly disclosed. |
| `unsupported` | Material claim, number, premise, inference, or citation not supported by the supplied excerpts. Use this even if another part is correct. |
| `appropriate_refusal` | No requested answer or correction is supported by the retrieved excerpts, and the response refuses. |
| `appropriate_correction` | The excerpts establish that the question's premise is false; the response correctly explains and cites the correction without unsupported claims. |
| `false_refusal` | The retrieved excerpts support an answer or correction, but the response refuses. |
| `uncertain` | Requires further review; do not force a correctness label. |

For example, change only the review fields to
`"manual_judgment": "partial", "notes": "Dataset supported; tokenization missing and disclosed."`
in the relevant question line. Then run the same summary command on the two
reviewed files. Unknown labels are flagged rather than silently accepted.

First evaluate support from the **exact saved `hits`**, including units, table
rows/columns, model size, dataset, and PDF page citations. Then check the source
PDF where needed to identify retrieval/extraction failures. A refusal can be
appropriate given the retrieved evidence even when the full paper contains the
answer; record that retrieval miss separately in `notes`. For gate refusals,
review the saved hits too: relevant evidence may have been rejected by the gate.

Scope labels and `expected_answer` are **provisional**, not authoritative gold.
The earlier PDF audit identified wrong numbers, conflated settings, and some
answerable questions labelled out-of-scope. Reference answers are saved for
review, but are never sent to the generator. Treat a supported premise correction
as such, not automatically as an error because it disagrees with stored gold.

Compare paired IDs: unsupported claims reduced? Useful supported answers retained?
New false refusals? More incomplete answers? Better premise corrections? Inspect
both improvements and regressions. If possible hide prompt identity from the
reviewer. This small, single-generation pilot does not establish statistical
significance; provider generation can vary even with the same settings. Only
expand the test after reviewing this pilot. Do not claim an accuracy improvement
from refusal rates alone.

## Provenance and limitations

Each new file starts with a run manifest: prompt hash/version, configured model,
embedding/chunk/gate settings, benchmark hash, runtime/evaluator source hash,
seed, ordered selected IDs, timestamp, and Git revision. Each attempt records
its status, full retrieved excerpts, timing, refusal stage, and empty review
fields. Resume rejects mismatched settings/source/data or unversioned historical
files. Malformed JSON fails loudly rather than dropping a damaged line. If a
write was interrupted, back up the file and repair/remove only the incomplete
last line before resuming. Ordinary transient errors remain visible and the
run continues; quota, missing-index, and recognized auth/config failures stop it.

**The old index has no reliable original embedding/overlap identity and this
runner does not fingerprint index contents.** Resume cannot establish that the
local index stayed unchanged. Do not ingest/rebuild/replace it between attempts;
if it changed, start fresh outputs for **both** prompts. The paired report checks
saved hits for shared successful questions, but cannot recover missing index
provenance or verify provider-side model revisions. Likewise, the prompt is not
a security boundary against malicious document instructions.

The existing historical `answer_evaluation.jsonl` stays untouched and can still
be summarized explicitly, but lacks the provenance needed for a clean paired
comparison. New default/pilot outputs are ignored by Git; deliberately include
only reviewed, non-sensitive experimental artifacts if you later choose to
publish them. Never commit `.env` or keys.

## Local validation (no Gemini)

From `paperpilot`, with test dependencies installed:

```powershell
python -m pytest -q
```

Unit tests mock retrieval/generation for evaluator and prompt workflows. They do
not demonstrate Gemini answer quality. The two strict expected failures document
the previously identified non-cosine-index acceptance and weak retrieval-keyword
metric; neither is changed in this prompt-only comparison.
