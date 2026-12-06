# Benchmark labelling schema (v2)

The contract for `eval_questions.json`. Two rules drive everything here:

1. **Every in-scope label carries one verbatim quote that the validator can find again.**
   A label you cannot check is a label you cannot trust.
2. **Only authors author. Anything mechanical is derived.** Page and quote come from
   the labeller; chunk ids, straddle flags and all metrics are computed by
   `check_benchmark.py`.

---

## 1. Top level

```json
{
  "schema_version": 2,
  "dataset_name": "PaperPilot Retrieval & Grounding Benchmark",
  "source_description": "12 arXiv papers, data/papers/*.pdf",
  "counts": { "in_scope": 120, "out_of_scope": 80, "total": 200 },
  "questions": [ ... ]
}
```

`counts` must equal the real counts. The v1 file declares `out_of_scope: 20,
total: 140` while holding 80 and 200.

---

## 2. Record shape — in scope

```json
{
  "id": "Q001",
  "number": 1,
  "scope": "in_scope",
  "paper_id": "2307.03172",
  "paper_title": "Lost in the Middle: How Language Models Use Long Contexts",
  "section": "Long Context & Positional Bias",
  "question": "Where in its input context does a language model perform best at using relevant information?",
  "expected_answer": "Performance is highest when the relevant information sits at the very start or the very end of the input context, and it degrades rapidly when the model must reason over information placed in the middle.",
  "evidence": {
    "page": 5,
    "quote": "Performance is highest when relevant information occurs at the very start or end of the context, and rapidly degrades when models must reason over information in the middle of their input context."
  },
  "difficulty": "easy",
  "answer_type": "qualitative"
}
```

| Field | Type | Rule |
| --- | --- | --- |
| `id` | string | `Q001`…`Q120`. Three digits, zero-padded, no gaps. |
| `number` | int | `1`…`120`, contiguous across the whole file. |
| `scope` | string | exactly `"in_scope"`. |
| `paper_id` | string | Bare arXiv id: `2307.03172`. **Never** `.pdf`, never a path. |
| `paper_title` | string | Exact title. |
| `section` | string | One short heading, **reused by all 10 questions of that paper**. Exactly 12 distinct values in the finished file. |
| `question` | string | One self-contained sentence, 50–200 chars. No LaTeX. No figure/table numbers unless the paper's own claim depends on them. |
| `expected_answer` | string | Plain prose, 150–500 chars, 2–4 sentences. Answer the question; do not summarise the paper. No LaTeX, no markdown, no headings. |
| `evidence.page` | int | 1-based PDF page, title page = 1. |
| `evidence.quote` | string | **Verbatim**, 60–300 chars, at least one full clause, copied character-for-character from that page. Must contain the fact that answers the question. |
| `difficulty` | string | `easy` \| `medium` \| `hard`. |
| `answer_type` | string | `numeric` \| `table` \| `list` \| `qualitative`. |

Forbidden in-scope: `category`, `reason`, `verification_rationale`, and any chunk
identifier. `chunk_contains_quote` may appear but is advisory — the splitter
overrules it.

---

## 3. Record shape — out of scope

```json
{
  "id": "OOS001",
  "number": 121,
  "scope": "out_of_scope",
  "category": "hard_negative",
  "paper_id": "1706.03762",
  "paper_title": "Attention Is All You Need",
  "question": "What specific float16 mixed-precision loss scaling factor was used when training the Transformer base model?",
  "reason": "The paper reports training on 8 P100 GPUs for 12 hours but never mentions FP16 loss scaling; the training details cover batch size and learning-rate warmup only.",
  "expected_answer": null,
  "evidence": null
}
```

| Field | Type | Rule |
| --- | --- | --- |
| `id` | string | `OOS001`…`OOS080`. |
| `number` | int | continues the sequence, `121`…`200`. |
| `scope` | string | exactly `"out_of_scope"`. |
| `category` | string | `hard_negative` (60) \| `adjacent_topic` (15) \| `unrelated` (5). **This split is load-bearing**: the pilot sampler hard-codes 8/2/2. |
| `paper_id` | string \| null | `hard_negative` **must** pin the paper the question is *about*. `adjacent_topic` and `unrelated` must be `null`. |
| `paper_title` | string \| null | Follows `paper_id`. |
| `question` | string | A specific question whose answer is absent from every source. |
| `reason` | string | One sentence naming **the specific missing fact**, not "not in corpus". |
| `expected_answer` | null | Must be `null`. The v1 habit of repeating `"Not supported by the provided corpus."` 80 times is not a label. |
| `evidence` | null | Must be `null`. |

`hard_negative` is the hard case and the one that matters: a plausible neighbouring
detail a reader would expect the paper to state — an exact hyperparameter or
ablation setting the paper reports only qualitatively.

---

## 4. Invariants

1. 120 in-scope, **exactly 10 per paper**, all 12 papers present.
2. 80 out-of-scope at 60/15/5.
3. No duplicate `id`, no duplicate question text.
4. Every `evidence.quote` resolves to its `evidence.page`.
5. No pasted document headings anywhere (v1 has 15 records containing
   `In-Scope Questions (Q71 - Q80)`).
6. No LaTeX anywhere (v1 has 37 records with `\` or `$`).

---

## 5. Round 1 — prove the approach on one paper

Paste the paper `2307.03172` (Lost in the Middle) as the **only** source, then send
this. Do not include the other 11 papers.

```text
TASK
From the single source in this notebook, produce 10 question/answer pairs that
are fully answerable from it. Output ONE fenced json block and nothing else.

The json block must match this shape exactly:

{
  "schema_version": 2,
  "dataset_name": "PaperPilot Benchmark - round 1",
  "source_description": "<arXiv id of the source>",
  "counts": {"in_scope": 10, "out_of_scope": 0, "total": 10},
  "questions": [
    {
      "id": "Q001",
      "number": 1,
      "scope": "in_scope",
      "paper_id": "<bare arXiv id, e.g. 2307.03172 - no .pdf>",
      "paper_title": "<exact title>",
      "section": "<ONE short heading, identical on all 10 records>",
      "question": "<one self-contained sentence, 50-200 characters>",
      "expected_answer": "<plain prose, 150-500 characters, 2-4 sentences>",
      "evidence": {
        "page": <1-based PDF page number, title page = 1>,
        "quote": "<verbatim 60-300 character span copied from that page>"
      },
      "difficulty": "easy" | "medium" | "hard",
      "answer_type": "numeric" | "table" | "list" | "qualitative"
    }
  ]
}

WORKED EXAMPLE - copy this style exactly:

{
  "id": "Q001",
  "number": 1,
  "scope": "in_scope",
  "paper_id": "2307.03172",
  "paper_title": "Lost in the Middle: How Language Models Use Long Contexts",
  "section": "Long Context & Positional Bias",
  "question": "Where in its input context does a language model perform best at using relevant information?",
  "expected_answer": "Performance is highest when the relevant information sits at the very start or the very end of the input context, and it degrades rapidly when the model must reason over information placed in the middle.",
  "evidence": {
    "page": 5,
    "quote": "Performance is highest when relevant information occurs at the very start or end of the context, and rapidly degrades when models must reason over information in the middle of their input context."
  },
  "difficulty": "easy",
  "answer_type": "qualitative"
}

HARD RULES
1. The quote MUST be copied character-for-character from the page you cite.
   Do not paraphrase. Do not fix typos. Do not join sentences that are far
   apart. If you cannot copy a verbatim span that contains the answer, throw
   that question away and write a different one.
2. The quote must contain the fact that answers the question - not merely
   mention the same topic.
3. No answer may depend on reading a figure or table image.
4. No LaTeX, no backslashes, no dollar signs, no markdown, no headings.
5. No two questions may share an answer, and no question may repeat.
6. Page numbers are the PDF viewer's page, counting the title page as 1.
7. Use the SAME section string on all 10 records.
8. Output valid JSON only. No commentary before or after the block.
```

Then verify:

```bash
cd paperpilot
.venv/bin/python check_benchmark.py round1.json
```

A clean run prints `0 errors`. Two error kinds mean different things:

| Message | Meaning |
| --- | --- |
| `quote is on p[8] but evidence.page says 5` | the **quote** is real, the page was a guess. Recoverable. |
| `quote not found on p3 (nor any other page)` | the quote was paraphrased or invented. Not recoverable; rewrite that question. |

Because the quote is the ground truth and the page is only a hint, a mis-cited
page can be repaired mechanically:

```bash
.venv/bin/python check_benchmark.py round1.json --fix-pages
```

It rewrites `evidence.page` only where the quote resolves to **exactly one**
page, leaves ambiguous quotes alone, and saves `round1.json.bak` first.

Measured on the first real round-1 output (10 records, `2307.03172`):
**10/10 quotes verbatim, 0 fabricated, 5 page numbers wrong** — all five by
exactly the offset the model could not know, because PDF physical page ≠ printed
journal page. One `--fix-pages` run produced `0 errors, 0 warnings`.

---

## 6. Round 2 — the full set

Same instructions, but load all 12 PDFs and change the counts to
`{"in_scope": 120, "out_of_scope": 80, "total": 200}` and the task to "exactly 10
pairs per source", adding:

```text
AFTER the 120 in-scope records, append 80 out-of-scope records using this shape:

{
  "id": "OOS001",
  "number": 121,
  "scope": "out_of_scope",
  "category": "hard_negative" | "adjacent_topic" | "unrelated",
  "paper_id": "<the paper the question is ABOUT, for hard_negative only; null otherwise>",
  "paper_title": "<matching title, or null>",
  "question": "<a specific question whose answer is in no source>",
  "reason": "<one sentence naming the specific missing fact>",
  "expected_answer": null,
  "evidence": null
}

Counts: 60 hard_negative, 15 adjacent_topic, 5 unrelated.
For hard_negative, the question must be about a real paper in the notebook and
must ask for a neighbouring detail a reader would expect that paper to state -
an exact hyperparameter or ablation setting the paper reports only qualitatively.
```

If round 1's quotes fail badly, stop and fix the prompt before generating 200.

---

## 7. What is derived, never authored

| Thing | Why it is not a label |
| --- | --- |
| `chunk_id` | Depends on `CHUNK_SIZE`/`CHUNK_OVERLAP`. Changes silently when they change. Also unreliable today: `ingest.py:52` assigns it before the `MIN_CHARS` skip, so ids have holes. |
| `chunk_contains_quote` | Computable by re-running the splitter on the page. Advisory only. |
| straddle count | The empirical justification for `neighbour_radius`. |
| page-level recall@k | Computed from `record["hits"][i]["page"]`, which retrievals already carry. |
