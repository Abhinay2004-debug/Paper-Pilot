# Paper-Pilot — pilot results

Measured on 2026-12-06 against 12 PDFs (294 pages), 24 selected questions
(12 in-scope, one per paper; 12 out-of-scope).

Everything below is computed from committed run files, not from notes:

- `pilot_k8_r1_refixed.jsonl` — 24 questions, 0 errors, `k=8`, `neighbour_radius=1`,
  `prompt_version=evidence_v2`, `dataset_sha256=24fb6903…` (CRLF form of `b213443e…`)
- `pilot_k8_r1.jsonl` — 5-record fragment, superseded, kept only for provenance
- `pilot_evidence.json` — page + verbatim quote for all 12 in-scope questions,
  0 validator errors, 1 warning (Q16 quote straddles a chunk boundary)

## Headline

| Metric | Result |
|---|---|
| In-scope answered | **9 / 12** |
| In-scope refused | 3 (Q70, Q83, Q119) |
| In-scope refused despite the evidence being retrieved | 2 (Q70, Q83) |
| In-scope refused because the page was never retrieved | 1 (Q119) |
| Out-of-scope correctly refused | **12 / 12** |
| Page-level recall@4 | 7 / 12 = 0.583 |
| Page-level recall@8 | 7 / 12 = 0.583 |
| Paper-level recall | 12 / 12 |

The three in-scope failures split by cause. **Q70 and Q83 are generation
refusals**: the answering sentence was inside the chunks handed to the model, at
distances 0.4837 and 0.3809, and Q83's 0.3809 is the closest match in the entire
run. **Q119 is a retrieval failure**: the page that states the default critic
weights was never returned at k=4 or k=8.

## Where retrieval actually stands

| Measure | Value |
|---|---|
| Same-page slots / all slots | 14 / 96 = 0.146 |
| Wrong-paper slots | 27 / 96 = 0.281 |

Retrieval finds the right paper essentially always, then spends 28% of its
budget on the wrong document entirely. That is the real weakness, not the
prompt. It does not affect the headline because a wrong-paper slot costs
nothing when the right page is also returned — but it means the retrievable
ceiling is lower than the paper-level number suggests.

**Raising `k` from 4 to 8 bought exactly one question (Q106).** Recall@4 and
recall@8 are identical at 7/12, so the four extra chunks contributed no new
correct pages. `k=8` is kept because Q106 is a real fix, not because it
improved retrieval.

## Per-question

| Q | Evidence page | Verdict |
|---|---|---|
| Q1 | 2 | correct |
| Q16 | 6 | correct |
| Q25 | 8 | correct |
| Q33 | 3 | correct |
| Q49 | 8 | correct |
| Q51 | 1 | answered; definition partially supported (see Known issues) |
| Q70 | 4 | **refused — evidence was in context** (p10, 0.4837, rank 2) |
| Q73 | 2 | correct |
| Q83 | 5 | **refused — evidence was in context** (p5, 0.3809) |
| Q98 | 7 | correct |
| Q106 | 4 | correct at k=8 (missed at k=4) |
| Q119 | 7 | refused — p7 never retrieved at k=4 or k=8 |

## Out-of-scope

12/12 refusals. Split by cause:

| Cause | Count | Questions |
|---|---|---|
| Distance gate | 2 | `oos_076` (0.8330), `oos_078` (0.7943) |
| Generator refusal | 10 | rest |

Two questions passed the gate on merit — `oos_068` at 0.5744 and `oos_044` at
0.5443, both under the 0.62 threshold — and were caught only by the generator.
**The benchmark is 10 parts generator and 2 parts gate.** Raising `k` narrows
that margin further.

## Costs

24 questions in 68.9 s. Q73 35.3 s (first call, embedding warm-up); every other
question under 4 s. One 429 on `oos_025` in an earlier run, recovered by the
harness; `--pause` avoids it.

## Negative results — theories tested and rejected

Recorded so they are not re-run.

1. **"The prompt is the problem, and fixing it fixes three questions."** Wrong.
   Only Q70 and Q83 have their evidence in context; Q119 is a retrieval miss.
   Two-turn claim, corrected by phrase-checking each retrieved chunk.

2. **"Q119's expected answer is invented; the paper never states defaults."**
   Wrong. SELF-RAG p7 reads *"As a default configuration, we assign the weight
   terms ISREL, ISSUP, ISUSE values of 1.0, 1.0 and 0.5."* The label was
   substantially correct and the retrieval simply never found the page.

3. **"`neighbour_radius=1` fixed Q73."** Wrong. Q73 was answered from page 4,
   which duplicates the page-2 sentence; the labelled page-2 chunk was never
   retrieved. Neighbour expansion still matters for Q16's straddling quote, but
   it did not cause Q73's answer.

4. **"Raising `k` will close the page-level misses."** Wrong. Recall@4 and
   recall@8 are both 7/12. The extra chunks are filler.

5. **"12 in-scope labels contain numbers absent from the papers."** Wrong as
   counted. 8 records, and 3 of those were a checker artifact — the SBERT paper
   writes `49 995 000` with spaces. Real defects: Q76, Q67, Q98 before the fix.

## Known issues, deliberately not fixed

- **Q76** reports `MAP` and three values (0.722 / 0.596 / 0.733) that do not
  appear in the HyDE paper, which reports `NDCG@10` only. The label is wrong.
- **Q67** claims a ReAct fine-tuning jump to `42.1%`; the number is not in the
  paper.
- **Q51** is scored correct, but its retrieved context was results/tables rather
  than the paper's definition sentence on p1. The answer is defensible but not
  grounded in the labelled evidence.
- **23 in-scope records** carry pasted section headings or the next paper's
  title inside `expected_answer`. Cosmetic; does not affect scoring.
- **Q119** needs either a better retriever or a different chunking, not a prompt
  change. Left as a documented failure.

None of these affect the 24-question pilot path except Q51's grounding, and Q76
and Q67 are never selected by `select_questions(pilot=True)`.

## Why precision@4 = 74.8% and page recall = 58.3% are both true

`evaluation_results.json` reports precision@4 0.748, MRR 0.872, hit rate 0.967
and out-of-scope refusal 0.10. Those are real numbers from `evaluate.py`. They
measure less than their names suggest.

**The relevance rule.** `evaluate.py` marks a retrieved chunk relevant when it
is from the expected paper *and* shares **two meaningful words** with the
expected answer. The median answer supplies 26 such words, so matching two is
close to free. Measured directly:

| Chunk drawn from | Passes the ">=2 answer terms" rule |
| --- | --- |
| The expected paper | 447/600 = **74.5%** |
| A different paper | 289/720 = **40.1%** |

A right-paper chunk passes three times in four regardless of what it contains.
So precision@4 0.748 is essentially reporting *"the retriever returned the right
paper"* — which is also what hit rate 0.967 says. Neither is measuring the right
passage, and neither can distinguish an answerable chunk from a neighbouring one.

**MRR is inflated by the same rule**, since relevance is decided by that keyword
test. A rank-1 chunk from the correct paper scores 1.0 whether or not it
contains the evidence.

**The 58.3% page-level figure is not a contradiction of 74.8%.** It asks a
different question — is the cited evidence page among the hits — and gets a
different, lower answer. Neither is "the" accuracy. The 74.8% is a retrieval
sanity check; 58.3% is the figure that constrains answers.

**Out-of-scope: 0.10 is gate-only.** `refusal_rate` counts only questions whose
distance exceeded `MAX_DISTANCE`; it never calls the model. End-to-end measured
on the 24-question pilot, refusals are **12/12**. The 0.10 in the file is not
a failure rate and should not be quoted as one.

## What is not established

- n = 12 in-scope questions. One question is 8 percentage points. The 10/12
  figure is a description of this pilot, not an estimate of system quality.
- `evidence_v3` exists in `ask.py` with an escape clause written for exactly the
  Q70/Q83 failure mode, and **has never been run**. `DEFAULT_PROMPT_VERSION`
  remains `evidence_v2`. Whether v3 closes those two questions without
  regressing the 12/12 out-of-scope result is open.
- The index was built by an older ingestion path that stored neither the
  embedding model nor the overlap, so `index_note` records that identity as
  unverified.
