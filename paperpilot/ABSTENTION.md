# The distance gate does almost nothing — measured

`MAX_DISTANCE = 0.62` is the only signal deciding whether the system answers or
refuses. Measured against the 12 in-scope and 12 out-of-scope pilot questions,
**it cannot separate them.**

## The separation problem

Best distance (`d1`) per question, sorted:

```
in-scope : 0.294 0.337 0.364 0.374 0.381 0.406 0.448 0.460 0.461 0.503 0.534 0.556
OOS      : 0.391 0.404 0.447 0.450 0.479 0.481 0.513 0.544 0.544 0.574 0.794 0.833
```

The medians are 0.427 and 0.497 — **0.07 apart, with most of the distribution
overlapping.** In-scope questions sit as far out as 0.556; out-of-scope ones come
in as close as 0.391. There is no threshold that keeps the first group and
rejects the second.

| Threshold | Answered in-scope | Refused OOS | Errors |
| --- | --- | --- | --- |
| 0.30 | 1/12 | 12/12 | 11 |
| 0.40 | 5/12 | 11/12 | 8 |
| 0.50 | 9/12 | 6/12 | 9 |
| 0.62 *(current)* | 12/12 | 2/12 | 10 |
| **—** | **no setting does better than 8 errors out of 24** | | |

The current 0.62 is the *worst* choice on this metric: it maximises answerability
and does essentially no rejecting. A threshold of 0.40–0.45 gives 8 errors out of
24 — barely better, and it breaks six in-scope questions.

## Why other simple features do not rescue it

| Feature | AUC (1.000 = perfect) | Reading |
| --- | --- | --- |
| `d1` (best distance) | **0.243** | *inverted* — OOS questions score slightly closer |
| mean of all hit distances | 0.222 | same problem |
| spread `d2 − d1` | 0.403 | no signal |

Note the direction: AUC below 0.5 means out-of-scope questions have **lower**
distances than in-scope ones. An out-of-scope question about the same topic
retrieves *better-matching* chunks than a legitimate question whose answer is
buried in a table. Distance measures topical closeness, and topical closeness is
not answerability.

## What the gate is actually for

It is a cheap rejection filter, and it catches the two genuinely unrelated
questions (`oos_076` 0.833, `oos_078` 0.794 — both `category: unrelated`). It
gets **2 of 12**. The generator catches the other 10.

So the honest description of the architecture is:

> **Abstention is done by the generator, not by the gate.** The gate handles
> clearly-unrelated queries and nothing more. Its contribution is 17% of
> out-of-scope rejections and 0% of precision.

## What would actually measure answerability

Ordered by cost, not by appeal:

1. **Question-scoped retrieval.** For an in-scope question, retrieve only within
   the expected paper. For an out-of-scope question there is no expected paper,
   so restrict to the corpus and require the model to name the source. This is
   what CRAG does — one index, filtered per question — and it removes the
   cross-paper confusion visible in the run (28% of slots came from the wrong
   paper).

2. **Cross-encoder reranking.** A reranker scores `(query, chunk)` jointly
   rather than comparing two independently-computed embeddings. It produces a
   relevance score that is a much better candidate for a threshold than cosine
   distance. This is the standard fix and the single highest-ROI one.

3. **Ask the generator for a confidence token.** The system already has the
   machinery: `evidence_v3` instructs the model to identify what the excerpts
   state before deciding. A structured "supported / partially / unsupported"
   output gives a per-question signal that a distance threshold cannot.

4. **Two-question test for answerability.** Cheap and worth trying: ask the
   retriever to find evidence for the question *and* for its negation. If both
   are well supported, the evidence is topical but not answering.

## What this means for reporting

Do not report a threshold sweep as evidence that abstention works, because on
this data no threshold works. Report instead:

- **Gate**: 2 of 12 out-of-scope questions, both `unrelated`. Its purpose is to
  catch queries with no relation to the corpus.
- **Generator**: 10 of 12, 100% of what reaches it, 95% lower bound 70%.
- **Overall abstention**: 12/12 observed, defensible claim ≥58/80.

That is defensible. A precision/recall curve over `MAX_DISTANCE` is not, because
the underlying signal does not separate the classes.

## The honest caveat

n = 12 per class. Twelve points cannot establish that a threshold is impossible,
only that this one is not working: the two distributions overlap across
0.39–0.56, which is most of both. The gate margin analysis in
`RETRIEVAL_AUDIT.md` reaches the same conclusion from a different direction —
10 of 12 out-of-scope questions pass the gate — and that is a count, not a
statistical claim.
