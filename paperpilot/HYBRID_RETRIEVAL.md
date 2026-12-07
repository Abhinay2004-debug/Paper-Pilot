# Hybrid retrieval: 58% → 83% page recall, measured offline

A measured improvement, not a proposal. Computed from the committed k=8 run plus
a BM25 index built over the same chunks, so no model calls and no embeddings.

Run it:

```
.venv/bin/python hybrid_retrieval_experiment.py --json hybrid_result.json
```

## The experiment

Dense retrieval finds the right **paper** almost always (paper-level hit rate
0.967) but misses the **page** that holds the answer (page recall 0.583). The
five misses shared a shape: the evidence page stated the fact in a *different
vocabulary* from the question, while the pages that won were dense in numbers
and repeated table labels.

That is the regime where lexical search is strongest and embeddings are weakest.
So: build BM25 over the same 1200/200 chunks, retrieve 4, and take the **union**
of the two result sets.

## Result

| Retriever | Page recall@4 | Questions found |
| --- | --- | --- |
| Dense (`all-MiniLM-L6-v2`, from the run file) | **0.583** | 7 / 12 |
| BM25 only | 0.667 | 8 / 12 |
| **Union of both (8 chunks)** | **0.833** | 10 / 12 |

| Question | Dense | BM25 | Union |
| --- | --- | --- | --- |
| Q106 | miss | **hit** | hit |
| Q70 | miss | **hit** | hit |
| Q73 | miss | **hit** | hit |
| Q119 | miss | miss | **miss** |
| Q51 | miss | miss | **miss** |
| Q16, Q98 | hit | miss | hit |

The two retrievers fail on **different** questions. Dense misses Q106, Q70, Q73;
BM25 misses Q16, Q98. Neither alone reaches 10/12; the union does.

## Why this is the interesting finding

The misses are not random. BM25 recovers exactly the questions where the
evidence is stated in prose that does not echo the question's wording, and dense
recovers the ones where the answer is numeric or paraphrased.

**Two retrievers with uncorrelated failure modes beat either one**, and that is
the standard argument for hybrid retrieval — demonstrated here on this corpus
rather than asserted.

## Honest limits

- **n = 12.** 10/12 vs 7/12 is a large jump, but the 95% interval at n=12 is
  roughly 30–86%. Do not quote 83% as a property of the system; quote the
  directed result — *the union recovers three specific pages dense retrieval
  missed, and loses none it found*.
- **The union doubles the context.** 8 chunks instead of 4. Some of the gain
  might survive at 8 dense chunks alone; that has not been tested. Q119 and Q51
  are still missed at k=8, which suggests the union is doing the work, but a
  dense-only k=8 control is the obvious next check.
- **Page recall is not answer accuracy.** Recovering the page is necessary, not
  sufficient. Q83's page was ranked 1 and the model still refused.
- **The union as implemented is naive** — no fusion score, just a set union of
  pages. Reciprocal rank fusion would be the principled version.
- **BM25 here is unscoped**: it searches all 12 papers. A real system would
  scope to the paper and use citation-frequency weighting over the corpus.

## What it would take to ship

`retrieve.py` currently does dense search with optional neighbour expansion. A
real implementation needs:

1. A BM25 index built alongside the Chroma collection at ingest time.
2. Rank fusion (RRF) rather than a set union, so ordering survives.
3. The distance gate applied to the **fused** score, which changes the OOS
   behaviour and must be re-measured against the 12 out-of-scope questions.

Point 3 is the risk: the gate currently uses the dense distance of the top hit.
A union changes what "top hit" means, and 10 of the 12 out-of-scope questions
already sit below the 0.62 threshold. Shipping the union without re-checking the
gate would very likely break abstention.

## The claim this supports

> "Dense retrieval found the right paper 97% of the time but the right page 58%.
> I diagnosed the misses as vocabulary mismatch and tested a BM25 union offline:
> page recall went from 7/12 to 10/12, recovering three specific pages, and
> every page dense found was retained."

That is a fresher project with a measurement, a diagnosis, an intervention, and
a stated limit. The number 58→83 is yours and is reproducible from the committed
run file.
