# Retrieval audit — the same 12 questions, three definitions of "relevant"

Computed from `pilot_k8_r1_refixed.jsonl`. No model calls, no new labels.

## The one table that explains everything

Your `evaluation_results.json` reports precision@4 `0.748`, hit rate@4 `0.967`,
MRR `0.872`. Those numbers come from a relevance rule inside `evaluate.py`: a
chunk counts when it is **from the right paper** and **shares two words** with
the expected answer.

Scoring the *same run* three ways:

| "Relevant" means | P@4 | R@4 | R@8 | MRR | nDCG@8 |
| --- | --- | --- | --- | --- | --- |
| **A.** Right paper + 2 shared words *(their rule)* | 0.833 | 1.000 | 1.000 | 1.000 | 0.962 |
| **B.** Right paper only | 0.833 | 1.000 | 1.000 | 1.000 | 0.962 |
| **C.** Right paper **and** the page holding the answer | **0.250** | **0.583** | **0.583** | **0.479** | **0.468** |

A and B are identical to three decimal places. The "two shared words" test
never rejects anything B would accept, because the median answer supplies 26
candidate words and matching two is close to free. **The published metric is B
wearing A's name.**

C is what the system actually has to do to answer, and it is roughly half.

## Per-question page rank

| Q | Evidence page | Rank of that page | Top-1 page | Top-1 distance |
| --- | --- | --- | --- | --- |
| Q1 | 2 | 1 | 2 | 0.4059 |
| Q16 | 6 | 1 | 6 | 0.2937 |
| Q25 | 8 | 2 | 7 | 0.5032 |
| Q33 | 3 | 1 | 3 | 0.4484 |
| Q49 | 8 | 1 | 8 | 0.3640 |
| Q83 | 5 | 1 | 5 | 0.3809 |
| Q98 | 7 | 4 | 77 | 0.3736 |
| Q51 | 1 | **miss** | 22 | 0.3371 |
| Q70 | 4 | **miss** | 9 | 0.4610 |
| Q73 | 2 | **miss** | 4 | 0.5556 |
| Q106 | 4 | **miss** | 5 | 0.4596 |
| Q119 | 7 | **miss** | 9 | 0.5336 |

Five pages were never returned, not merely ranked low.

## Is the index missing them?

Checked offline: rebuilding the corpus text and searching for each verified quote
finds **all 12 quotes inside a single 1200-character chunk**. The evidence text
is present and indexed.

So the five misses are **ranking failures, not coverage failures**. The retriever
had the page available and preferred another one — usually a page dense in
numbers or repeated axis labels (Q119 → p9 is a results table; Q51 → p22 is a
related-work page; Q73 → p4 duplicates the p2 sentence).

This rules out the ingest-bug hypothesis as the explanation for these five. It
does not clear `ingest.py`'s chunk-id handling in general, only as a cause here.

## Abstention is not 8/80

The report `out_of_scope_refusal_rate = 0.10` is the **distance gate only** —
questions whose best distance exceeded `0.62`. It never calls the model.

Two layers exist:

| Layer | Pilot result | Scaled to 80 |
| --- | --- | --- |
| Distance gate (> 0.62) | 2 / 12 = 17% | 8 of 80 |
| Generator refusal | 10 / 12 = 83% | must carry the remaining 72 |

**The generator caught 10 of 10 questions that reached it.** With 10/10 the
95% lower bound is 70% (rule of three), so the defensible claim is *at least
58/80*, not 80/80.

The gate is also thin: 10 of 12 out-of-scope questions sit **below** the
threshold, the closest at 0.574 vs the 0.62 cut. Only `oos_078` (0.794) and
`oos_076` (0.833) are comfortably out. `MAX_DISTANCE = 0.62` is doing almost no
work, and raising `k` narrows that margin further.

## The RAG metric set, and which parts you can compute

| Stage | Metric | Needs | Do you have it? |
| --- | --- | --- | --- |
| Retrieval | precision@k | relevant chunk ids | ✅ 12 pages |
| Retrieval | recall@k | all relevant chunk ids | ✅ page-level |
| Retrieval | MRR | rank of first relevant | ✅ |
| Retrieval | nDCG@k | graded relevance | ⚠️ binary only |
| Generation | faithfulness | judge model | ❌ |
| Generation | answer relevance | judge model | ❌ |
| Generation | abstention rate | OOS set | ✅ 12/12 pilot |
| Generation | answer correctness | verified answers | ⚠️ 12 hand-checked |

You have the full **retrieval** column and half the **generation** column. The
missing generation metrics need a judge model, which is a different project.

## What this means for the 120-question run

Running all 120 would produce column A/B numbers again — they would read
~75–97% and would not change what is true. To get column C for all 120 you need
a page label per question, and 108 of those do not exist.

**The information you are looking for is already in the 12-question run.** More
questions would narrow the interval (30–86% at n=12, 42–74% at n=36) but would
not change the conclusion: retrieval finds the paper and misses the page.
