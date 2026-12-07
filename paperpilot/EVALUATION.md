# Paper-Pilot evaluation: complete findings

One document. Everything measured, what is verified, what failed, and why.
Long-form detail lives in the linked files; this is the index and the summary.

Run: `pilot_k8_r1_refixed.jsonl` — 24 questions, 0 errors, `k=8`,
`neighbour_radius=1`, `evidence_v2`, temperature 0, `max_distance 0.62`.

---

## 1. Headline

| Measure | Value | Covers |
| --- | --- | --- |
| In-scope answered | **9 / 12** | pilot |
| In-scope refused | 3 (Q70, Q83, Q119) | pilot |
| Out-of-scope refused | **12 / 12** | pilot |
| Page recall@4 | **7 / 12 = 0.583** (95% CI 33–83%) | 12 labelled |
| Paper recall@4 | ~1.000 | all 120 |
| Gate threshold optimum | **0.45** (52 errors / 200) vs shipped 0.62 (72) | 200 |

The three in-scope failures split by cause: **Q70 and Q83 are generation
refusals** — the answering sentence was in the chunks handed to the model
(distances 0.4837, 0.3809) — and **Q119 is a retrieval failure**: the page
stating the default critic weights was never returned at k=4 or k=8.

## 2. The measurement problem this project found

`evaluate.py` marks a chunk relevant when it comes from the right paper and
shares **two words** with the expected answer. Measured:

| Chunk from | Passes that rule |
| --- | --- |
| The expected paper | 447/600 = **74.5%** |
| A different paper | 289/720 = **40.1%** |

A right-paper chunk passes three times in four regardless of content, so the
published precision@4 0.748 and hit rate 0.967 both reduce to *"the retriever
found the right paper"*. Rescored on the page that holds the answer:

| Definition | P@4 | R@4 | MRR | nDCG@4 |
| --- | --- | --- | --- | --- |
| Right paper + 2 words | 0.833 | 1.000 | 1.000 | 0.908 |
| Right paper only | 0.833 | 1.000 | 1.000 | 0.908 |
| **Right paper and page** | **0.250** | **0.583** | **0.479** | **0.440** |

Context for "low": four random chunks out of 1,020 hit the evidence page 1.8% of
the time, so 58.3% is **32× random**. Pages hold ~5 chunks each, which caps
single-page precision near 0.25 by construction.

Detail: [RETRIEVAL_AUDIT.md](RETRIEVAL_AUDIT.md)

## 3. What did not work

- **More dense context.** Recall is flat at 7/12 for k=4, 6 and 8. The extra
  chunks recovered zero pages.
- **The distance gate.** Best-distance distributions overlap across 0.39–0.56.
  AUC for `d1` is **0.243** — inverted: out-of-scope questions score *closer*
  than in-scope ones. The gate catches 2 of 12, both `unrelated`. Abstention is
  done by the generator, not the gate.
- **Automatic page labelling.** 8/12 against hand-verified pages. The failures
  are semantic, not mechanical.

Detail: [ABSTENTION.md](ABSTENTION.md), [LABELLING.md](LABELLING.md)

## 4. What did work, and its limits

Adding BM25 to dense retrieval:

| Retriever | Page recall@4 | Chunks |
| --- | --- | --- |
| Dense @4 | 7/12 | 4 |
| Dense @8 | 7/12 | 8 |
| BM25 @2 | 8/12 | 2 |
| **Dense@4 + BM25@2** | **10/12** | **6** |

The two retrievers fail on different questions — dense misses Q106, Q70, Q73;
BM25 misses Q16, Q98. That mutual coverage is the actual result.

**Limits**: n=12; the union doubles context; it is a set union, not rank fusion;
and the distance gate was not refitted, so shipping it would likely break
abstention (10 of 12 out-of-scope questions already sit below 0.62).

Detail: [HYBRID_RETRIEVAL.md](HYBRID_RETRIEVAL.md)

## 5. Dataset state

Fixed and machine-verified: 200 questions, 120/80 split, 10 per paper, no pasted
headings, no LaTeX in answers, answer length 150–500, out-of-scope 60/15/5 with
`paper_id` rules, and 12 page+quote blocks in the dataset itself.

**Not fixed: 108 in-scope questions have no page label.** This is the only thing
preventing page-level measurement over 120, and it cannot be automated — the
matcher calibrates at 8/12.

Detail: [DATASET_STATUS.md](DATASET_STATUS.md)

## 6. Known-defective records

| Record | Defect |
| --- | --- |
| Q76 | Reports `MAP` 0.722 / 0.596 / 0.733; the paper reports `NDCG@10` only |
| Q67 | Claims a fine-tuning jump to 42.1%, a figure absent from the paper |
| Q51 | Scored answered, but its evidence came from results pages, not the definition on p1 |
| Q119 | Correct answer exists on p7; never retrieved |

The numeric defects were found by checking every answer's numbers against its
own PDF — 2 of 120 failed. That check cannot detect prose errors.

## 7. Interview answers

Number-by-number guidance, including how to answer "why so low" without
implying the system underperforms: [INTERVIEW.md](INTERVIEW.md)

## Supporting documents

| File | Contents |
| --- | --- |
| [RESULTS.md](RESULTS.md) | Full pilot results and theories tested and rejected |
| [RETRIEVAL_AUDIT.md](RETRIEVAL_AUDIT.md) | Three relevance definitions, per-question page ranks, index coverage |
| [ABSTENTION.md](ABSTENTION.md) | Gate separation analysis and threshold sweep |
| [HYBRID_RETRIEVAL.md](HYBRID_RETRIEVAL.md) | BM25 union experiment and its ablation |
| [DATASET_STATUS.md](DATASET_STATUS.md) | What is verified, what needs a person |
| [LABELLING.md](LABELLING.md) | Why automatic labelling failed, with numbers |
| [BENCHMARK_SCHEMA.md](BENCHMARK_SCHEMA.md) | Field contract for the 200 questions |
| [PILOT_REVIEW_MANUAL.md](PILOT_REVIEW_MANUAL.md) | The rubric used to verify the 12 labels |
| [INTERVIEW.md](INTERVIEW.md) | Prepared answers |

## Reproducing

```
python final_report.py --runs pilot_k8_r1_refixed.jsonl      # every number above
python hybrid_retrieval_experiment.py                         # the 58% -> 83% result
python retrieval_sweep.py --all --k 8 --neighbour-radius 1 --output retrieval_all.jsonl
python check_benchmark.py eval_questions.json
```
