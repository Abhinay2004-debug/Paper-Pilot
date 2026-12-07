# Interview answers: precision, recall, and "why so low"

Three questions get asked. The answers are below, with the numbers that back
them. Do not memorise the values in isolation — the argument is that the number
depends on the definition, and you know which definition you used.

## The numbers

| Definition of "relevant" | P@4 | R@4 | MRR | nDCG@4 |
| --- | --- | --- | --- | --- |
| Right paper + two shared words *(the original metric)* | 0.833 | 1.000 | 1.000 | 0.908 |
| Right paper only | 0.833 | 1.000 | 1.000 | 0.908 |
| **Right paper and the page holding the answer** | **0.250** | **0.583** | **0.479** | **0.440** |

Full 120-question run, as originally reported: P@4 `0.748`, hit rate `0.967`,
MRR `0.872`.

## Q: "What was your precision@k and recall@k?"

> "Depends on the definition, and that was the finding. With the metric my
> harness shipped — a chunk counts if it is from the right paper and shares two
> words with the answer — P@4 was 0.748 across 120 questions, MRR 0.872, hit rate
> 0.967.
>
> Then I checked what that metric was actually measuring. I took chunks from the
> *wrong* paper and tested them against the same rule: 40% passed. Right-paper
> chunks passed 74.5% of the time. A rule that 40% of unrelated text satisfies is
> not measuring relevance — it was measuring 'did we retrieve from the right
> document'.
>
> So I hand-verified 12 questions at page level: does the returned set contain
> the page that actually states the answer? P@4 dropped to 0.250, recall to
> 0.583, MRR to 0.479."

The point to land: **you did not discover a low number, you discovered a wrong
one, and then measured properly.**

## Q: "Why are they so low?"

Four reasons, in the order that matters:

1. **The task is retrieval, not classification.** The corpus is 1,020 chunks
   across 12 papers. Four random chunks hit the evidence page **1.8%** of the
   time. At 58.3% the system is **32× random**. For a 384-dimensional embedding
   over 294 pages of dense scientific PDF, that is a normal number, not a broken
   one. Precision at 0.25 means one of every four retrieved chunks is the exact
   page holding the answer — with 5 chunks per page, that is close to what a
   single-answer target allows.

2. **The questions are adversarially specific.** They were written about
   individual facts — a table row, a hyperparameter, a metric on one benchmark.
   Many answers exist on exactly one page of a 25-page paper. Multi-hop and
   table questions dominate the misses.

3. **Vocabulary mismatch between question and evidence.** The five misses at
   k=4 and k=8 shared a shape: the question used different words from the page
   that answers it, while the pages that won were dense in numerals and table
   labels. That is an embedding limitation on short factual queries, not noise.

4. **Chunking splits context.** Pages average 3,621 characters and chunks are
   1,200, so 33% of chunks span two pages. Neighbour expansion exists because of
   this, and one verified quote still straddles a boundary.

## Q: "What would you do to improve it?"

Ranked by expected value, with what is already measured:

**1. Hybrid retrieval — measured, 58% → 83% page recall.**
BM25 and dense retrieval failed on *different* questions: dense missed Q106,
Q70, Q73; BM25 missed Q16, Q98. The union reached 10/12, recovering three pages
and losing none. The cheapest configuration was dense@4 + BM25@2 — six chunks.

**2. Cross-encoder reranking — not yet measured, highest remaining ROI.**
A reranker scores `(query, chunk)` jointly instead of comparing two
independently-computed embeddings, and produces a relevance score that can
actually be thresholded. This is the standard next step and I would run it
before touching anything else.

**3. Question-scoped retrieval.** Scope the search to the paper the question is
about. 28% of retrieved slots were chunks from the wrong paper — a quarter of the
budget spent on documents that cannot contain the answer. CRAG does this with a
per-question filter.

**4. Smaller chunks with neighbour expansion.** 33% of chunks span two pages at
1,200 characters; 600/100 drops that to 16% at the cost of more chunks.

**5. A better embedding model.** `all-MiniLM-L6-v2` is a 384-dimensional model
tuned for semantic similarity. On short factual queries over scientific PDFs,
BM25 matched it at two chunks. A domain-suited or larger model is the obvious
substitution, and the fact that BM25 wins is evidence the current one is the
bottleneck.

## Q: "How do you know the improvement is real?"

The honest answer, because they will probe it:

> "It isn't established at 120 questions, because 108 of them have no page label.
> The hybrid result is 10 of 12 versus 7 of 12. At n=12 the 95% interval is
> roughly 30–86%, so I do not claim 83% as a property of the system. What I claim
> is the directed result: the union recovers three specific pages dense retrieval
> missed, and loses none it found. That is checkable by hand, and I checked it."

Then state what would settle it: page labels for all 120 (about 40 minutes of
click-through with the tooling in the repo), and a dense-only k=8 control, which
I already ran — dense@4 and dense@8 both score 7/12, so the gain is the second
retriever and not extra context.

## The trap to avoid

Do not quote `0.748` as your precision and then say it is low. It is not low; it
is **wrong**, and saying "low" implies the system underperforms when the real
story is that the metric over-reported. The correction from 0.748 to 0.250 is the
strongest thing in the project, and it only reads as strength if you present it
as a corrected measurement rather than a disappointment.
