# Dataset status: what is fixed, what is not, and who can fix it

Audited after the fixes in `723f0a7`. This file exists so nobody has to re-derive
it, and so the line between "verified by machine" and "requires a person" is
explicit.

## Fixed and machine-verified

Each of these is checked by a script against the PDFs or against the file
itself. They cannot silently regress without the check failing again.

| Property | Status |
| --- | --- |
| 200 questions, 120 in-scope / 80 out-of-scope, `counts` block correct | ✅ |
| Exactly 10 in-scope per paper, all 12 papers, one section heading each | ✅ |
| No pasted document headings in any question or answer | ✅ |
| No LaTeX in any `expected_answer` | ✅ |
| Every `expected_answer` between 150 and 500 characters | ✅ |
| Out-of-scope split 60 hard-negative / 15 adjacent / 5 unrelated | ✅ |
| Out-of-scope `paper_id` null except for hard negatives | ✅ |
| Out-of-scope `evidence` null, every record carries a `reason` | ✅ |
| 12 verified page + verbatim quote blocks present in the dataset itself | ✅ |
| Every one of those 12 quotes resolves to its cited page | ✅ |

The 12 quotes were hand-verified earlier and are re-checked by
`check_benchmark.py`; the 11 cross-paper preambles and the Q120 tail were
stripped in `723f0a7` and every answer now sits inside the schema's length range.

## Not fixed, and I can fix it without you

| Item | What it is | Risk of doing it |
| --- | --- | --- |
| `number` field missing on all 200 | The schema wants `number` 1..200 contiguous | Low — it is a derived counter, but it must match the id order and out-of-scope records start at 121 |
| LaTeX in 5 questions | Q3, Q14, Q75, Q115, Q119 carry `d_{\text{model}}`-style markup | **Medium** — these are the questions the retriever embeds. Rewriting them changes what is searched, so retrieval results for those 5 would no longer be comparable to the committed runs |
| Out-of-scope `expected_answer` is one repeated string | All 80 say "Not supported by the provided corpus." | Low for scoring (the field is unused for OOS) but the schema says it should be null |

None of these change any published number. The second one changes the *input* to
five questions, which is why it is listed separately rather than done.

## Requires you, and cannot be automated

**108 in-scope questions have no page label.** This is the only thing standing
between the dataset and full page-level measurement. It is also the one thing
that cannot be derived reliably: `label_eval_questions.py` was built to do it
and calibrated at **8/12** against the hand-verified pages, which is not good
enough to trust.

The failure is semantic, not mechanical. For Q21 the matcher selected the
section that *introduces* the 49,995,000 computation rather than the sentence
that *states* it. Both share the same vocabulary; only a reader knows which one
answers the question.

### The cheap version of the job

You do not need to author quotes. `verify_labels.py` generates a page showing
each question, its claimed answer, and five real sentences from the PDF. You
click the sentence that states the answer, or "none of these". Picks are written
to `label_picks.json` and applied with `apply_label_picks.py`, which re-checks
every pick against the PDF and rejects any whose quote is not on the claimed
page.

```
python verify_labels.py eval_questions.json --output verify_labels.html
# open verify_labels.html, click through, export label_picks.json
python apply_label_picks.py label_picks.json
python check_benchmark.py eval_questions.json
```

Roughly 20 seconds per question once familiar: **40 minutes for all 108**, and
it can be done a paper at a time because progress is saved in the browser.

## Is the structure of the 200 questions sound?

Mostly yes, and the parts that matter for measurement are now clean.

What is sound: the balance (10 per paper), the out-of-scope design (60/15/5 with
pinned papers for hard negatives), the absence of duplicates, and the fact that
every answer now sits inside the schema's length band and cites its own paper
rather than the next one.

What is not sound, in order of consequence:

1. **108 unlabelled pages.** Without them, page-level recall only exists for 12
   questions, and every page figure carries a ±28 point interval.
2. **Out-of-scope labels were generated, not verified.** The `reason` strings are
   specific and plausible, but nothing checks that the claimed missing fact is
   actually absent from the paper. Q119 taught this lesson: a label can read
   perfectly and be wrong.
3. **The questions were written by a model.** Q76 asserts `MAP` figures the HyDE
   paper never reports, and Q67 cites a `42.1%` that does not appear. Both were
   caught only because numbers are checkable. Prose errors would not have been.

So: the structure is defensible and the mechanical defects are gone. The
substantive risk is that the *content* of answers and out-of-scope reasons was
never verified against the papers, and 108 of them still are not.
