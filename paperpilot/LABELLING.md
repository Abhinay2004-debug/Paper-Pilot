# Labelling the remaining 108 in-scope questions

The pilot used 12 in-scope questions with hand-verified page+quote evidence.
The other 108 have a prose `expected_answer` and **no evidence block**, so they
are unverifiable: nothing checks that the answer is true of the paper it cites.

`label_eval_questions.py` was written to close that gap mechanically. **It does
not work well enough to use.** This document records what was tried, what the
numbers are, and what a person would actually have to do.

## The calibration test

The script locates the PDF sentence that best matches each `expected_answer`,
using content-word overlap plus a triple weight on numbers, and refuses to
answer when the top two sentences score within `margin` of each other.

Calibration is the only fair test: run it on the 12 questions whose pages were
already established by hand, and see whether it recovers them.

```
.venv/bin/python label_eval_questions.py pilot_evidence.json --check-existing
```

```
Q1    p2  -> p2   AGREE      Q49   p8  -> p8   AGREE
Q16   p6  -> p6   AGREE      Q51   p1  -> p8   differ
Q25   p8  -> p8   AGREE      Q70   p4  -> p4   AGREE
Q33   p3  -> p3   AGREE      Q73   p2  -> p2   AGREE
Q83   p5  -> p1   differ     Q98   p7  -> p6   differ
Q106  p4  -> p4   AGREE      Q119  p7  -> p19  differ

8/12 inferred pages agree
```

**8 of 12.** A tool that agrees with the truth two times in three is not a
labeller. Four failures, and they are not near-misses:

| Question | Truth | Inferred | What the script picked |
| --- | --- | --- | --- |
| Q83 | p5 | p1 | a figure caption: `1st 5th 10th 15th 20th ... 55 60 65 70 75` |
| Q98 | p7 | p6 | `We pretrained our models on Meta's Research Super Cluster` — the compute claim, not the Table 2 figures |
| Q119 | p7 | p19 | `We assigns weighted scores of w = {-1, -0.5, 0, 0.5, 1}` — scores the tokens, not the default weights |
| Q51 | p1 | p8 | a results sentence, not the definition |

## Why the overlap heuristic fails

`expected_answer` strings are paraphrases. They share vocabulary with four or
five sentences across a paper, and the sentence that *states the fact* is not
reliably the one with the most overlapping words.

- The schema asks for a quote that **contains the fact that answers the
  question**. It is a semantic criterion.
- The script scores **lexical overlap**. It is a proxy.

Lexical overlap is adequate when the answer is a distinctive run of numbers or
a rare phrase, and unreliable when a paper discusses its own result in several
places. That is most of the corpus.

Two heuristics were tried and both made calibration worse:

- **Prose filter** (reject sentences that are mostly numerals, or captions).
  Necessary — without it the matcher returns table debris — but it only removed
  the worst cases.
- **Mechanism cue** (boost sentences containing "is calculated", "is defined",
  … for questions starting "how is/does"). **Degraded 8/12 to 7/12**; it cost
  Q16 and Q51 and fixed nothing. Reverted.

## What is actually verifiable

Applying the matcher to the 108 unlabelled records and keeping only the quotes
whose numbers are *all* present:

| Class | Count | Status |
| --- | --- | --- |
| Derived quote contains every number in the answer | 56 | candidate, still unchecked for meaning |
| At least one number missing from the derived quote | 52 | the match is probably wrong, or the answer is |
| Excluded by the prose filter | 0 | — |

The 56 are the only records where a mechanical check passes at all. That is not
the same as correct: Q2 passes the numeric check (it has one number) while
citing a sentence about softmax saturation rather than the attention formula.

**Even the 8/12 agreement rate means roughly 37 of the 56 are likely wrong.**

## What a person has to do

Per record, and there is no shortcut:

1. Read the `expected_answer`.
2. Find the PDF page that states it — the answer, not the surrounding section.
3. Copy a 60–300 character span character-for-character.
4. Confirm the span contains the answer, not merely the topic.
5. Run `check_benchmark.py`, which verifies the span resolves to the page.

Step 4 is judgement and cannot be automated with the effort available here.

Realistic rate for someone who knows the papers: 3–5 minutes each. That is
6–9 hours for 108 records. With a subject-matter reviewer checking the
semantics, longer.

## Recommendation

**Do not ship the 108 as labelled.** Options, in order of honesty:

1. **Ship the pilot as the benchmark.** 12 questions with verified evidence, 80
   out-of-scope with reasons, and a documented statement that the other 108 are
   unlabelled. Defensible and already done.
2. **Label by hand, paper by paper.** 10 questions per paper, ~45 minutes per
   paper, 12 sittings. The calibration script can propose a page to start from,
   but a person must accept it.
3. **Cut the bank to what is verified.** Keep the 12 pilot questions plus the 80
   out-of-scope records, delete the other 108. A 92-question benchmark with no
   unverified answers is worth more than a 200-question one with 108 guesses.

What is not acceptable is attaching the script's output to the 108 and calling
them labelled. The calibration test exists to prevent exactly that.

## What the script is still good for

- `--check-existing` as a regression check when hand labels are edited.
- Proposing a starting page for a human labeller, so they scroll less.
- The prose filter and page-resolution check, reused by any future labeller.
