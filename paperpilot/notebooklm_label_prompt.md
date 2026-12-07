# NotebookLM prompt: label the 108 remaining questions

Copy the block below into NotebookLM with **one paper as the only source**, and
paste that paper's 10 questions in the `QUESTIONS` section.

Then verify the result before trusting it:

```
python check_benchmark.py round2_<arxiv-id>.json
```

`0 errors` means every quote was found on the page it claims. That test is
mechanical and it catches the failure that matters most — invented quotes.

---

## The prompt

```text
TASK
For each question below, find the ONE sentence in this source that states the
answer, and return its page number and the sentence copied verbatim.

Output ONE fenced json block and nothing else.

JSON SHAPE
{
  "schema_version": 2,
  "source_description": "<bare arXiv id, e.g. 2307.03172 - no .pdf>",
  "questions": [
    {
      "id": "<the id I gave you>",
      "paper_id": "<bare arXiv id>",
      "page": <1-based PDF page, title page = 1>,
      "quote": "<80-300 characters, copied character-for-character from that page>"
    }
  ]
}

QUESTIONS
<paste the 10 question ids and question text here>

HARD RULES
1. The quote MUST be copied character-for-character. Do not paraphrase, do not
   fix typos, do not join two sentences that are far apart.
2. The quote must CONTAIN the fact that answers the question. A sentence that
   merely mentions the same topic is wrong - this is the mistake to avoid.
3. If no single sentence states the answer, put null:
   {"id": "Q5", "paper_id": "...", "page": null, "quote": null}
   That is a useful answer. Do not invent one.
4. No answer may depend on reading a figure or table image. If the answer is
   only in a table, use the sentence in the body text that reports it.
5. Page numbers are the PDF viewer's page, counting the title page as 1.
6. Output valid JSON only. No commentary before or after the block.

WORKED EXAMPLE (correct)
Question: How does SELF-RAG decide when to retrieve?
Answer: page 7, quote "As a default configuration, we assign the weight terms
ISREL , ISSUP , ISUSE values of 1.0, 1.0 and 0.5, respectively."

WORKED EXAMPLE (wrong, and the reason)
Question: How does SELF-RAG decide when to retrieve?
Answer: page 19, quote "We assigns weighted scores of w = {-1, -0.5, 0, 0.5, 1}
to the tokens ISUSE ={1, 2, 3, 4, 5}"
Why wrong: it shares vocabulary with the question but states a different
mechanism. Topical overlap is not an answer.
```

---

## Do this on one paper first

Take **2307.03172** (Lost in the Middle) and label its 10 questions — the same
paper used in `PILOT_EVIDENCE_PROMPT.md`, where the approach already produced 5
correct pages out of 10 on the first attempt and 10 out of 10 after page repairs.

Check the result before doing the other 11:

1. `check_benchmark.py` reports 0 errors → the quotes are real
2. Compare each page against what you know the answer to be → the harder check
3. If accuracy is high, continue. If it is below roughly 7/10, stop; the
   approach is not working and repeating it 12 times will not help.

## Then apply

Convert the per-paper files into evidence blocks and merge:

```
python apply_label_picks.py <picks.json>
```

or, if you keep the NotebookLM JSON shape, `label_eval_questions.py` already
reads `{page, quote}` pairs — merge with a short script rather than by hand.
