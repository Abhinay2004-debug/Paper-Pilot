# Round 1.5 — evidence for the 12 pilot questions

Only the 12 in-scope questions the pilot actually asks need a page + quote. The
other 108 are used by no run today, so label them later if you decide to measure
on all 120.

For each row below, the existing question text is **already written**. NotebookLM
only has to supply two things: the page, and one verbatim quote that contains the
answer.

## Prompt (load all 12 PDFs, paste the question text as-is)

```text
TASK
For each record below I give you the paper's arXiv id and a question. Do NOT
rewrite the question. Find the page in that paper that answers it and copy one
verbatim span from that page.

Output ONE fenced json block and nothing else:

{
  "schema_version": 2,
  "dataset_name": "PaperPilot pilot evidence",
  "counts": {"in_scope": 12, "out_of_scope": 0, "total": 12},
  "questions": [
    {
      "id": "<the id I gave you>",
      "number": <1..12 in the order I gave you>,
      "scope": "in_scope",
      "paper_id": "<bare arXiv id, no .pdf>",
      "paper_title": "<exact title>",
      "section": "<one short heading per paper, same value on all records of that paper>",
      "question": "<my question text, unchanged>",
      "expected_answer": "<plain prose, 150-500 chars, 2-4 sentences, answers the question>",
      "evidence": {
        "page": <1-based PDF page, title page = 1>,
        "quote": "<verbatim 60-300 char span from that page containing the answer>"
      },
      "difficulty": "easy" | "medium" | "hard",
      "answer_type": "numeric" | "table" | "list" | "qualitative"
    }
  ]
}

HARD RULES
1. The quote MUST be copied character-for-character from the page you cite. Do
   not paraphrase, do not fix typos, do not join distant sentences. If you
   cannot copy a span containing the answer, set evidence to null and say so in
   expected_answer - I would rather have a hole than an invention.
2. The quote must contain the fact that answers the question.
3. No answer may depend on reading a figure or a table image alone.
4. No LaTeX, no backslashes, no dollar signs, no markdown, no headings.
5. Do not change my question wording.
6. Output valid JSON only, no commentary.

THE RECORDS (id | arXiv id | question):

Q1 | 1706.03762 | What primary limitation of Recurrent Neural Networks (RNNs) does the Transformer architecture overcome?
Q16 | 1810.04805 | How is BERT fine-tuned for extractive question answering on datasets like SQuAD v1.1?
Q25 | 1908.10084 | Why is the element-wise difference vector |u - v| critical when fine-tuning SBERT with the classification objective?
Q33 | 2004.04906 | How does the "in-batch negatives" training technique function in DPR?
Q49 | 2005.11401 | What impact does increasing the number of retrieved documents k at test time have on RAG-Sequence vs RAG-Token?
Q51 | 2201.11903 | What is Chain-of-Thought (CoT) prompting, and how does it differ from standard few-shot prompting?
Q70 | 2210.03629 | Why are ReAct agent trajectories more human-interpretable and controllable than black-box LLM outputs?
Q73 | 2212.10496 | Why does HyDE work even when the generated hypothetical document contains factual errors or hallucinations?
Q83 | 2307.03172 | How does increasing context length (e.g. from 10 to 30 documents) affect performance when the target information is hidden in the middle?
Q98 | 2307.09288 | What hardware and training compute were required to pre-train Llama 2 70B on 2 trillion tokens?
Q106 | 2309.15217 | What dataset was created by Es et al. to validate the alignment of Ragas metrics with human judgments?
Q119 | 2310.11511 | What inference-time weights (w_{\text{ISREL}}, w_{\text{ISSUP}}, w_{\text{ISUSE}}) are recommended by default in SELF-RAG?
```

## Then repair and validate

```bash
cd paperpilot
.venv/bin/python check_benchmark.py pilot_evidence.json --fix-pages
```

`--fix-pages` rewrites `evidence.page` from the quote wherever the quote resolves
to exactly one page, so a printed-vs-physical page offset repairs itself. What it
**cannot** repair is `quote not found on any page` — that is a fabrication or a
paraphrase, and means the record has to be re-prompted.

## Why only 12

`evaluate_answers.py --pilot` selects 12 in-scope questions, one per paper, plus
12 out-of-scope. Those 24 are what every pilot run measures. Labelling 120 to
measure 12 would be effort spent on questions no run consumes.
