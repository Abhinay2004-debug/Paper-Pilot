"""Validate eval_questions.json against the benchmark schema and the PDFs on disk.

Two layers of checking:

  structural  required keys, types, enums, unique ids, no scaffolding bleed,
              no duplicate question text.
  evidence    every in-scope `evidence.quote` must appear verbatim (modulo
              whitespace and hyphenation) on `evidence.page`. Where a PDF is
              available the validator also reports whether one ingest-sized
              chunk holds the whole quote, because that is the assumption
              `neighbour_radius` exists to cover.

Usage:
    python check_benchmark.py [path/to/questions.json] [--pdf-dir DIR]

Exit code 0 = no errors (warnings allowed), 1 = errors found.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

import config
from chunking import split_text

SCOPES = ("in_scope", "out_of_scope")
OOS_CATEGORIES = ("hard_negative", "adjacent_topic", "unrelated")

# Accepted id shapes. Keep the historical Q1/oos_001 style working so that old
# run records and the review manual still line up.
ID_PATTERN = re.compile(r"(?:Q\d{1,4}|OOS\d{1,4}|oos_\d{1,4})")

# Characters PyMuPDF emits for quotes; folded to ASCII so typography can never
# make a correct quote look wrong.
_QUOTE_MAP = "\u2018\u2019\u201c\u201d"
_QUOTE_ASCII = "''\"\""

MIN_QUOTE_CHARS = 50
MIN_ANSWER_CHARS = 80

SCAFFOLDING = re.compile(r"questions?\s*\(q\d+", re.I)


def squash(text: str) -> str:
    """Drop all whitespace and hyphens so line wrapping and hyphenation in the
    PDF cannot make a verbatim quote look like a paraphrase."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    for fancy, plain in zip(_QUOTE_MAP, _QUOTE_ASCII):
        text = text.replace(fancy, plain)
    # Em/en dashes are typed inconsistently; fold them before hyphens go.
    text = text.translate({0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-",
                           0x2014: "-", 0x2212: "-"})
    return re.sub(r"[\s\-]+", "", text).lower()


class Result:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, qid, message):
        self.errors.append(f"{qid}: {message}")

    def warn(self, qid, message):
        self.warnings.append(f"{qid}: {message}")


def check_structure(data, result):
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        result.error("<file>", "no questions array")
        return []

    for qid, count in Counter(q.get("id") for q in questions).items():
        if count > 1:
            result.error(qid, f"duplicate id ({count} times)")

    numbers = [q["number"] for q in questions if isinstance(q.get("number"), int)]
    if len(numbers) != len(questions):
        result.error("<file>", "every question needs an integer `number`")
    elif len(set(numbers)) != len(numbers):
        result.error("<file>", "`number` values are not unique")
    elif sorted(numbers) != list(range(1, len(questions) + 1)):
        result.warn("<file>", "`number` is not a contiguous 1..N range")

    scope_counts = Counter(q.get("scope") for q in questions)
    declared = data.get("counts")
    if isinstance(declared, dict):
        for scope, actual in scope_counts.items():
            if declared.get(scope) not in (None, actual):
                result.error(
                    "<file>",
                    f"counts.{scope} says {declared.get(scope)} but file has {actual}",
                )

    seen_text = {}
    for q in questions:
        qid = q.get("id")
        scope = q.get("scope")

        if not ID_PATTERN.fullmatch(str(qid)):
            result.error(qid, "id must look like Q001, Q1, OOS001 or oos_001")
        if scope not in SCOPES:
            result.error(qid, f"scope {scope!r} not in {SCOPES}")
            continue

        question = q.get("question") or ""
        if not question:
            result.error(qid, "missing question")
        key = squash(question)
        if key in seen_text:
            result.error(qid, f"same question text as {seen_text[key]}")
        else:
            seen_text[key] = qid
        if SCAFFOLDING.search(question):
            result.error(qid, "question contains a pasted document heading")

        if scope == "in_scope":
            check_in_scope(q, qid, result)
        else:
            check_out_of_scope(q, qid, result)
    return questions


def check_in_scope(q, qid, result):
    for field in ("paper_id", "paper_title", "section", "expected_answer"):
        if not q.get(field):
            result.error(qid, f"missing {field}")

    paper_id = str(q.get("paper_id") or "")
    if paper_id.endswith(".pdf") or "/" in paper_id:
        result.error(qid, "paper_id must be the bare id, e.g. 2307.03172 (no .pdf)")

    answer = q.get("expected_answer") or ""
    if 0 < len(answer) < MIN_ANSWER_CHARS:
        result.warn(qid, f"expected_answer only {len(answer)} chars")
    if SCAFFOLDING.search(answer):
        result.error(qid, "expected_answer contains a pasted document heading")
    if "\\" in answer or "$" in answer:
        result.warn(qid, "expected_answer contains LaTeX; plain prose is required")
    if q.get("category") is not None:
        result.warn(qid, "in_scope record should not carry an OOS category")
    if q.get("reason") is not None:
        result.warn(qid, "in_scope record should not carry an OOS reason")

    evidence = q.get("evidence")
    if not isinstance(evidence, dict):
        result.error(qid, "missing evidence object {page, quote}")
        return
    if not isinstance(evidence.get("page"), int) or evidence["page"] < 1:
        result.error(qid, "evidence.page must be a positive integer")
    quote = evidence.get("quote") or ""
    if len(quote) < MIN_QUOTE_CHARS:
        result.error(qid, f"evidence.quote must be >= {MIN_QUOTE_CHARS} chars")
    if SCAFFOLDING.search(quote):
        result.error(qid, "evidence.quote contains a pasted document heading")
    # chunk_contains_quote is DERIVED, not authored: only this repo knows the
    # splitter. Accept it if present, never demand it, and flag disagreements.
    if "chunk_contains_quote" in evidence and not isinstance(
        evidence["chunk_contains_quote"], bool
    ):
        result.error(qid, "evidence.chunk_contains_quote must be true/false if present")


def check_out_of_scope(q, qid, result):
    if not q.get("reason"):
        result.error(qid, "missing reason")
    if q.get("category") not in OOS_CATEGORIES:
        result.error(qid, f"category must be one of {OOS_CATEGORIES}")
    if q.get("expected_answer") not in (None, ""):
        result.warn(qid, "OOS expected_answer should be null; put the rationale in reason")
    if q.get("evidence") is not None:
        result.warn(qid, "OOS record should not carry evidence")
    if q.get("category") in ("adjacent_topic", "unrelated") and q.get("paper_id"):
        result.warn(qid, "only hard_negative should pin a paper_id")


def locate_quote(paper_id, quote, pdf_dir, hint=None):
    """Page(s) whose text contains this quote. The quote is the ground truth;
    a labeller's page number is only a hint."""
    import fitz

    path = os.path.join(pdf_dir, f"{paper_id}.pdf")
    if not os.path.exists(path):
        return []
    doc = fitz.open(path)
    pages = [squash(page.get_text()) for page in doc]
    doc.close()
    target = squash(quote)
    return [index + 1 for index, text in enumerate(pages) if target in text]


def check_evidence(questions, pdf_dir, result, chunk_size):
    import fitz

    cache = {}

    def pages_of(paper_id):
        path = os.path.join(pdf_dir, f"{paper_id}.pdf")
        if not os.path.exists(path):
            return None
        if path not in cache:
            doc = fitz.open(path)
            cache[path] = [squash(page.get_text()) for page in doc]
            doc.close()
        return cache[path]

    spans_chunk = 0
    checked = 0

    for q in questions:
        if q.get("scope") != "in_scope":
            continue
        qid = q.get("id")
        evidence = q.get("evidence") or {}
        page, quote = evidence.get("page"), evidence.get("quote") or ""
        if not isinstance(page, int) or not quote:
            continue

        pages = pages_of(q.get("paper_id"))
        if pages is None:
            result.warn(qid, f"no PDF for {q.get('paper_id')}, quote unchecked")
            continue
        if not 1 <= page <= len(pages):
            result.error(qid, f"evidence.page {page} outside 1..{len(pages)}")
            continue

        checked += 1
        target = squash(quote)
        hits = [index + 1 for index, text in enumerate(pages) if target in text]
        if not hits:
            result.error(qid, f"quote not found on p{page} or any other page")
            continue
        if page not in hits:
            result.error(qid, f"quote is on p{hits} but evidence.page says {page}")
            continue
        if len(hits) > 1:
            result.warn(qid, f"quote repeats on pages {hits}; pick a unique span")

        holds = chunk_holds_quote(paper_id=q.get("paper_id"), page=page,
                                  quote=quote, chunk_size=chunk_size,
                                  pdf_dir=pdf_dir)
        if not holds:
            spans_chunk += 1
            result.warn(
                qid,
                f"quote straddles a {chunk_size}-char chunk boundary; "
                "retrieval must expand neighbours to see it whole",
            )
        claimed = evidence.get("chunk_contains_quote")
        if isinstance(claimed, bool) and claimed != holds:
            result.warn(
                qid,
                f"chunk_contains_quote={claimed} disagrees with this splitter "
                f"({holds}); the derived value wins",
            )

    return checked, spans_chunk


def chunk_holds_quote(paper_id, page, quote, chunk_size, pdf_dir=None):
    import fitz

    pdf_dir = pdf_dir or os.path.join("data", "papers")
    path = os.path.join(pdf_dir, f"{paper_id}.pdf")
    if not os.path.exists(path):
        return True
    doc = fitz.open(path)
    raw = doc[page - 1].get_text()
    doc.close()
    target = squash(quote)
    return any(target in squash(chunk) for chunk in split_text(raw, chunk_size))


def fix_pages(questions, pdf_dir, result):
    """Set evidence.page from where the quote actually lives.

    The quote is copied verbatim; the page is a guess. When a quote resolves to
    exactly one page that is the answer. Ambiguous quotes are left alone.
    """
    fixed = 0
    for q in questions:
        if q.get("scope") != "in_scope":
            continue
        evidence = q.get("evidence") or {}
        quote, claimed = evidence.get("quote"), evidence.get("page")
        if not quote or not isinstance(claimed, int):
            continue
        hits = locate_quote(q.get("paper_id"), quote, pdf_dir, claimed)
        if len(hits) == 1 and hits[0] != claimed:
            evidence["page"] = hits[0]
            fixed += 1
            print(f"  {q.get('id')}: page {claimed} -> {hits[0]} (from quote)")
        elif len(hits) > 1:
            result.warn(q.get("id"), f"quote appears on {hits}; page left as {claimed}")
    return fixed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="eval_questions.json")
    parser.add_argument("--pdf-dir", default=os.path.join("data", "papers"))
    parser.add_argument("--chunk-size", type=int, default=config.DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--fix-pages",
        action="store_true",
        help="rewrite evidence.page from the quote where the quote resolves to "
             "exactly one page (keeps a .bak alongside)",
    )
    args = parser.parse_args(argv)

    result = Result()
    if not os.path.exists(args.path):
        here = os.path.dirname(os.path.abspath(__file__))
        print(f"{args.path}: file not found (looked in {os.getcwd()})")
        print("  Save the labeller's JSON here first, e.g. "
              f"{os.path.join(here, 'pilot_evidence.json')}")
        print("  Then re-run. Nothing was validated.")
        return 2
    with open(args.path, encoding="utf-8") as handle:
        raw_original = handle.read()
    raw = raw_original

    # NotebookLM (and every chat UI) hands you a fenced block. Accept it
    # verbatim so nobody has to hand-strip the fence before validating.
    fenced = re.search(r"```(?:json)?\s*\n(.*?)```", raw, re.S)
    if fenced:
        raw = fenced.group(1)
        result.warn("<file>", "input was a fenced markdown block; fence stripped")

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        print(f"{args.path}: not valid JSON -> {error}")
        print("  If the model wrapped it in ``` fences, that is fine; a syntax")
        print("  error means the block itself is truncated or malformed.")
        return 1
    questions = check_structure(data, result)

    checked = spans = 0
    if questions and os.path.isdir(args.pdf_dir):
        checked, spans = check_evidence(questions, args.pdf_dir, result, args.chunk_size)
    elif questions:
        result.warn("<file>", f"no pdf dir at {args.pdf_dir}; evidence unchecked")

    if args.fix_pages and questions and os.path.isdir(args.pdf_dir):
        fixed = fix_pages(questions, args.pdf_dir, result)
        if fixed:
            import shutil
            shutil.copyfile(args.path, args.path + ".bak")
            with open(args.path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            print(f"  rewrote {fixed} page number(s); original saved as {args.path}.bak")
            result.errors = [e for e in result.errors if "evidence.page" not in e
                             and "quote is on" not in e]

    counts = Counter(q.get("scope") for q in questions)
    print(f"{args.path}: {len(questions)} questions {dict(counts)}")
    if checked:
        print(f"  queried {checked} quotes against PDFs; {spans} straddle a chunk boundary")
    print(f"  {len(result.errors)} errors, {len(result.warnings)} warnings")
    for line in result.errors[:40]:
        print("  ERR ", line)
    if len(result.errors) > 40:
        print(f"  ... +{len(result.errors) - 40} more errors")
    for line in result.warnings[:15]:
        print("  WARN", line)
    if len(result.warnings) > 15:
        print(f"  ... +{len(result.warnings) - 15} more warnings")
    return 1 if result.errors else 0


if __name__ == "__main__":
    sys.exit(main())
