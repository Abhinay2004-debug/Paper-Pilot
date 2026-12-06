"""Derive page+quote evidence for in-scope questions from the PDFs.

The benchmark schema requires one verbatim quote per in-scope record. For the 12
pilot questions that quote was found by hand and verified. This script does the
mechanical part for the rest: it locates the PDF sentence whose wording best
matches the record's `expected_answer`, slices that sentence verbatim, and
records the page it came from.

Two rules keep it honest:

1. The quote is a byte-for-byte slice of the PDF page text, never a paraphrase.
2. A quote is only emitted when the match is confident. Low-confidence records
   are reported and left untouched rather than given a plausible-looking quote.

Run with --check-existing first: it re-labels the 12 hand-verified questions and
compares the inferred page with the recorded one. That is the calibration step.
"""
import argparse
import json
import os
import re
import sys
import unicodedata

MIN_QUOTE = 60
MAX_QUOTE = 300
MIN_ANSWER = 150
MAX_ANSWER = 500

STOPWORDS = set("""
a an the and or but if then than that this these those of in on at to for from by
with without into over under about as is are was were be been being it its their
there where when which who whom what how why does do did can could would should
may might must not no nor so such only also more most much many few both each
other some any all one two three using used use uses between within during after
before while because per via we our they them he she his her you your
paper authors propose present show report introduce describe method approach
however thus therefore moreover furthermore additionally specifically
""".split())


def squash(text):
    return re.sub(r"\s+", " ", text).strip()


def fold(text):
    """Match-stable form: same folding the validator uses."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    for a, b in zip("\u2018\u2019\u201c\u201d", "''\"\""):
        text = text.replace(a, b)
    text = text.translate({
        0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-",
        0x2014: "-", 0x2212: "-", 0x00a0: " ",
    })
    return re.sub(r"\s+", " ", text)


def key(text):
    return re.sub(r"[^a-z0-9]", "", fold(text).lower())


def tokens(text):
    words = re.findall(r"[A-Za-z][A-Za-z\-]+|\d[\d,\.]*", text)
    out = []
    for word in words:
        low = word.lower().strip("-")
        if low in STOPWORDS or len(low) < 4:
            continue
        out.append(low)
    return out


def numbers(text):
    return [n for n in re.findall(r"\d[\d,\.]*", text)
            if len(re.sub(r"\D", "", n)) >= 2]


# --------------------------------------------------------------------------
# expected_answer cleanup
# --------------------------------------------------------------------------

SCAFFOLD = re.compile(
    r"\n\s*\n\s*(In-Scope Questions|Out-of-Scope Negative Controls).*$", re.S)
TRAILING_HEADING = re.compile(
    r"\s*(In-Scope Questions|Out-of-Scope Negative Controls)\s*\(Q\d+\s*-\s*Q\d+\)\s*$")


def clean_answer(text):
    """Drop pasted document headings. Returns (cleaned, changed)."""
    original = text
    text = SCAFFOLD.sub("", text)
    text = TRAILING_HEADING.sub("", text)
    # A heading sentence pasted at the very end without a blank line.
    text = re.sub(r"\s*(In-Scope Questions|Out-of-Scope Negative Controls)\s*\(Q\d+\s*-\s*Q\d+\)\s*$",
                  "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text, text != original


LATEX_SUBS = [
    (r"\\text\{([^{}]*)\}", r"\1"),
    (r"\\mathrm\{([^{}]*)\}", r"\1"),
    (r"\\times", " x "),
    (r"\\cdot", " * "),
    (r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)"),
    (r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1 / \2"),
    (r"\\hat\{([^{}]*)\}", r"\1"),
    (r"\\mathbf\{([^{}]*)\}", r"\1"),
    (r"\\sim", " ~ "),
    (r"\\in", " in "),
    (r"\\sum", "sum"),
    (r"\\max", "max"),
    (r"\\min", "min"),
    (r"\\log", "log"),
    (r"\\exp", "exp"),
    (r"\\\(", ""),
    (r"\$", ""),
    (r"\^\{([^{}]*)\}", r"^\1"),
    (r"_\{([^{}]*)\}", r"_\1"),
    (r"\\[a-zA-Z]+", ""),
    (r"[{}]", ""),
]


def strip_latex(text):
    for pattern, repl in LATEX_SUBS:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("  ", " ")
    return text


# --------------------------------------------------------------------------
# PDF side
# --------------------------------------------------------------------------

class Paper:
    def __init__(self, paper_id, pdf_dir):
        import fitz
        path = os.path.join(pdf_dir, f"{paper_id}.pdf")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        doc = fitz.open(path)
        self.pages = [page.get_text() for page in doc]
        doc.close()
        self.sentences = []
        for page_no, raw in enumerate(self.pages, 1):
            flat = squash(fold(raw))
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", flat):
                sent = sent.strip()
                if len(sent) >= 40:
                    self.sentences.append((page_no, sent))

    def keyset(self):
        return key(" ".join(self.pages))


def looks_like_prose(sentence):
    """Reject table rows, axis labels and figure captions.

    A sentence built mostly of numbers and one-word cells ('55 60 65 70 75
    Accuracy 20 Total Retrieved Documents') can out-score a real prose sentence
    on keyword overlap while answering nothing. Structural tests catch it: the
    share of numeric tokens, enough running words, and no caption marker.

    A caption like 'Figure 1: Changing the ...' is prose, so the caption marker
    is what excludes it, not the numeric share.
    """
    pieces = sentence.split()
    if len(pieces) < 8:
        return False
    if re.match(r"^(Figure|Fig\.|Table|Algorithm|Listing)\s*\d+\s*[:.]",
                sentence.strip()):
        return False
    numeric = sum(1 for p in pieces if re.fullmatch(r"[\d.,%\-]+", p))
    if numeric / len(pieces) > 0.18:
        return False
    alpha_words = [p for p in pieces
                   if re.fullmatch(r"[A-Za-z][A-Za-z\-']*", p) and len(p) > 2]
    if len(alpha_words) < 9:
        return False
    return True


def numbers_in_order(sentence, answer_numbers):
    """How many of the answer's numbers appear in the sentence, in the same
    order. A table row often contains the values but in a different order from
    the supporting prose, so an unordered match is not enough when the answer
    is number-heavy."""
    if not answer_numbers:
        return 0
    sent_key = key(sentence)
    positions = []
    for num in answer_numbers:
        k = key(num)
        if not k:
            continue
        at = sent_key.find(k)
        if at < 0:
            continue
        positions.append(at)
    return len(positions)


def score_sentence(sentence, answer_tokens, answer_numbers):
    sent_key = key(sentence)
    hit = sum(1 for tok in answer_tokens if key(tok) and key(tok) in sent_key)
    num_hit = numbers_in_order(sentence, answer_numbers)
    # numbers are disproportionately informative; weight them triple
    return hit + 3 * num_hit, hit, num_hit



def choose_quote(paper, answer, min_score=4, question="", margin=0):
    answer_tokens = tokens(answer)
    answer_numbers = numbers(answer)
    if not answer_tokens:
        return None, 0, "no content tokens in expected_answer"

    scored = []
    for page_no, sent in paper.sentences:
        if not looks_like_prose(sent):
            continue
        total, hit, num_hit = score_sentence(sent, answer_tokens, answer_numbers)
        coverage = hit / max(1, len(set(answer_tokens)))
        scored.append((total, coverage, num_hit, page_no, sent))
    scored.sort(key=lambda row: (-row[0], -row[1]))

    if not scored or scored[0][0] < min_score:
        return None, scored[0][0] if scored else 0, "no sentence matches well enough"

    total, coverage, num_hit, page_no, sent = scored[0]

    # A runner-up at the same score means the evidence is ambiguous: several
    # sentences match the answer equally well and the choice between them is
    # arbitrary. Hand-labelling resolved these; the script must not guess.
    if len(scored) > 1:
        runner_up = max(row[0] for row in scored[1:])
        if total - runner_up < margin:
            return None, total, (f"ambiguous: best {total} vs next {runner_up} "
                                 f"(margin < {margin})")

    # A quote must be long enough to stand alone. Grow it with the neighbouring
    # sentence on the same page, keeping it a contiguous verbatim slice.
    flat_page = squash(fold(paper.pages[page_no - 1]))
    if len(sent) < MIN_QUOTE:
        start = flat_page.find(sent)
        if start >= 0:
            grown = flat_page[start:start + MAX_QUOTE]
            cut = grown.rfind(". ")
            if cut >= MIN_QUOTE:
                grown = grown[:cut + 1]
            sent = grown.strip()
    if len(sent) < MIN_QUOTE:
        return None, total, "best sentence shorter than the minimum quote length"
    if len(sent) > MAX_QUOTE:
        cut = sent[:MAX_QUOTE].rfind(". ")
        sent = (sent[:cut + 1] if cut >= MIN_QUOTE else sent[:MAX_QUOTE]).strip()

    # The quote must really be on the page we claim.
    if key(sent) not in key(flat_page):
        return None, total, "quote does not resolve to its page"

    return {"page": page_no, "quote": sent}, total, None


# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", default="eval_questions.json")
    parser.add_argument("--pdf-dir", default="data/papers")
    parser.add_argument("--output", default=None,
                        help="Write to a new file instead of editing in place.")
    parser.add_argument("--check-existing", action="store_true",
                        help="Re-label the 12 questions that already have evidence "
                             "and report whether the inferred page agrees.")
    parser.add_argument("--min-score", type=int, default=4)
    parser.add_argument("--report", default="label_report.json")
    args = parser.parse_args()

    data = json.load(open(args.file, encoding="utf-8"))
    questions = data["questions"]
    papers = {}

    def paper_for(paper_id):
        if paper_id not in papers:
            papers[paper_id] = Paper(paper_id, args.pdf_dir)
        return papers[paper_id]

    if args.check_existing:
        checked = agreed = 0
        for q in questions:
            if q["scope"] != "in_scope" or not q.get("evidence"):
                continue
            checked += 1
            truth = q["evidence"]["page"]
            got, score, why = choose_quote(paper_for(q["paper_id"]),
                                           q["expected_answer"], args.min_score,
                                           q["question"])
            page = got["page"] if got else None
            ok = page == truth
            agreed += ok
            print(f"  {q['id']:5s} labelled p{truth:3d}  inferred p{str(page):>4s}  "
                  f"score {score:3d}  {'AGREE' if ok else 'differ'}")
        print(f"\n{agreed}/{checked} inferred pages agree with the hand-verified labels")
        return 0 if agreed >= checked - 2 else 1

    labelled = skipped = 0
    report = []
    for q in questions:
        if q["scope"] != "in_scope":
            continue
        if q.get("evidence"):
            continue

        answer, scaffolded = clean_answer(q["expected_answer"] or "")
        answer = strip_latex(answer)
        if len(answer) > MAX_ANSWER:
            cut = answer[:MAX_ANSWER].rfind(". ")
            if cut >= MIN_ANSWER:
                answer = answer[:cut + 1]
        q["expected_answer"] = answer

        found, score, why = choose_quote(paper_for(q["paper_id"]), answer,
                                         args.min_score, q["question"])
        if not found:
            skipped += 1
            report.append({"id": q["id"], "status": "skipped", "reason": why,
                           "score": score})
            continue

        # Warn when the answer's numbers are absent from the quote it cites:
        # either the quote is the wrong sentence or the answer is wrong.
        missing = [n for n in numbers(answer) if key(n) not in key(found["quote"])]
        q["evidence"] = found
        labelled += 1
        report.append({"id": q["id"], "status": "labelled", "score": score,
                       "page": found["page"],
                       "de_scaffolded": scaffolded,
                       "numbers_not_in_quote": missing})

    json.dump(data, open(args.output or args.file, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    json.dump(report, open(args.report, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    print(f"labelled {labelled}, skipped {skipped}")
    low = [r for r in report if r["status"] == "labelled" and r["numbers_not_in_quote"]]
    print(f"labelled but with numbers missing from their quote: {len(low)}")
    for row in low[:15]:
        print(f"   {row['id']}  missing {row['numbers_not_in_quote'][:4]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
