"""Apply the picks made in verify_labels.html to eval_questions.json.

The page writes `label_picks.json`. Each pick is either a candidate sentence
(carrying its page and verbatim quote) or "none of these". This script copies
the chosen spans into the records and refuses to guess about the rest.

Anything picked is still checked: the quote must resolve to the page it claims,
because the page payload carries text from the PDF but a bad merge should not be
able to smuggle in a span that is not really there.
"""
import argparse
import json
import sys

from check_benchmark import locate_quote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("picks", nargs="?", default="label_picks.json")
    parser.add_argument("--file", default="eval_questions.json")
    parser.add_argument("--pdf-dir", default="data/papers")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    picks = json.load(open(args.picks, encoding="utf-8"))["picks"]
    data = json.load(open(args.file, encoding="utf-8"))
    by_id = {q["id"]: q for q in data["questions"]}

    applied = rejected = skipped = 0
    problems = []
    for qid, pick in picks.items():
        record = by_id.get(qid)
        if record is None:
            problems.append((qid, "no such question in the file"))
            continue
        if not pick.get("quote"):
            skipped += 1
            problems.append((qid, "picked 'none' — still unlabelled"))
            continue

        quote, page = pick["quote"], pick["page"]
        found = locate_quote(record["paper_id"], quote, args.pdf_dir, hint=page)
        if not found:
            rejected += 1
            problems.append((qid, "quote not found in the PDF at all"))
            continue
        if page not in found:
            rejected += 1
            problems.append((qid, f"quote is on page {found}, pick said {page}"))
            continue

        record["evidence"] = {"page": page, "quote": quote}
        applied += 1

    json.dump(data, open(args.output or args.file, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    print(f"applied {applied}, rejected {rejected}, picked-none {skipped}")
    for qid, why in problems[:20]:
        print(f"  {qid}: {why}")
    if len(problems) > 20:
        print(f"  ... {len(problems) - 20} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
