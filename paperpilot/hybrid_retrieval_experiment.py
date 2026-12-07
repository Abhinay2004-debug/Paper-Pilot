"""Offline test: does adding BM25 to the dense retriever recover the missed pages?

Dense results are read from a recorded run (`pilot_k8_r1_refixed.jsonl`), so this
needs no API key and no embeddings. BM25 is computed here over the same
1200/200 chunks the ingest uses, so the two retrievers see the same corpus.

The question it answers: dense retrieval finds the right PAPER but misses the
PAGE. Keyword search is strongest exactly where embeddings are weakest (tables,
figures, rare tokens), so a union of the two should recover some misses.
"""
import argparse
import json
import math
import re
import unicodedata
from collections import Counter

QUOTES = "\u2018\u2019\u201c\u201d"
STOP = set("a an the and or of in on at to for from by with as is are was were be "
           "been it its this that these those which who what how why does do did "
           "can could would should not no".split())


def fold(text):
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    for a, b in zip(QUOTES, "''\"\""):
        text = text.replace(a, b)
    text = text.translate({0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-",
                           0x2014: "-", 0x2212: "-"})
    return re.sub(r"\s+", " ", text)


def key(text):
    return re.sub(r"[^a-z0-9]", "", fold(text).lower())


def toks(text):
    return [w for w in re.findall(r"[a-z0-9]+", fold(text).lower())
            if w not in STOP and len(w) > 2]


def build_chunks(paper_ids, pdf_dir, size=1200, overlap=200):
    import fitz
    chunks = []
    for pid in paper_ids:
        doc = fitz.open(f"{pdf_dir}/{pid}.pdf")
        pages = [re.sub(r"\s+", " ", fold(p.get_text())) for p in doc]
        doc.close()
        joined = " ".join(pages)
        bounds, off = [], 0
        for number, text in enumerate(pages, 1):
            bounds.append((off, off + len(text), number))
            off += len(text) + 1
        step = size - overlap
        for start in range(0, max(1, len(joined) - size + 1), step):
            end = start + size
            hit_pages = {n for (a, b, n) in bounds if a < end and b > start}
            chunks.append({"paper_id": pid, "text": joined[start:end],
                           "pages": hit_pages})
    return chunks


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(1, self.N)
        self.df = Counter()
        for d in docs:
            self.df.update(set(d))

    def search(self, query_tokens, top=8):
        scores = [0.0] * self.N
        for term in query_tokens:
            n = self.df.get(term, 0)
            if not n:
                continue
            idf = math.log(1 + (self.N - n + 0.5) / (n + 0.5))
            for i, doc in enumerate(self.docs):
                tf = doc.count(term)
                if tf:
                    scores[i] += (idf * tf * (self.k1 + 1) /
                                  (tf + self.k1 * (1 - self.b +
                                                   self.b * len(doc) / self.avgdl)))
        order = sorted(range(self.N), key=lambda i: -scores[i])[:top]
        return [(i, scores[i]) for i in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="pilot_k8_r1_refixed.jsonl")
    parser.add_argument("--evidence", default="pilot_evidence.json")
    parser.add_argument("--questions", default="eval_questions.json")
    parser.add_argument("--pdf-dir", default="data/papers")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    evidence = {q["id"]: q for q in
                json.load(open(args.evidence, encoding="utf-8"))["questions"]}
    questions = {q["id"]: q for q in
                 json.load(open(args.questions, encoding="utf-8"))["questions"]}
    run = {r["id"]: r for r in
           (json.loads(line) for line in open(args.run, encoding="utf-8") if line.strip())
           if r.get("record_type") == "question" and r.get("scope") == "in_scope"}

    chunks = build_chunks(sorted({q["paper_id"] for q in evidence.values()}),
                          args.pdf_dir)
    bm25 = BM25([toks(c["text"]) for c in chunks])

    rows, d_hit, b_hit, u_hit = [], 0, 0, 0
    for qid in sorted(evidence):
        pid = evidence[qid]["paper_id"]
        want = evidence[qid]["evidence"]["page"]

        dense = [(h.get("paper_id"), h.get("page"))
                 for h in (run.get(qid, {}).get("hits") or [])][:args.k]
        d = (pid, want) in dense

        order = bm25.search(toks(questions[qid]["question"]), top=args.k)
        b = any(chunks[i]["paper_id"] == pid and want in chunks[i]["pages"]
                for i, _ in order)

        union = set(dense) | {(chunks[i]["paper_id"], p)
                              for i, _ in order for p in chunks[i]["pages"]}
        u = (pid, want) in union

        d_hit += d
        b_hit += b
        u_hit += u
        rows.append({"id": qid, "dense": d, "bm25": b, "union": u,
                     "dense_pages": [p for _, p in dense],
                     "bm25_pages": [sorted(chunks[i]["pages"])[0]
                                    for i, _ in order]})

    n = len(evidence)
    print(f"{'q':6s} {'dense':>6s} {'BM25':>6s} {'union':>6s}")
    for r in rows:
        print(f"{r['id']:6s} {'hit' if r['dense'] else 'MISS':>6s} "
              f"{'hit' if r['bm25'] else 'MISS':>6s} "
              f"{'hit' if r['union'] else 'MISS':>6s}")
    print(f"\npage recall@{args.k}: dense {d_hit}/{n} = {d_hit/n:.3f}")
    print(f"page recall@{args.k}: BM25  {b_hit}/{n} = {b_hit/n:.3f}")
    print(f"page recall@{args.k}: union {u_hit}/{n} = {u_hit/n:.3f}")
    recovered = [r["id"] for r in rows if not r["dense"] and r["union"]]
    still = [r["id"] for r in rows if not r["union"]]
    print(f"\nrecovered by the union : {recovered}")
    print(f"still missed          : {still}")

    if args.json:
        json.dump({"dense": d_hit, "bm25": b_hit, "union": u_hit, "n": n,
                   "recovered": recovered, "still_missed": still, "rows": rows},
                  open(args.json, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
