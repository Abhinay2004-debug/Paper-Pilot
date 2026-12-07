"""One command that prints every measurement this project relies on.

Reads recorded run files (no API calls) and reports:

  * run provenance and completion
  * in-scope outcome: answered / refused, by id
  * out-of-scope abstention split into gate vs generator
  * gate margins against MAX_DISTANCE
  * page-level retrieval: P@k, R@k, MRR, nDCG under three relevance definitions
  * bootstrap confidence interval on page recall
  * which specific pages were missed

Usage:
    python final_report.py --runs pilot_k8_r1_refixed.jsonl
    python final_report.py --runs a.jsonl b.jsonl        # compare prompts
"""
import argparse
import json
import math
import random
import statistics

STOP = set("""a an the and or but if then than that this these those of in on at to
for from by with without into over under about as is are was were be been being it
its their there where when which who whom what how why does do did can could would
should may might must not no nor so such only also more most much many few both
each other some any all one two three using used use uses between within during
after before while because per via we our they them he she his her you your paper
authors propose present show report introduce describe method approach however thus
therefore moreover furthermore additionally specifically""".split())


def terms(text):
    import re
    return {w for w in re.findall(r"[a-zA-Z0-9]+", text.lower())
            if len(w) >= 4 and w not in STOP}


def load(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    run = next((r for r in rows if r.get("record_type") == "run"), None)
    qs = [r for r in rows if r.get("record_type") == "question"]
    return run, qs


def latest(questions):
    """Last attempt per id wins, so resumed runs report the final state."""
    out = {}
    for r in questions:
        out[r["id"]] = r
    return out


def hit_at(r, n):
    return (r.get("hits") or [])[:n]


def relevant(kind, r, evidence, questions):
    """Score hits under one of three relevance rules.

    `evidence` (pilot_evidence.json) only covers the hand-verified questions and
    is required for the page rule. The paper and lenient rules do not need it -
    they take the question's own paper_id and expected answer from the dataset,
    so they can be computed for all 120.
    """
    import re
    ev = evidence.get(r["id"])
    meta = questions.get(r["id"], {})
    target_paper = meta.get("paper_id") or (ev or {}).get("paper_id")
    target_page = ((ev or {}).get("evidence") or {}).get("page")
    target_answer = meta.get("expected_answer") or (ev or {}).get("expected_answer") or ""
    answer_terms = terms(target_answer)

    rels = []
    for h in r.get("hits") or []:
        same_paper = bool(target_paper) and h.get("paper_id") == target_paper
        if kind == "page":
            ok = (target_page is not None and same_paper
                  and h.get("page") == target_page)
        elif kind == "paper":
            ok = same_paper
        else:  # lenient: the rule evaluate.py shipped
            if not same_paper:
                ok = False
            else:
                got = set(re.findall(r"[a-zA-Z0-9]+",
                                     (h.get("text") or "").lower()))
                ok = len(answer_terms & got) >= 2
        rels.append(1 if ok else 0)
    return rels


def metrics(rels_by_q, k):
    n = len(rels_by_q)
    if not n:
        return {}
    p = sum(sum(r[:k]) / k for r in rels_by_q) / n
    rec = sum(1.0 if any(r[:k]) else 0.0 for r in rels_by_q) / n
    mrr = sum(next((1 / i for i, x in enumerate(r, 1) if x), 0.0) for r in rels_by_q) / n
    nd = []
    for r in rels_by_q:
        dcg = sum(x / math.log2(i + 2) for i, x in enumerate(r[:k]))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(sum(r), k)))
        nd.append(dcg / ideal if ideal else 0.0)
    return {"P": p, "R": rec, "MRR": mrr, "nDCG": sum(nd) / n}


def bootstrap_ci(flags, rounds=4000, seed=7):
    rnd = random.Random(seed)
    n = len(flags)
    means = sorted(
        sum(rnd.choice(flags) for _ in range(n)) / n for _ in range(rounds)
    )
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def report(path, evidence, questions):
    run, qs = load(path)
    qmap = latest(qs)
    ins = [r for r in qmap.values() if r.get("scope") == "in_scope"]
    oos = [r for r in qmap.values() if r.get("scope") == "out_of_scope"]

    print("=" * 74)
    print(f"RUN  {path}")
    if run:
        rc = run.get("run_config") or {}

        def g(key, default="?"):
            return rc.get(key, default)

        print(f"  id       {str(run.get('run_id', '?'))[:16]}")
        print(f"  created  {str(run.get('created_at', ''))[:19]}")
        print(f"  config   k={g('k')} radius={g('neighbour_radius')} "
              f"chunk={g('chunk_size')} max_distance={g('max_distance')}")
        if g("prompt_version"):
            print(f"  prompt   {g('prompt_version')}")
        if g("mode"):
            print(f"  mode     {g('mode')}")
        if g("dataset_sha256"):
            print(f"  hashes   dataset={g('dataset_sha256')[:12]} "
                  f"source={str(g('runtime_source_sha256'))[:12]}")
    print(f"  records  {len(qmap)} questions "
          f"({len(ins)} in-scope, {len(oos)} out-of-scope), "
          f"{sum(1 for r in qmap.values() if r.get('status') == 'error')} errors")

    # ---- in-scope outcome (generation fields absent in a retrieval-only sweep)
    generated = [r for r in ins if "exact_refusal" in r]
    if generated:
        refused = sorted(r["id"] for r in generated if r.get("exact_refusal"))
        print(f"\n  IN-SCOPE  answered {len(generated) - len(refused)}/{len(generated)}"
              f"   refused {len(refused)}: {refused or 'none'}")
    else:
        print(f"\n  IN-SCOPE  {len(ins)} questions, retrieval only "
              f"(no generation fields - abstention not measured here)")

    # ---- out-of-scope abstention
    if oos and any("exact_refusal" in r for r in oos):
        gate = [r["id"] for r in oos if r.get("gate_refused")]
        gen = [r["id"] for r in oos
               if not r.get("gate_refused") and r.get("exact_refusal")]
        none = [r["id"] for r in oos
                if not r.get("gate_refused") and not r.get("exact_refusal")]
        print(f"  OOS       gate {len(gate)} {gate}")
        print(f"            generator {len(gen)}")
        print(f"            NOT refused {len(none)} {none or ''}")
        dists = []
        for r in oos:
            d = [h["distance"] for h in (r.get("hits") or [])
                 if h.get("distance") is not None]
            if d:
                dists.append((min(d), r["id"]))
        if dists:
            dists.sort()
            print(f"            gate margins: closest below cut {max(d for d, _ in dists if d <= 0.62):.4f}"
                  if any(d <= 0.62 for d, _ in dists) else "            gate margins: none")

    # ---- retrieval, three definitions
    print("\n  PAGE-LEVEL RETRIEVAL (same run, three relevance rules)")
    print(f"    {'rule':<34s} {'P@4':>7s} {'R@4':>7s} {'MRR':>7s} {'nDCG@4':>8s}")
    for kind, label in (("lenient", "right paper + 2 shared words"),
                        ("paper", "right paper only"),
                        ("page", "right paper AND evidence page")):
        # The page rule can only be scored where a page label exists. Averaging
        # it over unlabelled questions silently divides by 120 instead of 12.
        pool = [r for r in ins if r["id"] in evidence] if kind == "page" else ins
        rels = [relevant(kind, r, evidence, questions) for r in pool]
        m = metrics(rels, 4)
        if m:
            print(f"    {label:<34s} {m['P']:>7.3f} {m['R']:>7.3f} "
                  f"{m['MRR']:>7.3f} {m['nDCG']:>8.3f}")

    labelled = [r for r in ins if r["id"] in evidence]
    print(f"\n  page labels available: {len(labelled)}/{len(ins)} in-scope questions"
          f"{'  <- page metrics limited to these' if len(labelled) < len(ins) else ''}")
    page_rels = [relevant("page", r, evidence, questions) for r in labelled]
    flags = [1.0 if any(r[:4]) else 0.0 for r in page_rels]
    if flags:
        lo, hi = bootstrap_ci(flags)
        print(f"\n    page recall@4 = {sum(flags):.0f}/{len(flags)} = "
              f"{sum(flags)/len(flags):.3f}   95% CI {lo:.0%}-{hi:.0%}  (n={len(flags)})")

    missed = [r["id"] for r, rel in zip(labelled, page_rels) if not any(rel[:4])]
    if missed:
        print(f"    pages missed at @4: {missed}")
    missed8 = [r["id"] for r, rel in zip(labelled, page_rels) if not any(rel)]
    print(f"    pages missed at @8: {missed8}")

    # ---- gate behaviour over the whole set (no labels needed)
    allq = [r for r in qmap.values() if r.get("hits")]
    scored = []
    for r in allq:
        d = [h["distance"] for h in (r.get("hits") or [])
             if h.get("distance") is not None]
        if d:
            scored.append((r["scope"], min(d), r["id"]))
    if scored:
        cut = 0.62
        print(f"\n  DISTANCE GATE  (threshold {cut})")
        print(f"    {'scope':<12s} {'n':>4s} {'below cut':>10s} {'above cut':>10s} {'median d1':>10s}")
        for scope in ("in_scope", "out_of_scope"):
            grp = [(d, i) for (s_, d, i) in scored if s_ == scope]
            if not grp:
                continue
            below = sum(1 for d, _ in grp if d <= cut)
            med = statistics.median(d for d, _ in grp)
            print(f"    {scope:<12s} {len(grp):>4d} {below:>10d} {len(grp) - below:>10d} {med:>10.3f}")
        print(f"    {'cut':>12s} " + " ".join(f"{t:>6.2f}" for t in
              (0.35, 0.40, 0.45, 0.50, 0.55, 0.62)))
        thresholds = (0.35, 0.40, 0.45, 0.50, 0.55, 0.62)
        errors = []
        for t in thresholds:
            err = sum(1 for s_, d, _ in scored
                      if (s_ == "in_scope") != (d <= t))
            errors.append(err)
        print(f"    {'errors out of n':>12s} " + " ".join(f"{e:>6d}" for e in errors))
        print("    (errors = in-scope refused + out-of-scope answered)")

    # ---- latency
    lat = [r.get("elapsed_seconds") or 0 for r in qmap.values()]
    if any(lat):
        print(f"\n  LATENCY   total {sum(lat):.1f}s   median {statistics.median(lat):.1f}s"
              f"   max {max(lat):.1f}s")
    return qmap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--evidence", default="pilot_evidence.json")
    ap.add_argument("--questions", default="eval_questions.json")
    args = ap.parse_args()

    evidence = {q["id"]: q
                for q in json.load(open(args.evidence, encoding="utf-8"))["questions"]}

    questions = {q["id"]: q for q in
                 json.load(open(args.questions, encoding="utf-8"))["questions"]}

    maps = {}
    for path in args.runs:
        maps[path] = report(path, evidence, questions)

    if len(maps) > 1:
        print("\n" + "=" * 74)
        print("COMPARISON")
        k1, k2 = list(maps)
        a = {r["id"]: r for r in maps[k1].values() if r.get("scope") == "in_scope"}
        b = {r["id"]: r for r in maps[k2].values() if r.get("scope") == "in_scope"}
        print(f"  in-scope refusals {len([x for x in a.values() if x.get('exact_refusal')])}"
              f" -> {len([x for x in b.values() if x.get('exact_refusal')])}")
        for qid in sorted(set(a) & set(b)):
            ra, rb = bool(a[qid].get("exact_refusal")), bool(b[qid].get("exact_refusal"))
            if ra != rb:
                print(f"    {qid}: {'refused' if ra else 'answered'} -> "
                      f"{'refused' if rb else 'answered'}")
        oa = len([x for x in maps[k1].values() if x.get("scope") == "out_of_scope"
                  and x.get("exact_refusal")])
        ob = len([x for x in maps[k2].values() if x.get("scope") == "out_of_scope"
                  and x.get("exact_refusal")])
        print(f"  out-of-scope refusals {oa} -> {ob}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
