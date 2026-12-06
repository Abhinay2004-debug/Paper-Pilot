"""Turn label verification into a pick-from-five job instead of a reading job.

Reading a paper to check whether an answer is right is hard and slow. Choosing
which of five sentences states the answer is easy, and it produces the same
information: the page and the verbatim span.

This script emits a single self-contained HTML page. Open it in a browser, pick
one sentence per question, export the JSON, and the picks become evidence
blocks that `check_benchmark.py` can verify.

Candidates come from `label_eval_questions` scoring, which the calibration test
shows is unreliable at picking *the* winner (8/12). That is the point: ranking
is bad, but the correct sentence is usually inside the top five — for Q2 it is
third. Human judgement resolves what the scorer cannot.
"""
import argparse
import json
import os
import sys

from label_eval_questions import (Paper, clean_answer, key, looks_like_prose,
                                  numbers, score_sentence, strip_latex, tokens,
                                  MAX_QUOTE, MIN_QUOTE)

CANDIDATES = 5


def build_candidates(paper, answer, exclude=(), count=CANDIDATES):
    answer_tokens = tokens(answer)
    answer_numbers = numbers(answer)
    scored = []
    for page_no, sent in paper.sentences:
        if not looks_like_prose(sent):
            continue
        if len(sent) < MIN_QUOTE:
            continue
        total, hit, num_hit = score_sentence(sent, answer_tokens, answer_numbers)
        if total <= 0:
            continue
        scored.append((total, hit, page_no, sent))
    scored.sort(key=lambda row: (-row[0], -row[1]))

    picked, seen_keys = [], set(exclude)
    for total, hit, page_no, sent in scored:
        skey = key(sent)
        if skey in seen_keys:
            continue
        seen_keys.add(skey)
        quote = sent if len(sent) <= MAX_QUOTE else sent[:MAX_QUOTE].rsplit(" ", 1)[0]
        picked.append({"page": page_no, "quote": quote, "score": total})
        if len(picked) >= count:
            break
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", default="eval_questions.json")
    parser.add_argument("--pdf-dir", default="data/papers")
    parser.add_argument("--output", default="verify_labels.html")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    data = json.load(open(args.file, encoding="utf-8"))
    todo = [q for q in data["questions"]
            if q["scope"] == "in_scope" and not q.get("evidence")]
    if args.limit:
        todo = todo[:args.limit]

    papers, items = {}, []
    for q in todo:
        pid = q["paper_id"]
        if pid not in papers:
            papers[pid] = Paper(pid, args.pdf_dir)
        answer, _ = clean_answer(q.get("expected_answer") or "")
        answer = strip_latex(answer)
        cands = build_candidates(papers[pid], answer)
        if not cands:
            cands = [{"page": 0, "quote": "(no candidate sentence found)",
                      "score": 0}]
        items.append({
            "id": q["id"],
            "paper_id": pid,
            "paper_title": q.get("paper_title"),
            "question": q["question"],
            "answer": answer,
            "candidates": cands,
        })

    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA__", payload)
    open(args.output, "w", encoding="utf-8").write(html)
    print(f"wrote {args.output} with {len(items)} questions")
    return 0


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Paper-Pilot label check</title>
<style>
 :root { color-scheme: light dark; }
 body { font: 15px/1.55 system-ui, -apple-system, Segoe UI, sans-serif;
        margin: 0; padding: 0 0 6rem; background: #fbfbfa; color: #1d1d1f; }
 header { position: sticky; top: 0; z-index: 5; background: #fff;
          border-bottom: 1px solid #ddd; padding: .7rem 1.2rem;
          display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }
 header h1 { font-size: 15px; margin: 0; font-weight: 600; }
 .bar { flex: 1; height: 6px; background: #e6e6e6; border-radius: 3px; min-width: 120px; }
 .bar > i { display: block; height: 6px; background: #2f6f4f; border-radius: 3px; width: 0; }
 button { font: inherit; padding: .35rem .8rem; border-radius: 6px;
          border: 1px solid #bbb; background: #fff; cursor: pointer; }
 button.primary { background: #2f6f4f; border-color: #2f6f4f; color: #fff; }
 main { max-width: 62rem; margin: 1.5rem auto; padding: 0 1.2rem; }
 .card { background: #fff; border: 1px solid #e3e3e3; border-radius: 10px;
         padding: 1.1rem 1.3rem; margin-bottom: 1.1rem; }
 .card.done { border-color: #bcd9c9; background: #f6fbf8; }
 .meta { font-size: 12px; text-transform: uppercase; letter-spacing: .04em;
         color: #777; margin-bottom: .3rem; }
 .q { font-weight: 600; margin-bottom: .7rem; }
 .ans { background: #f2f4f8; border-left: 3px solid #8aa0c0;
        padding: .55rem .8rem; border-radius: 0 6px 6px 0; margin-bottom: .9rem;
        font-size: 14px; }
 .ans b { font-weight: 600; }
 .opt { display: flex; gap: .6rem; padding: .45rem .5rem; border-radius: 7px;
        cursor: pointer; align-items: flex-start; }
 .opt:hover { background: #f4f6f9; }
 .opt input { margin-top: .35rem; }
 .pg { font: 12px ui-monospace, monospace; color: #666; background: #eee;
       padding: .05rem .35rem; border-radius: 4px; white-space: nowrap; }
 .txt { flex: 1; }
 .hint { font-size: 12px; color: #888; margin-top: .5rem; }
 kbd { font: 12px ui-monospace, monospace; background:#eee; border-radius:4px;
       padding:.05rem .3rem; border:1px solid #ddd; }
</style>
</head>
<body>
<header>
  <h1>Label check</h1>
  <div class="bar"><i id="prog"></i></div>
  <span id="count" style="font-size:13px;color:#555"></span>
  <button onclick="exportPicks()" class="primary">Export picks</button>
  <button onclick="resetAll()">Reset</button>
</header>
<main id="root"></main>
<p class="hint" style="max-width:62rem;margin:0 auto 2rem;padding:0 1.2rem">
  For each question, click the sentence that states the answer. Keys <kbd>1</kbd>–<kbd>5</kbd>
  choose, <kbd>n</kbd> picks “none of these”. Progress saves in this browser automatically.
</p>

<script>
const ITEMS = __DATA__;
const STORE = "paperpilot_picks_v1";
let picks = JSON.parse(localStorage.getItem(STORE) || "{}");

function save() { localStorage.setItem(STORE, JSON.stringify(picks)); renderBar(); }

function renderBar() {
  const done = Object.keys(picks).length;
  document.getElementById("count").textContent = done + " / " + ITEMS.length + " done";
  document.getElementById("prog").style.width = (100 * done / Math.max(1, ITEMS.length)) + "%";
}

function pick(id, value) {
  picks[id] = value;
  save();
  const card = document.getElementById("card-" + id);
  if (card) { card.classList.add("done"); }
}

function render() {
  const root = document.getElementById("root");
  ITEMS.forEach((it) => {
    const card = document.createElement("section");
    card.className = "card" + (picks[it.id] ? " done" : "");
    card.id = "card-" + it.id;
    const head = document.createElement("div");
    head.innerHTML =
      '<div class="meta">' + it.id + " · " + it.paper_id + " · " +
      (it.paper_title || "") + '</div>' +
      '<div class="q">' + esc(it.question) + '</div>' +
      '<div class="ans"><b>Claimed answer:</b> ' + esc(it.answer) + '</div>';
    card.appendChild(head);

    it.candidates.forEach((c, i) => {
      const label = document.createElement("label");
      label.className = "opt";
      const checked = picks[it.id] && picks[it.id].quote === c.quote ? "checked" : "";
      label.innerHTML =
        '<input type="radio" name="' + it.id + '" ' + checked + '>' +
        '<span class="pg">p.' + c.page + '</span>' +
        '<span class="txt">' + esc(c.quote) + '</span>';
      label.querySelector("input").addEventListener("change", () => {
        pick(it.id, { page: c.page, quote: c.quote });
      });
      card.appendChild(label);
    });

    const none = document.createElement("label");
    none.className = "opt";
    const noneChecked = picks[it.id] && picks[it.id].quote === null ? "checked" : "";
    none.innerHTML = '<input type="radio" name="' + it.id + '" ' + noneChecked + '>' +
      '<span class="pg">—</span><span class="txt"><i>None of these sentences states the answer</i></span>';
    none.querySelector("input").addEventListener("change", () => {
      pick(it.id, { page: null, quote: null });
    });
    card.appendChild(none);

    card.addEventListener("keydown", (e) => {
      const n = parseInt(e.key, 10);
      if (n >= 1 && n <= it.candidates.length) {
        const c = it.candidates[n - 1];
        card.querySelectorAll("input")[n - 1].checked = true;
        pick(it.id, { page: c.page, quote: c.quote });
      } else if (e.key === "n") {
        const inputs = card.querySelectorAll("input");
        inputs[inputs.length - 1].checked = true;
        pick(it.id, { page: null, quote: null });
      }
    });
    card.tabIndex = 0;

    root.appendChild(card);
  });
  renderBar();
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function exportPicks() {
  const out = { generated_at: new Date().toISOString(), picks: picks };
  const blob = new Blob([JSON.stringify(out, null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "label_picks.json";
  a.click();
  URL.revokeObjectURL(a.href);
}

function resetAll() {
  if (!confirm("Clear all picks in this browser?")) return;
  picks = {}; save(); location.reload();
}

render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
