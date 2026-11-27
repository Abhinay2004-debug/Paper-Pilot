"""Download the arXiv PDFs into data/papers/. Safe to re-run."""
import time
import requests
import config

config.DATA_DIR.mkdir(parents=True, exist_ok=True)

for arxiv_id, title in config.PAPERS.items():
    path = config.DATA_DIR / f"{arxiv_id}.pdf"
    if path.exists():
        print(f"Skip (already have) {path.name}")
        continue
    resp = requests.get(
        f"https://arxiv.org/pdf/{arxiv_id}",
        headers={"User-Agent": "student-rag-project"},
        timeout=60,
    )
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        print(f"WARNING: {arxiv_id} did not return a PDF, skipping")
        continue
    path.write_bytes(resp.content)
    print(f"Saved {path.name}  ({title})")
    time.sleep(3)  # arXiv asks for polite request spacing

print("Done. Open a few PDFs and check the titles match.")
