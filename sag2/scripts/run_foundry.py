"""Run the MuSiQue four-stage experiment with Microsoft Decision 1.1."""
import argparse
import asyncio
import json
import os
import shutil
import subprocess
import time
from statistics import mean
from uuid import UUID
from pathlib import Path

import aiohttp
from run_sag2_benchmark import (
    CorpusIndex, JevClient, corpus_fingerprint, load_dataset, recall_metrics,
    search_sag2, unique_documents,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
RUN = ROOT / "output" / "foundry-full"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def report(rows, docs):
    results = []
    for i, row in enumerate(rows):
        r = json.loads((RUN / f"q{i}.json").read_text(encoding="utf8"))
        assert r["id"] == row["id"]
        gold = set(row["gold_docs"])
        original = set(r["trace"][0]["candidate_ids"])
        previous = set()
        for stage in r["stages"].values():
            found = {k for k in stage["top10"] if docs[k]["full_doc"] in gold}
            assert len(found) / len(gold) == stage["recall"]
            assert (len(found) == len(gold)) == stage["ae"]
            stage["outside"] = len(found - original)
            stage["lost"] = len(previous - found)
            previous = found
        results.append(dict(index=i, id=r["id"], hops=len(gold), stages=r["stages"]))
    assert len({r["id"] for r in results}) == len(results) == 1000
    summary = {}
    for group in ("all", 2, 3, 4):
        selected = [r for r in results if group == "all" or r["hops"] == group]
        stats = {"n": len(selected)}
        for name in ("bm25", "h0", "h1", "h2"):
            stages = [r["stages"][name] for r in selected]
            stats[name] = {
                **{k: mean(s[k] for s in stages) for k in ("recall", "ae", "ms")},
                **{k: sum(s[k] for s in stages) for k in
                   ("judgments", "tokens", "requests", "usd", "outside", "lost")},
                "questions_outside": sum(s["outside"] > 0 for s in stages),
            }
        summary[group] = stats
    save(RUN / "results.json", results)
    save(RUN / "summary.json", summary)
    print(json.dumps(summary["all"]), flush=True)


class Pilot(JevClient):
    expires = 0

    def __init__(self, session, resource, deployment, subscription):
        if not resource.isascii() or not resource.replace("-", "").isalnum():
            raise ValueError("Expected a Foundry resource name, not a URL")
        endpoint = f"https://{resource}.services.ai.azure.com/providers/microsoft/v1"
        super().__init__(session, endpoint, deployment, "")
        self.subscription = str(UUID(subscription))
        self.cli = shutil.which("az")
        if not self.cli:
            raise RuntimeError("Azure CLI is required")

    async def request(self, payload):
        if time.time() + 300 >= self.expires:
            result = subprocess.check_output([
                self.cli, "account", "get-access-token", "--subscription", self.subscription,
                "--resource", "https://cognitiveservices.azure.com", "--output", "json",
            ])
            auth = json.loads(result)
            self.api_key = auth["accessToken"]
            self.expires = int(auth["expires_on"])
        response = await super().request(payload)
        if response["model"].lower() != "microsoft-decision-1.1":
            raise ValueError("Unexpected scoring model")
        return response

    async def score(self, *args, **kwargs):
        scored, usage = await super().score(*args, **kwargs)
        self.times.append(time.perf_counter() - self.started)
        if not usage["input_tokens"] or not usage["output_tokens"]:
            raise ValueError("Missing token accounting")
        return scored, usage


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run all 1,000 questions (billable)")
    args = parser.parse_args()
    RUN.mkdir(exist_ok=True)
    corpus, rows, _ = load_dataset("musique", DATA)
    index = CorpusIndex(ROOT / ".cache" / "sag2" / "musique.sqlite", corpus, corpus_fingerprint(DATA / "musique_corpus.json"))
    docs = {r["id"]: dict(r) for r in index.db.execute("SELECT id,document_id,title,full_doc FROM chunks")}
    baseline = []
    for row in rows:
        start = time.perf_counter()
        hits = index.retrieve(index.match_query(row["question"]), set(), 100)
        elapsed = (time.perf_counter() - start) * 1000
        texts = [h["full_doc"] for h in unique_documents(hits, 100)]
        baseline.append(dict(id=row["id"], ms=elapsed, **recall_metrics(row["gold_docs"], texts, [10, 100])))
    save(RUN / "baseline.json", baseline)
    print("BM25 R@10:", mean(x["Recall@10"] for x in baseline))
    if not args.full:
        index.close()
        return
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as session:
        client = Pilot(session, os.environ["FOUNDRY_RESOURCE"], os.environ["FOUNDRY_DEPLOYMENT"], os.environ["AZURE_SUBSCRIPTION_ID"])
        for i in range(len(rows)):
            path = RUN / f"q{i}.json"
            if path.exists():
                assert json.loads(path.read_text(encoding="utf8"))["id"] == rows[i]["id"]
                continue
            row = rows[i]
            gold = set(row["gold_docs"])
            client.times = []
            client.started = time.perf_counter()
            for attempt in range(4):
                try:
                    result = await search_sag2(index, client, row["question"])
                    break
                except aiohttp.ClientResponseError as exc:
                    if exc.status not in (401, 429, 500, 502, 503, 504) or attempt == 3:
                        raise
                    print("Retry question", i, "HTTP", exc.status, flush=True)
                    if exc.status == 401:
                        client.expires = 0
                    await asyncio.sleep(65)
                    client.times = []
                    client.started = time.perf_counter()
            trace = result["trace"]
            scores = [s for s in trace if s["stage"] == "jev"]
            stages = {}
            tokens = judgments = requests = 0
            for j, step in enumerate([trace[0], *scores]):
                if j:
                    ids = [x["id"] for x in step["scores"]]
                    judgments += step["count"]
                    requests += len(step["batches"])
                    tokens += sum(b["input_tokens"] + b["output_tokens"] for b in step["batches"])
                else:
                    ids = step["candidate_ids"]
                hits = unique_documents([docs[k] for k in ids], 10)
                texts = [x["full_doc"] for x in hits]
                stages[f"h{j-1}" if j else "bm25"] = dict(
                    recall=recall_metrics(list(gold), texts, [10])["Recall@10"],
                    ae=int(gold <= set(texts)), judgments=judgments, tokens=tokens,
                    requests=requests, top10=[x["id"] for x in hits], usd=tokens*0.042/1e6,
                    ms=client.times[j-1]*1000 if j else baseline[i]["ms"],
                )
            assert len(stages) == 4
            assert stages["bm25"]["recall"] == baseline[i]["Recall@10"]
            assert set(stages["h2"]["top10"]) == {c["id"] for c in result["candidates"][:10]}
            assert judgments == result["jev_usage"]["judgments"]
            stages["h2"]["ms"] = result["elapsed_ms"]
            info = dict(id=row["id"], question=row["question"], stages=stages, trace=trace,
                        gold=[d for d in docs.values() if d["full_doc"] in gold])
            save(path, info)
            if i % 50 == 0:
                print(i, [s["recall"] for s in stages.values()], tokens, flush=True)
            if i < len(rows) - 1:
                await asyncio.sleep(max(0, tokens / 29000 - (time.perf_counter() - client.started)))
    index.close()
    report(rows, docs)


if __name__ == "__main__":
    asyncio.run(main())
