"""Freeze a local approximation of the paper's 4K CAsT component."""
import argparse
import hashlib
import json
from pathlib import Path

def records(p):
    with p.open("rb") as source:
        return [json.loads(line) for line in source]

def main():
    parser = argparse.ArgumentParser()
    for name in ("cast", "test-inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    normalize = lambda s: " ".join(s.casefold().split())
    test = json.loads(args.test_inputs.read_text())
    test_queries = {normalize(r["query"]) for r in test}
    test_texts = {normalize(r["snippet"]) for r in test}
    rows = []
    for year in ("2019", "2020"):
        gold = {r["id"]: r for r in records(args.cast/"evaluation-only"/f"CAsT-{year}-gold.jsonl")}
        inputs = records(args.cast/"GPT-input"/f"CAsT-{year}.jsonl")
        assert len(inputs) == len(gold) and {r["id"] for r in inputs} == gold.keys()
        inputs.sort(key=lambda r: hashlib.sha256(("cast4k-v1:"+r["id"]).encode()).digest())
        admitted = 0
        for r in inputs:
            if normalize(r["query"]) in test_queries or normalize(r["passage"]) in test_texts:
                continue
            g = gold[r["id"]]
            assert type(g["grade"]) is int and 0 <= g["grade"] <= 4
            rows.append(dict(id=r["id"],year=year,qid=g["qid"],docid=g["docid"],query=r["query"],passage=r["passage"],grade=g["grade"],label_source="CAsT human qrels"))
            admitted += 1
            if admitted == 2000:
                break
        assert admitted == 2000
    data = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and args.output.read_bytes() != data:
        raise ValueError("Existing version differs")
    tmp = args.output.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(args.output)
    print(len(rows),hashlib.sha256(data).hexdigest())
if __name__ == "__main__":
    main()
