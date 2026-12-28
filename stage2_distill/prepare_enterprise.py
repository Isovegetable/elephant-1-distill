"""Prepare blind-test-disjoint enterprise SFT examples from frozen teacher labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def norm(text):
    return " ".join(text.casefold().split())

def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "test-inputs", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    docs = {r["id"]: r for r in load(a.source / "documents.jsonl")}
    queries = load(a.source / "query_candidates.jsonl")
    blind = json.loads(a.test_inputs.read_text())
    assert len(blind) == 1000 and len(docs) == 1500 and len(queries) == 4500
    assert not ({norm(d["url"]).rstrip("/") for d in docs.values()} & {norm(r["url"]).rstrip("/") for r in blind})
    assert not ({norm(r["query"]) for r in queries} & {norm(r["query"]) for r in blind})
    db = sqlite3.connect((a.source / "scores_a10.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    configs = [json.loads(c) for c, in db.execute("select config from run")]
    rubric = configs[0]["rubric"]
    for c in configs:
        assert c["rubric"] == rubric and c["model"] == configs[0]["model"]
        assert all(digest(a.source / name) == sha for name, sha in c["inputs"].items())
    scores = {(q,d): (rank,g) for q,d,rank,g in db.execute("select query_id,document_id,candidate_rank,grade from scores")}
    assert len(scores) == 22500
    # Keep all sibling queries and repeated normalized queries in the same split.
    parent = {d:d for d in docs}
    def root(d):
        while d != parent[d]:
            d = parent[d]
        return d
    seen = {}
    for q in queries:
        d = q["source_id"]
        other = seen.setdefault(norm(q["query"]), d)
        parent[root(d)] = root(other)
    groups = sorted({root(d) for d in docs}, key=lambda d: hashlib.sha256(("enterprise-v1:"+d).encode()).digest())
    held = set(groups[:max(1,round(len(groups)*0.1))])
    prompt = rubric["instructions"] + "\n" + "\n".join(f"{i}: {s}" for i,s in enumerate(rubric["criteria"])) + "\nReturn only one integer from 0 to 4."
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp)
        counts = {k:Counter() for k in ("train","valid")}
        for split in counts:
            with (stage / (split+".jsonl")).open("w", encoding="utf-8") as f:
                for q in queries:
                    if (root(q["source_id"]) in held) != (split=="valid"):
                        continue
                    ids = [q["source_id"]] + [v["document_id"] for v in q["bm25"]]
                    assert len(ids)==len(set(ids))==5
                    for rank,d in enumerate(ids):
                        actual,grade = scores.pop((q["query_id"],d))
                        assert actual==rank and type(grade) is int and 0<=grade<=4
                        state = dict(query=q["query"], **{k:docs[d][k] for k in ("url","title","snippet")})
                        messages = [dict(role="system",content=prompt), dict(role="user",content=json.dumps(state,ensure_ascii=False)), dict(role="assistant",content=str(grade))]
                        f.write(json.dumps(dict(query_id=q["query_id"],document_id=d,messages=messages),ensure_ascii=False)+"\n")
                        counts[split][grade]+=1
        assert not scores
        manifest = dict(teacher=configs[0]["model"], grade_counts=counts, split="10% of source groups held out; identical normalized queries grouped; retrieved candidate documents can recur", source_inputs=configs[0]["inputs"], test_inputs_sha256=digest(a.test_inputs), files={p.name:digest(p) for p in sorted(stage.glob("*.jsonl"))})
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        if a.output.exists():
            assert all(digest(p)==digest(a.output/p.name) for p in stage.iterdir()), "Output version differs"
        else:
            stage.rename(a.output)
        print(json.dumps(counts))
if __name__=="__main__":
    main()
