"""Freeze the three-source Stage 2 split and verify the blind teacher export."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import tempfile

SEED = 20261228


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return " ".join(text.casefold().split())


def lines(path):
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "test", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    ent = args.data / "enterprise_sft_v1"
    cast = args.data / "cast4k_v1/examples.jsonl"
    marco = args.data / "marco_queries_5k"
    enterprise_manifest = json.loads((ent / "manifest.json").read_text())
    assert enterprise_manifest["test_inputs_sha256"] == digest(args.test)
    test = json.loads(args.test.read_text())
    assert len(test) == 1000
    test_queries = {normalize(r["query"]) for r in test}
    test_texts = {normalize(r["snippet"]) for r in test if r["snippet"].strip()}
    split_for_query = {}
    keys = set()
    splits = {"train": [], "valid": []}
    counts = {k: Counter() for k in splits}
    grade_counts = {k: Counter() for k in splits}
    prompt = lines(ent / "valid.jsonl")[0]["messages"][0]["content"]

    def add(source, key, query, snippet, messages, split):
        query = normalize(query)
        assert query and query not in test_queries and normalize(snippet) not in test_texts
        assert key not in keys and split_for_query.setdefault(query, split) == split
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        assert messages[0]["content"] == prompt and messages[2]["content"] in list("01234")
        keys.add(key)
        counts[split][source] += 1
        grade_counts[split][messages[2]["content"]] += 1
        splits[split].append({"id": key, "source": source, "messages": messages})

    for split in splits:
        path = ent / (split + ".jsonl")
        assert digest(path) == enterprise_manifest["files"][path.name]
        for r in lines(path):
            state = json.loads(r["messages"][1]["content"])
            add("enterprise", "enterprise:" + r["query_id"] + ":" + r["document_id"],
                state["query"], state["snippet"], r["messages"], split)

    db_path = marco / "teacher.sqlite3"
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        assert db.execute("pragma integrity_check").fetchone() == ("ok",)
        assert db.execute("select count(*) from config").fetchone() == (1,)
        fingerprint = db.execute("select fingerprint from config").fetchone()[0]
        scores = {k: (g, json.loads(p)) for k, g, p in db.execute("select idx,grade,probabilities from predictions")}
    blind_path = marco / "blind_inputs.json"
    blind = json.loads(blind_path.read_text())
    assert len(scores) == len(blind) == 5000 and set(scores) == {r["id"] for r in blind}
    rubric_lines = prompt.splitlines()
    rubric = dict(type="score", instructions=rubric_lines[0],
                  criteria=[line.split(": ", 1)[1] for line in rubric_lines[1:6]])
    expected = hashlib.sha256(blind_path.read_bytes() + enterprise_manifest["teacher"].encode()
                              + json.dumps(rubric, sort_keys=True).encode()).hexdigest()
    assert fingerprint == expected
    by_source = {"cast": [], "marco": []}
    for r in lines(cast):
        by_source["cast"].append((r["id"], r["query"], r["passage"], r["grade"]))
    for r in blind:
        g, probs = scores[r["id"]]
        assert len(probs) == 5 and all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
        assert abs(sum(probs) - 1) < 1e-5 and probs[g] == max(probs)
        by_source["marco"].append((r["id"], r["query"], r["snippet"], g))

    for source, rows in by_source.items():
        groups = sorted({normalize(r[1]) for r in rows} - split_for_query.keys())
        random.Random(SEED).shuffle(groups)
        held = set(groups[:round(len(groups) / 10)])
        for ident, query, snippet, grade in rows:
            assert type(grade) is int and 0 <= grade <= 4
            state = dict(query=query, url="", title="", snippet=snippet)
            messages = [dict(role="system", content=prompt),
                        dict(role="user", content=json.dumps(state, ensure_ascii=False)),
                        dict(role="assistant", content=str(grade))]
            group = normalize(query)
            split = split_for_query.get(group, "valid" if group in held else "train")
            add(source, source + ":" + ident, query, snippet, messages, split)
    assert counts["train"] + counts["valid"] == Counter(enterprise=22500, cast=4000, marco=5000)
    random.Random(SEED).shuffle(splits["train"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        for split, rows in splits.items():
            with (folder / (split + ".jsonl")).open("w") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = dict(seed=SEED, counts=counts, grade_counts=grade_counts,
                        teacher_fingerprint=fingerprint, teacher_db_sha256=digest(db_path),
                        cast_sha256=digest(cast), test_sha256=digest(args.test),
                        files={p.name: digest(p) for p in sorted(folder.iterdir())})
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if args.output.exists():
            assert all(digest(p) == digest(args.output / p.name) for p in folder.iterdir())
        else:
            folder.rename(args.output)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
