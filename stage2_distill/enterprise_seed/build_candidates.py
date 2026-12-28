"""BM25 on title and snippet; word tokens and individual CJK ideographs."""
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

base = Path(__file__).resolve().parent
def read(name):
    return [json.loads(line) for line in (base / name).read_text().splitlines()]

def tokens(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"([\u3400-\u9fff])", r" \1 ", value)
    return re.findall(r"[^\W_]+", value)

docs = sorted(read("documents.jsonl"), key=lambda row: row["id"])
queries = read("queries_gpt62astra.jsonl")
index = defaultdict(list)
lengths = []
for i, doc in enumerate(docs):
    terms = tokens(doc["title"] + " " + doc["snippet"])
    lengths.append(len(terms))
    for term, tf in Counter(terms).items():
        index[term].append((i, tf))
avg = sum(lengths) / len(docs)
tmp = base / "query_candidates.tmp"
with tmp.open("w") as output:
    for row in queries:
        for j, query in enumerate(row["queries"], 1):
            scores = [0.0] * len(docs)
            for term in sorted(set(tokens(query))):
                postings = index.get(term, [])
                idf = math.log1p((len(docs) - len(postings) + 0.5) / (len(postings) + 0.5))
                for i, tf in postings:
                    scores[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths[i] / avg))
            others = [i for i, doc in enumerate(docs) if doc["id"] != row["document_id"]]
            best = sorted(others, key=lambda i: -scores[i])[:4]
            entry = dict(query_id=f"{row['document_id']}:{j}", query=query, source_id=row["document_id"],
                         bm25=[dict(document_id=docs[i]["id"], score=scores[i]) for i in best])
            output.write(json.dumps(entry, ensure_ascii=False) + "\n")
tmp.replace(base / "query_candidates.jsonl")
