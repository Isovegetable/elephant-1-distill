#!/usr/bin/env python3
"""Normalize INTERS-like multi-task records into reproducible ChatML JSONL."""
import argparse, csv, hashlib, json, random
from collections import Counter
from pathlib import Path

DEFAULT_INPUT_FIELDS = ("input", "instruction", "text", "prompt")
DEFAULT_TARGET_FIELDS = ("target", "output", "answer", "label")

def read_records(path):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))
    with path.open(encoding="utf-8-sig") as f:
        obj = json.load(f) if path.suffix.lower() == ".json" else [json.loads(x) for x in f if x.strip()]
    return obj if isinstance(obj, list) else obj.get("data", obj.get("records", []))

def first(record, explicit, fallbacks):
    names = [explicit] if explicit else []
    names += list(fallbacks)
    for name in names:
        if name and name in record and record[name] not in (None, ""):
            return record[name]
    return None

def text(value):
    if isinstance(value, (dict, list)): return json.dumps(value, ensure_ascii=False)
    return str(value)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output-dir", required=True)
    ap.add_argument("--task-field"); ap.add_argument("--input-field"); ap.add_argument("--target-field")
    ap.add_argument("--valid-ratio", type=float, default=.1); ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--system", default="You are a language understanding model.")
    a = ap.parse_args(); src = Path(a.input); out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    if not 0 < a.valid_ratio < .5: raise SystemExit("--valid-ratio must be between 0 and 0.5")
    records = read_records(src); normalized=[]; dropped=[]
    for n, r in enumerate(records):
        if not isinstance(r, dict): dropped.append([n,"not_object"]); continue
        task = first(r, a.task_field, ("task", "category", "type")) or "unknown"
        inp = first(r, a.input_field, DEFAULT_INPUT_FIELDS); target = first(r, a.target_field, DEFAULT_TARGET_FIELDS)
        if inp is None or target is None: dropped.append([n,"missing_input_or_target"]); continue
        normalized.append({"messages":[{"role":"system","content":a.system},{"role":"user","content":text(inp)},{"role":"assistant","content":text(target)}], "task":text(task), "source":"INTERS"})
    if not normalized: raise SystemExit("No usable records. Inspect field names or pass --*-field.")
    rng=random.Random(a.seed); rng.shuffle(normalized); cut=max(1, round(len(normalized)*a.valid_ratio)); valid=normalized[:cut]; train=normalized[cut:]
    def write(name, rows):
        with (out/name).open("w",encoding="utf-8") as f:
            for row in rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    write("train.jsonl",train); write("valid.jsonl",valid)
    manifest={"input":str(src.resolve()),"input_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),"seed":a.seed,"valid_ratio":a.valid_ratio,"train_count":len(train),"valid_count":len(valid),"dropped":dropped,"task_counts_train":dict(Counter(x["task"] for x in train)),"task_counts_valid":dict(Counter(x["task"] for x in valid))}
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
