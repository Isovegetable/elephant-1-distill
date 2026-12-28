import hashlib
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
rows = [json.loads(line) for line in source.read_bytes().splitlines()]
assert len(rows) == 1000 and len({r['query'] for r in rows}) == 32
states = [dict(query=r['query'], title='', url=r['url'], snippet=r['chunk']) for r in rows]
labels = [r['human_grade'] + 1 for r in rows]
assert set(labels) == set(range(5))
for name, data in [('inputs.json', states), ('labels.json', labels)]:
    Path(name).write_text(json.dumps(data, ensure_ascii=False))
print(hashlib.sha256(Path('inputs.json').read_bytes()).hexdigest())
