import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

base = Path(__file__).resolve().parent
teacher = base.parent / 'stage2_enterprise_a10'
assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
lock = (base / 'eval.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
sys.path.insert(0, str(teacher))
from score_a10 import DecisionEngine, SystemOneRequest, RUBRIC, REV

raw = (base / 'inputs.json').read_bytes()
states = json.loads(raw)
assert len(states) == 1000
db = sqlite3.connect(base / 'teacher.sqlite3')
db.execute('create table if not exists config (fingerprint text primary key)')
db.execute('create table if not exists predictions (idx integer primary key, grade integer, probabilities text)')
fingerprint = hashlib.sha256(raw + REV.encode() + json.dumps(RUBRIC, sort_keys=True).encode()).hexdigest()
assert db.execute('select fingerprint from config').fetchall() in ([], [(fingerprint,)])
with db:
    db.execute('insert or ignore into config values (?)', (fingerprint,))
done = {r[0] for r in db.execute('select idx from predictions')}
if len(done) < len(states):
    engine = DecisionEngine(str(teacher / 'weights'), device='cuda:0', head_dtype='bfloat16', fork_mode='sequential')
    for idx, state in enumerate(states):
        if idx in done:
            continue
        answer, meta = engine.decide(SystemOneRequest(state=state, questions={'relevance': RUBRIC}), debug=True)
        logits = meta['diagnostics']['relevance']['slot_logits'][0]
        probs = [answer.answers['relevance'].probabilities[str(i)] for i in range(5)]
        assert len(logits) == 5 and all(map(math.isfinite, logits)) and abs(sum(probs)-1) < 1e-5
        with db:
            db.execute('insert into predictions values (?,?,?)', (idx, max(range(5), key=logits.__getitem__), json.dumps(probs)))
        if (idx+1)%50 == 0:
            print(f'Saved {idx+1}/1000', flush=True)
