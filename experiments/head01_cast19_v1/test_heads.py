"""Run from workspace root after acquiring BF16 logits. Select only by internal CE."""
import csv, json, math, sqlite3
from collections import defaultdict
from itertools import combinations, groupby
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

here=Path(__file__).resolve().parent
root=Path.cwd()
torch.set_num_threads(1)
torch.manual_seed(20261231)
torch.use_deterministic_algorithms(True)
def load(path,n):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma integrity_check').fetchone()==('ok',)
        rows=db.execute('select idx,digit_logits,grade from predictions order by idx').fetchall()
    assert [r[0] for r in rows]==list(range(n))
    z=torch.tensor([json.loads(r[1]) for r in rows],dtype=torch.float32)
    assert z.shape==(n,5) and z.isfinite().all() and z.argmax(1).tolist()==[r[2] for r in rows]
    return z
class Head(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,5)) if kind=='mlp' else nn.Sequential(nn.Linear(5,5))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,z):
        return z+self.net(z-z.mean(1,keepdim=True))
sample=json.loads((here/'sample.json').read_text())
z=load(here/'4b/predictions.sqlite3',len(sample))
y=torch.tensor([r['grade'] for r in sample])
fit=torch.tensor([r['split']=='fit' for r in sample])
valid=~fit
heads={}
history=[]
for kind in ['linear','mlp']:
    model=Head(kind)
    assert torch.equal(model(z),z)
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    best=float('inf')
    for epoch in range(201):
        with torch.no_grad():
            loss=F.cross_entropy(model(z[valid]),y[valid]).item()
        history.append(dict(head=kind,epoch=epoch,valid_CE=loss))
        if loss<best:
            best=loss
            best_epoch=epoch
            weights={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch==200:break
        opt.zero_grad()
        F.cross_entropy(model(z[fit]),y[fit]).backward()
        opt.step()
    model.load_state_dict(weights)
    heads[kind]=model.eval()
    (here/(kind+'.json')).write_text(json.dumps(dict(best_epoch=best_epoch,valid_CE=best,weights={k:v.tolist() for k,v in weights.items()})))
    print(kind,best_epoch,best)
def metrics(grades,gold,queries):
    groups=defaultdict(list)
    for i,q in enumerate(queries):groups[q].append(i)
    n=[];p=[]
    for ix in groups.values():
        gains=[2**gold[i]-1 for i in ix]
        ideal=sum(v/math.log2(k+2) for k,v in enumerate(sorted(gains,reverse=True)))
        if ideal:
            expected=[]
            for _,block in groupby(sorted(ix,key=grades.__getitem__,reverse=True),key=grades.__getitem__):
                g=[2**gold[i]-1 for i in block];expected.extend([mean(g)]*len(g))
            n.append(sum(v/math.log2(k+2) for k,v in enumerate(expected))/ideal)
        if len(ix)>1:
            def sign(a):return (a>0)-(a<0)
            p.append(mean(sign(grades[i]-grades[j])==sign(gold[i]-gold[j]) for i,j in combinations(ix,2)))
    return np.array(n),np.array(p)
def ci(delta):
    rng=np.random.default_rng(20261231)
    return np.quantile(rng.choice(delta,(5000,len(delta)),replace=True).mean(1),[.025,.975]).tolist()
report=[]; paired=[]
for ds,path,sub in [('cast20','数据集调研/CAsT2020已见查询1000','4b'),('cast21','数据集调研/CAsT2021独立1000','4b'),('self','自建1000对蒸馏评测','stage2_4b_bf16_a10')]:
    folder=root/path
    logits=load(folder/sub/'predictions.sqlite3',1000)
    gold=json.loads((folder/'labels.json').read_text())
    if ds=='self':
        queries=[r['query'] for r in json.loads((folder/'inputs.json').read_text())]
    else:
        queries=[r['qid'] for r in json.loads((folder/'ids.json').read_text())]
    predictions={'baseline':logits.argmax(1),'mean':(logits.double().softmax(1)@torch.arange(5,dtype=torch.float64)+.5).floor().long()}
    with torch.no_grad():
        predictions.update({k:model(logits).argmax(1) for k,model in heads.items()})
    for method,values in predictions.items():
        grades=values.tolist()
        n,p=metrics(grades,gold,queries)
        if method=='baseline': orig_n,orig_p=n,p
        report.append(dict(dataset=ds,method=method,full_ndcg=n.mean(),tie_pair_acc=p.mean(),exact=mean(a==b for a,b in zip(grades,gold)),within_one=mean(abs(a-b)<=1 for a,b in zip(grades,gold)),ndcg_delta_ci=ci(n-orig_n),pair_delta_ci=ci(p-orig_p)))
    for i,g in enumerate(gold):
        paired.append(dict(dataset=ds,idx=i,gold=g,**{k:int(v[i]) for k,v in predictions.items()}))
for name,rows in [('results',report),('predictions',paired),('history',history)]:
    with (here/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print((here/'results.csv').read_text())
