#!/usr/bin/env python3
import argparse, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CLI = '/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex'
BASE_PROMPT = '''你是企业搜索查询生成器。论文流程要求从给定文档生成真实员工可能使用的搜索查询。
请生成正好3个彼此不同的查询，覆盖不同查询模式，例如文件名/标题、作者或元数据、正文主题或关键事实。
查询必须能由给定文档支持，像真实企业搜索，不要直接复制整句标题，不要生成答案，不要包含解释、编号或 Markdown。
只输出一个JSON数组，数组中必须正好包含3个字符串。

文档标题：{title}
文档URL：{url}
文档片段：{snippet}
'''

def extract_json(text):
    for pat in [r'\[[\s\S]*\]']:
        m = re.search(pat, text)
        if m:
            try:
                x=json.loads(m.group(0))
                if isinstance(x,list) and len(x)==3 and all(isinstance(v,str) and v.strip() for v in x):
                    return [v.strip() for v in x]
            except Exception:
                pass
    return None

def call(doc, timeout):
    prompt=BASE_PROMPT.format(title=doc.get('title',''), url=doc.get('url',''), snippet=doc.get('snippet',''))
    cp=subprocess.run([CLI,'exec','--model','gpt-6.2-astra','--skip-git-repo-check',prompt,'--json'], input='', text=True, capture_output=True, timeout=timeout)
    out=cp.stdout
    texts=[]
    for line in out.splitlines():
        try:
            obj=json.loads(line)
            if obj.get('type')=='item.completed' and obj.get('item',{}).get('type')=='agent_message':
                texts.append(obj['item'].get('text',''))
        except Exception: pass
    q=extract_json('\n'.join(texts))
    if q is None:
        raise RuntimeError(f'invalid output rc={cp.returncode}: {out[-1000:]}')
    return q

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--timeout',type=int,default=180); ap.add_argument('--retries',type=int,default=3)
    args=ap.parse_args(); base=Path(__file__).parent
    docs=[json.loads(x) for x in (base/'documents.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    out=base/'queries_gpt62astra.jsonl'; done={}
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            try:
                x=json.loads(line); done[x['document_id']]=x
            except Exception: pass
    pending=[d for d in docs if d['id'] not in done]
    print(json.dumps({'documents':len(docs),'done':len(done),'pending':len(pending),'workers':args.workers},ensure_ascii=False),flush=True)
    from threading import Lock
    lock=Lock(); count=len(done)
    def one(d):
        last=''
        for attempt in range(1,args.retries+1):
            try:
                qs=call(d,args.timeout)
                return {'document_id':d['id'],'url_hash':d.get('url_hash'),'url':d.get('url'),'title':d.get('title'),'queries':qs,'model':'gpt-6.2-astra','attempts':attempt,'status':'ok'}
            except Exception as e:
                last=str(e); time.sleep(min(2**attempt,10))
        return {'document_id':d['id'],'url_hash':d.get('url_hash'),'url':d.get('url'),'title':d.get('title'),'queries':None,'model':'gpt-6.2-astra','status':'error','error':last}
    with out.open('a',encoding='utf-8') as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs=[ex.submit(one,d) for d in pending]
        for fut in as_completed(futs):
            row=fut.result(); f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
            with lock:
                count+=1
                if count%10==0 or count==len(docs): print(json.dumps({'completed':count,'total':len(docs)},ensure_ascii=False),flush=True)
    print(json.dumps({'finished':True,'total':len(docs)},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
