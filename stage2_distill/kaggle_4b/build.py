import json
from pathlib import Path
here=Path(__file__).resolve().parent
kernel=here/"kernel"
worker=(here/"worker.py").read_text()
code="""import os, sys, subprocess, time
from pathlib import Path
subprocess.run([sys.executable,"-m","pip","install","-q","transformers==4.57.6","peft==0.18.0","accelerate==1.12.0","datasets==4.4.1"],check=True)
os.environ["SEGMENT_END"]=str(time.time()+5*3600)
Path("/tmp/elephant_worker.py").write_text(WORKER)
subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=2","/tmp/elephant_worker.py"],check=True)
""".replace("write_text(WORKER)", "write_text("+repr(worker)+")")
(kernel/"train.ipynb").write_text(json.dumps({"nbformat":4,"nbformat_minor":4,"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},"cells":[{"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":code.splitlines(True)}]}))
(kernel/"kernel-metadata.json").write_text(json.dumps(dict(id="haoran020305/elephant-stage2-reranker-4b",title="Elephant Stage2 Reranker 4B",code_file="train.ipynb",language="python",kernel_type="notebook",is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=["haoran020305/elephant-stage2-direct-v1-blind"],competition_sources=[],kernel_sources=[])))
