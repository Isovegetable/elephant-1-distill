import subprocess
subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], check=True)
