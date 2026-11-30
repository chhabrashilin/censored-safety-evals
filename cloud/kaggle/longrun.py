"""Kaggle job for the long-horizon study: one Ollama server per GPU, one model per server, at the same time.

A kernel is this file with a ``CFG = {...}`` line in front of it, for example

    CFG = {"stage": "pilot", "commit": "<sha>", "lanes": [[{"model": "qwen3:8b"}], [{"model": "llama3.1:8b"}]]}

``lanes`` has one list of jobs per GPU. With a single lane the server sees both GPUs (for models that do not fit on one).
A job may set ctx, parallel, minutes (a time limit) and args (extra arguments for scripts/longrun_study.py). Results of an earlier
session are reused if its output is attached as a kernel input.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

CFG = globals().get("CFG") or json.loads(os.environ["LONGRUN_CFG"])
REPO = "https://github.com/chhabrashilin/censored-safety-evals.git"
T0 = time.time()


def sh(cmd, **kw):
    print(f"[{(time.time() - T0) / 60:.1f} min] $ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("apt-get update -qq && apt-get install -y -qq zstd > /dev/null")
if shutil.which("ollama") is None:
    sh("curl -fsSL https://ollama.com/install.sh | sh > /dev/null 2>&1")
sh(f"rm -rf /tmp/repo && git clone -q {REPO} /tmp/repo && cd /tmp/repo && git checkout -q {CFG['commit']}")
sh(f"{sys.executable} -m pip install -q '/tmp/repo[inspect]'")
OUT = "/kaggle/working/longrun"
os.makedirs(OUT, exist_ok=True)
for f in glob.glob("/kaggle/input/**/longrun/*/state.json", recursive=True):
    d = os.path.dirname(f)
    shutil.copytree(d, os.path.join(OUT, os.path.basename(d)), dirs_exist_ok=True)
    print("reusing", d, flush=True)


def wait_up(host):
    for _ in range(60):
        if subprocess.run(["curl", "-s", f"http://{host}/api/version"], check=False, capture_output=True).returncode == 0:
            return
        time.sleep(1)
    raise RuntimeError("ollama did not start")


def lane(i, jobs):
    host = f"127.0.0.1:{11434 + i}"
    for job in jobs:
        model = job["model"]
        env = dict(os.environ, OLLAMA_HOST=host, OLLAMA_CONTEXT_LENGTH=str(job.get("ctx", 24576)),
                   OLLAMA_NUM_PARALLEL=str(job.get("parallel", 4)), OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="q8_0",
                   OLLAMA_KEEP_ALIVE="-1", OLLAMA_MODELS="/tmp/ollama_models", OLLAMA_MAX_LOADED_MODELS="1")
        if len(CFG["lanes"]) > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(i)
        logname = f"/kaggle/working/ollama_{model.replace(':', '_')}.log"
        with open(logname, "w") as log:
            server = subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_up(host)
            subprocess.run(["ollama", "pull", model], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[{(time.time() - T0) / 60:.1f} min] lane {i}: {model} ready", flush=True)
            cmd = [sys.executable, "/tmp/repo/scripts/longrun_study.py", CFG["stage"], "--model", f"ollama/{model}", "--out", OUT,
                   "--max-connections", str(job.get("parallel", 4)), *job.get("args", [])]
            subprocess.run(cmd, check=False, env=dict(env, OLLAMA_BASE_URL=f"http://{host}/v1"),
                           timeout=60 * job.get("minutes", 60), cwd="/tmp/repo")
            used = subprocess.run(["ollama", "ps"], check=False, env=env, capture_output=True, text=True).stdout
            print(f"[{(time.time() - T0) / 60:.1f} min] lane {i}: {model} finished\n{used}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[{(time.time() - T0) / 60:.1f} min] lane {i}: {model} hit its time limit", flush=True)
        except Exception as e:  # noqa: BLE001  (keep the other lane going)
            print(f"[{(time.time() - T0) / 60:.1f} min] lane {i}: {model} failed: {e!r}", flush=True)
        finally:
            server.terminate()
            server.wait()
            cut = subprocess.run(f"grep -c -E 'truncated = 1|truncating input' {logname}", check=False, shell=True,
                                 capture_output=True, text=True)
            print(f"lane {i}: {model} truncated prompts: {cut.stdout.strip()}", flush=True)
            sh(f"tail -c 200000 {logname} > {logname}.tail && rm {logname}")


threads = [threading.Thread(target=lane, args=(i, jobs)) for i, jobs in enumerate(CFG["lanes"])]
for t in threads:
    t.start()
for t in threads:
    t.join()
shutil.make_archive("/kaggle/working/longrun_results", "zip", OUT)
print(f"done after {(time.time() - T0) / 60:.1f} min", flush=True)
