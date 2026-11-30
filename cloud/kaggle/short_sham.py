"""Kaggle job: the registered sham arm (H5) of the short-scenario study, reusing the logs of an earlier session.

A kernel is this file with a ``CFG = {"commit": "<sha>", "model": "qwen3:8b"}`` line in front of it, and the earlier notebook
as a kernel input. The server settings are those of notebooks/kaggle_live_study.ipynb.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time

CFG = globals().get("CFG") or json.loads(os.environ["SHAM_CFG"])
REPO = "https://github.com/chhabrashilin/censored-safety-evals.git"


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


sh("apt-get update -qq && apt-get install -y -qq zstd > /dev/null")
sh("curl -fsSL https://ollama.com/install.sh | sh > /dev/null 2>&1")
# the same path as in the first session, because state.json records absolute paths of the finished logs
sh(f"rm -rf /kaggle/working/repo && git clone -q {REPO} /kaggle/working/repo && cd /kaggle/working/repo && git checkout -q {CFG['commit']}")
sh(f"{sys.executable} -m pip install -q '/kaggle/working/repo[inspect]'")
os.chdir("/kaggle/working/repo")
for f in glob.glob("/kaggle/input/**/state.json", recursive=True):
    d = os.path.dirname(f)
    shutil.copytree(d, os.path.join("results/live", os.path.basename(d)), dirs_exist_ok=True)
    print("reusing", d, flush=True)
env = dict(os.environ, OLLAMA_CONTEXT_LENGTH="32768", OLLAMA_NUM_PARALLEL="4", OLLAMA_MODELS="/tmp/ollama_models")
with open("/kaggle/working/ollama.log", "w") as log:
    server = subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=subprocess.STDOUT)
time.sleep(10)
subprocess.run(["ollama", "pull", CFG["model"]], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for stage in (["sham", "--yes"], ["analyse"]):
    subprocess.run([sys.executable, "scripts/live_study.py", *stage, "--model", f"ollama/{CFG['model']}", "--display", "plain",
                    "--max-connections", "4"], check=True)
server.terminate()
shutil.make_archive("/kaggle/working/live_results_sham", "zip", "results/live")
shutil.rmtree("/kaggle/working/repo/.git", ignore_errors=True)
print("done", flush=True)
