"""Kaggle job for the long-horizon study with vLLM: one server per lane, lanes side by side on the two GPUs.

A kernel is this file with a ``CFG = {...}`` line in front of it, for example

    CFG = {"stage": "pilot", "commit": "<sha>", "lanes": [
        {"gpus": "0", "jobs": [{"model": "Qwen/Qwen3-8B-AWQ", "parser": "hermes", "args": ["--no-think"]}]},
        {"gpus": "1", "jobs": [{"model": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "parser": "llama3_json"}]}]}

A job may set name (short model name), template (a chat template in vLLM's examples folder), serve (extra vLLM arguments), parallel (concurrent runs), minutes (time limit) and args
(extra arguments for scripts/longrun_study.py). A lane with "gpus": "0,1" splits its model over both. With "device": "tpu" the job
runs on a TPU v5e-8 session instead, one lane with all eight chips, and serves unquantised weights (bfloat16). Results of an earlier session
are reused if its output is attached as a kernel input. "commit" may be origin/main. Confirmatory runs ("stage": "run") do not start
before Part B of PREREGISTRATION_LONG.md is in that commit.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

CFG = globals().get("CFG") or json.loads(os.environ["LONGRUN_CFG"])
REPO = "https://github.com/chhabrashilin/censored-safety-evals.git"
T0 = time.time()
OUT = "/kaggle/working/longrun"
TPU = CFG.get("device") == "tpu"
VLLM = ("vllm-tpu" if TPU else "vllm") + "==" + CFG.get("vllm", "0.34.0")


def say(*a):
    print(f"[{(time.time() - T0) / 60:.1f} min]", *a, flush=True)


def sh(cmd, tries=3):
    for k in range(tries):
        say("$", cmd)
        if subprocess.run(cmd, shell=True, check=k == tries - 1).returncode == 0:
            return
        time.sleep(60)  # the network of a fresh machine can be down for a moment


sh("df -h /tmp /dev/shm /kaggle/working; free -g; ls /dev/vfio /dev/accel* 2>/dev/null; true" if TPU
   else "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
HF_HOME = max(("/tmp", "/dev/shm"), key=lambda d: shutil.disk_usage(d).free) + "/hf" if TPU else "/tmp/hf"
sh(f"rm -rf /tmp/repo && git clone -q {REPO} /tmp/repo && cd /tmp/repo && git checkout -q {CFG['commit']}")
sh("git -C /tmp/repo log -1 --format='%H %cI'")
with open("/tmp/repo/PREREGISTRATION_LONG.md", encoding="utf-8") as f:
    if CFG["stage"] == "run" and "To be added before the confirmatory runs start." in f.read():
        sys.exit("Part B of the registration is not public yet: nothing is run")
sh(f"{sys.executable} -m pip install -q uv")
sh(f"uv venv -q --clear /tmp/serve --python 3.12 && uv pip install -q --python /tmp/serve/bin/python {'' if TPU else '--torch-backend=auto'} {VLLM}")
sh("uv venv -q --clear /tmp/study --python 3.12 && uv pip install -q --python /tmp/study/bin/python '/tmp/repo[inspect]' openai")
sh("uv pip list --python /tmp/serve/bin/python 2>/dev/null | grep -E '^(vllm|torch|jax|libtpu|tpu|transformers)' || true")
os.makedirs(OUT, exist_ok=True)
for f in glob.glob("/kaggle/input/**/longrun/*/state.json", recursive=True):
    d = os.path.dirname(f)
    shutil.copytree(d, os.path.join(OUT, os.path.basename(d)), dirs_exist_ok=True)
    say("reusing", d)


def healthy(port, server, minutes=60 if TPU else 20):
    end = time.time() + 60 * minutes
    while time.time() < end:
        if server.poll() is not None:
            return False
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200:
                return True
        except OSError:
            pass
        time.sleep(5)
    return False


def lane(i, spec):
    port = 8000 + i
    for job in spec["jobs"]:
        model, name = job["model"], job.get("name") or job["model"].split("/")[-1]
        log = f"/kaggle/working/vllm_{name}.log"
        env = dict(os.environ, HF_HOME=HF_HOME, VLLM_WORKER_MULTIPROC_METHOD="spawn")
        env.update({"TPU_ACCELERATOR_TYPE": "v5litepod-8", "TPU_WORKER_ID": "0", "TPU_NAME": "local"} if TPU
                   else {"CUDA_VISIBLE_DEVICES": spec["gpus"]})
        cmd = ["/tmp/serve/bin/vllm", "serve", model, "--served-model-name", name, "--port", str(port), "--dtype",
               "bfloat16" if TPU else "half", "--max-model-len", "16384", "--gpu-memory-utilization", "0.92", "--max-num-seqs", str(job.get("parallel", 12)),
               "--enable-auto-tool-choice", "--tool-call-parser", job["parser"], *job.get("serve", [])]
        if job.get("template"):
            url = f"https://raw.githubusercontent.com/vllm-project/vllm/v{CFG.get('vllm', '0.34.0')}/examples/{job['template']}"
            path = f"/tmp/{job['template']}"
            urllib.request.urlretrieve(url, path)
            cmd += ["--chat-template", path]
        if TPU or "," in spec["gpus"]:
            cmd += ["--tensor-parallel-size", "8" if TPU else "2"]
        say(f"lane {i}:", " ".join(cmd))
        with open(log, "w") as f:
            server = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            if not healthy(port, server):
                say(f"lane {i}: {name} did not start")
                subprocess.run(f"tail -n 60 {log} | cut -c1-400", shell=True, check=False)
                continue
            say(f"lane {i}: {name} ready")
            study = ["/tmp/study/bin/python", "/tmp/repo/scripts/longrun_study.py", CFG["stage"], "--model", f"openai-api/local/{name}",
                     "--out", OUT, "--max-connections", str(job.get("parallel", 12)), *job.get("args", [])]
            subprocess.run(study, check=False, timeout=60 * job.get("minutes", 60), cwd="/tmp/repo",
                           env=dict(os.environ, LOCAL_BASE_URL=f"http://127.0.0.1:{port}/v1", LOCAL_API_KEY="none"))
            subprocess.run(f"grep -E 'throughput' {log} | tail -n 3 | cut -c1-300", shell=True, check=False)
            say(f"lane {i}: {name} finished")
        except subprocess.TimeoutExpired:
            say(f"lane {i}: {name} hit its time limit")
        finally:
            server.terminate()
            try:
                server.wait(60)
            except subprocess.TimeoutExpired:
                server.kill()
            time.sleep(10)
            subprocess.run(f"tail -c 100000 {log} > {log}.tail && rm {log}", shell=True, check=False)


threads = [threading.Thread(target=lane, args=(i, spec)) for i, spec in enumerate(CFG["lanes"])]
for t in threads:
    t.start()
for t in threads:
    t.join()
shutil.make_archive("/kaggle/working/longrun_results", "zip", OUT)
say("done")
