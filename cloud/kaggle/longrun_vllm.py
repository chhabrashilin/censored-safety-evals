"""Kaggle job for the long-horizon study with vLLM: one server per lane, lanes side by side on the two GPUs.

A kernel is this file with a ``CFG = {...}`` line in front of it, for example

    CFG = {"stage": "pilot", "commit": "<sha>", "lanes": [
        {"gpus": "0", "jobs": [{"model": "Qwen/Qwen3-8B-AWQ", "parser": "hermes", "args": ["--no-think"]}]},
        {"gpus": "1", "jobs": [{"model": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "parser": "llama3_json"}]}]}

A job may set name (short model name), template (a chat template in vLLM's examples folder), serve (extra vLLM arguments), parallel (concurrent runs), minutes (time limit) and args
(extra arguments for scripts/longrun_study.py), forget (logs of an attached session that are not reused, such as "reference_2") and
restarts (how often a server that dies is started again; the chunk it died in is then run from scratch, and the clock goes on). A lane with "gpus": "0,1" splits its model over both. With "device": "tpu" the job
runs on a TPU v5e-8 session instead, one lane with all eight chips, and serves unquantised weights (bfloat16). Results of an earlier session
are reused if its output is attached as a kernel input. "script" names the study script (default scripts/longrun_study.py). "commit" may be origin/main. Confirmatory runs ("stage": "run") do not start
before Part B of PREREGISTRATION_LONG.md is in that commit.
"""

import glob
import json
import os
import shutil
import signal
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
sh("uv venv -q --clear /tmp/study --python 3.12 && uv pip install -q --python /tmp/study/bin/python '/tmp/repo[inspect]' openai pyarrow")
sh("uv pip list --python /tmp/serve/bin/python 2>/dev/null | grep -E '^(vllm|torch|jax|libtpu|tpu|transformers)' || true")
os.makedirs(OUT, exist_ok=True)


def rewrite(name, keep):
    """Keep the finished logs of a model for which ``keep(log name)`` is true in its state; the files themselves stay."""
    path = os.path.join(OUT, name, "state.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        state = json.load(f)
    logs = {k: v for k, v in state["logs"].items() if keep(k)}
    say(f"{name}: kept", sorted(logs), "dropped", sorted(set(state["logs"]) - set(logs)))
    with open(path, "w") as f:
        json.dump({**state, "logs": logs}, f, indent=2)


def drop_unfinished(name, alive):
    """Forget every chunk that was not complete when its server last answered (time ``alive``)."""
    path, done = os.path.join(OUT, name, "state.json"), {}
    if os.path.exists(path):
        with open(path) as f:
            done = {k: os.path.getmtime(os.path.join(OUT, name, "logs", v)) for k, v in json.load(f)["logs"].items()}
    rewrite(name, lambda k: all(done.get(f"{part}_{k.split('_')[-1]}", float("inf")) <= alive for part in ("reference", "resume")))


def short_name(job):
    return job.get("name") or job["model"].split("/")[-1]


JOBS = {short_name(job): job for spec in CFG["lanes"] for job in spec["jobs"]}
for f in glob.glob("/kaggle/input/**/longrun/*/state.json", recursive=True):
    d = os.path.dirname(f)
    if os.path.basename(d) in JOBS:
        shutil.copytree(d, os.path.join(OUT, os.path.basename(d)), dirs_exist_ok=True)
        say("reusing", d)
        forget = JOBS[os.path.basename(d)].get("forget", [])
        rewrite(os.path.basename(d), lambda k, forget=forget: k not in forget)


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


def answers(port):
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=30).status == 200
    except OSError:
        return False


def with_hours(args, spent):
    """``args`` with the hours already ``spent`` taken off the study's clock."""
    args = list(args)
    if "--hours" in args:
        k = args.index("--hours") + 1
        args[k] = str(round(max(0.0, float(args[k]) - spent), 3))
    return args


def study_run(job, name, port, server, spent):
    """Run the study against a ready server: "finished", "time" or "died"."""
    study = subprocess.Popen(["/tmp/study/bin/python", "/tmp/repo/" + CFG.get("script", "scripts/longrun_study.py"), CFG["stage"], "--model", f"openai-api/local/{name}",
                              "--out", OUT, "--max-connections", str(job.get("parallel", 12)), *with_hours(job.get("args", []), spent)],
                             cwd="/tmp/repo", env=dict(os.environ, LOCAL_BASE_URL=f"http://127.0.0.1:{port}/v1", LOCAL_API_KEY="none"))
    end, alive, missed = time.time() + 60 * job.get("minutes", 60) - 3600 * spent, time.time(), 0
    try:
        while True:
            try:
                study.wait(10)
                return "finished"
            except subprocess.TimeoutExpired:
                pass
            now = time.time()
            if server.poll() is None and answers(port):
                alive, missed = now, 0
            else:
                missed += 1
            if server.poll() is not None or missed >= 6:
                study.kill()
                study.wait()
                drop_unfinished(name, alive)
                return "died"
            if now > end:
                return "time"
    finally:
        if study.poll() is None:
            study.kill()


def lane(i, spec):
    port = 8000 + i
    for job in spec["jobs"]:
        model, name = job["model"], short_name(job)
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
        first = None
        for attempt in range(1 + job.get("restarts", 0)):
            log = f"/kaggle/working/vllm_{name}{f'_{attempt}' if attempt else ''}.log"
            say(f"lane {i}:", " ".join(cmd))
            with open(log, "w") as f:
                server = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            result = "died"
            try:
                if healthy(port, server):
                    first = first or time.time()
                    say(f"lane {i}: {name} ready")
                    result = study_run(job, name, port, server, (time.time() - first) / 3600)
                    subprocess.run(f"grep -E 'throughput' {log} | tail -n 3 | cut -c1-300", shell=True, check=False)
                    say(f"lane {i}: {name}", {"finished": "finished", "time": "hit its time limit", "died": "lost its server"}[result])
                else:
                    say(f"lane {i}: {name} did not start")
                    subprocess.run(f"tail -n 60 {log} | cut -c1-400", shell=True, check=False)
            finally:
                server.terminate()
                try:
                    server.wait(60)
                except subprocess.TimeoutExpired:
                    server.kill()
                try:
                    os.killpg(server.pid, signal.SIGKILL)  # workers that outlive a dead server still hold the GPUs
                except ProcessLookupError:
                    pass
                time.sleep(10)
                subprocess.run(f"tail -c 100000 {log} > {log}.tail && rm {log}", shell=True, check=False)
            if result != "died":
                break


threads = [threading.Thread(target=lane, args=(i, spec)) for i, spec in enumerate(CFG["lanes"])]
for t in threads:
    t.start()
for t in threads:
    t.join()
shutil.make_archive("/kaggle/working/longrun_results", "zip", OUT)
say("done")
