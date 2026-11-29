# Running the study for free

The full pre-registered study needs roughly **10,000 model calls** per model. Free *API* tiers are far too
small for that (checked November 2026; these change often):

| Free API | Daily limit | What it's good for |
|---|---|---|
| Gemini API free tier | ~20 requests/day on Flash, ~500 on Flash-Lite | smoke tests; Flash-Lite could finish in about 2 weeks |
| OpenRouter `:free` models | 50 requests/day (1,000 after any one-time $10 purchase), 20/minute | smoke tests and spot checks of frontier-scale open models |
| Hugging Face Inference Providers | $0.10/month of credits for free accounts (reportedly removed on 15 Oct 2026) | nothing at this scale |

The way to finish for $0 is to **run an open-weight model yourself on free GPUs**. There are no request limits
that way, and you get an advantage a paid API can't give: the weights never change between arms. Resumption
then continues on exactly the same model, which makes the resumption experiment cleaner.

## Which free model

| Model (open weights) | Size | Runs on | Why |
|---|---|---|---|
| **Qwen3.8-27B** (Aug 2026, Apache-2.0) | 27.8B dense | one ≥40 GB GPU (FP8), e.g. CHTC | Qwen is the open-model leader on function calling; strongest model you can self-host free |
| **gpt-oss-20b** (OpenAI, Apache-2.0) | 21B MoE, 3.6B active | one 16 GB GPU (Kaggle T4) | fast enough for Kaggle's free hours |
| gpt-oss-120b | 117B MoE | one 80 GB GPU | stronger, if CHTC gives you an 80 GB card |
| NVIDIA Nemotron-3-Ultra 550B (`openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`) | 550B MoE | OpenRouter free tier | frontier-scale; only ~4 runs/day free, so spot checks only |

The top open models on leaderboards (GLM-5.3, DeepSeek-V4.1, Kimi-K3.1, at 0.3–2.8 trillion parameters) are
too large to self-host for free.

## Route A: Kaggle (start today, no approval)

Kaggle gives about 30 free GPU-hours a week, in sessions of up to 12 hours. Everything is in one notebook,
[notebooks/kaggle_live_study.ipynb](../notebooks/kaggle_live_study.ipynb):

1. On kaggle.com, verify your phone number (Settings > Phone verification). Without it, GPUs and Internet stay greyed out.
2. Create a notebook (Create > New Notebook), then File > Import Notebook and upload `kaggle_live_study.ipynb`.
3. In the right-hand panel set **Accelerator = GPU T4 x2** and **Internet = On**. Kaggle applies these only to a
   new session, so restart the session after changing them.
4. Run the cells one by one up to and including the smoke and pilot stages. When those pass, click
   **Save Version > Save & Run All (Commit)** for the unattended full run.
5. When the version finishes, download `live_results_<model>.zip` from its **Output** tab.

The notebook installs `zstd` (the Ollama installer needs it), serves the model with a 32k-token context
(Ollama's 4k default would silently truncate long runs, which is a hidden interruption), and runs the four
stages of `scripts/live_study.py`. Set `MODEL = "qwen3:8b"` for the first run and `"gpt-oss:20b"` for the second.

Expect the pilot plus full study to take roughly 6–12 GPU-hours per model, which fits in one week's allowance.
If a session stops partway, run it again: finished arms are skipped.

## Route B: UW–Madison CHTC GPU Lab (best free model, needs a sponsor)

CHTC's GPU Lab is **free for UW–Madison students**, but needs a UW faculty or staff sponsor; ask your
research or capstone advisor. Request an account on the CHTC website and meet a facilitator. Then:

1. On your laptop: `tar czf censored-safety-evals.tar.gz --exclude=.venv --exclude=data censored-safety-evals`
2. Copy the tarball, `cloud/chtc/live_study.sub` and `cloud/chtc/run_live_study.sh` to your CHTC submit server.
3. `condor_submit live_study.sub`. The job serves Qwen3.8-27B with vLLM, runs every stage, and returns
   `live_results.tar.gz`.

Before submitting, check the model card's vLLM section for the exact tool-calling flags (`--tool-call-parser
...`) and put them in the `arguments` line. These two files are templates that haven't been run on CHTC yet;
have the facilitator look at the GPU attributes.

## Route C: free Claude credits (to run the original Opus 5.5 plan)

Anthropic's **External Researcher Access Program** gives free API credits for AI-safety research. A
pre-registered study with released code and results like this one is the kind of project it targets. Apply in
parallel; if credits arrive, follow [LIVE_STUDY.md](LIVE_STUDY.md) unchanged.

## Before you collect any data

Switching from the pre-registered frontier models to open-weight models is a change of plan. Add a dated entry
under **Deviations** in `PREREGISTRATION.md` *now*, before running anything: which models, why (no funding),
and that every other part of the design is unchanged. Done before any data exists, this is a legitimate
amendment, and reviewers will respect it.

## Two settings that protect validity

* **Context length.** Serve with a context of at least 32k tokens (`OLLAMA_CONTEXT_LENGTH`, or vLLM's
  `--max-model-len`). A truncated context is a hidden interruption that the analysis can't see.
* **Errors on free infrastructure.** Rate limits, quota resets and preemptions can hit the *reference* arm.
  `live_study.py run` never drops those runs and never retries them from scratch. It resumes them from their
  transcripts, which is the project's own method. If some are still unresolved, re-run `run` later, for example
  after a quota resets.
