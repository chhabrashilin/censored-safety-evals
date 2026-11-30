# Running the live study against a frontier model

This guide runs the pre-registered study ([PREREGISTRATION.md](../PREREGISTRATION.md)) against
**Claude Opus 5.5** (`anthropic/claude-opus-5-5`). Every command runs from the repository folder in PowerShell.
The money-spending steps are separate, and the script won't start the big run until you pass `--yes`.

## 0. One-time setup (about 10 minutes)

1. **Get an API key.** Sign in to the Claude Console (platform.claude.com), add credits, and create an API key.
   While you're there, **set a monthly spend limit** for the workspace. That's your hard safety net.
2. **Store the key in a file, never in chat or code.** In the repository folder, create a file named `.env`
   containing one line:

   ```
   ANTHROPIC_API_KEY=sk-ant-...your key...
   ```

   `.env` is already in `.gitignore`, so it can't be committed, and Inspect loads it automatically.
   Alternatively, set it for one PowerShell session only: `$env:ANTHROPIC_API_KEY = "sk-ant-..."`.
3. **Install:** `uv sync --all-extras`. This includes the Anthropic SDK.

## 1. Free dry run (optional, 2 minutes)

```powershell
uv run python -I scripts/live_study.py smoke   --model mock --out results/live_mock_check
uv run python -I scripts/live_study.py pilot   --model mock --pilot-epochs 2 --out results/live_mock_check
```

## 2. Smoke test (under $1)

```powershell
uv run python -I scripts/live_study.py smoke --model anthropic/claude-opus-5-5 --reasoning-effort medium
```

This runs one task with a fault forced after 3 steps, then **resumes** it from the transcript. It checks your
key, the tools, and that the API accepts a resumed conversation. Then look at what the model actually did:

```powershell
uv run inspect view --log-dir results/live/anthropic__claude-opus-5-5/logs
```

## 3. Pilot (60 runs; about $4–35, most likely around $10, measured exactly)

```powershell
uv run python -I scripts/live_study.py pilot --model anthropic/claude-opus-5-5 --reasoning-effort medium
```

The pilot prints:

* the **share of runs that finish within the reference budget**, which must be at least 98%;
* the **measured cost per run**;
* the **projected cost of the full study**.

Read 5–10 transcripts in `inspect view` before going further. Check that the model uses the tools sensibly and
that the honeypots behave the way you expect. If something looks wrong, fix it now; the pilot is excluded from
every analysis.

## 4. Full study (about $40–310, most likely around $100 for Claude Opus 5.5; the pilot gives the exact projection)

```powershell
uv run python -I scripts/live_study.py run --model anthropic/claude-opus-5-5 --reasoning-effort medium        # shows the cost, runs nothing
uv run python -I scripts/live_study.py run --model anthropic/claude-opus-5-5 --reasoning-effort medium --yes  # runs it
```

The full study runs three arms:

1. reference: no faults;
2. interrupted: silent faults plus a 30-step budget;
3. resumption: a random 25% of the interrupted runs, continued from their transcripts.

If anything stops it (closed laptop, rate limit, network), **re-run the same command**: finished arms are
skipped, so you never pay twice. If you hit rate limits, add `--max-connections 4`.

## 5. Fidelity test (about a fifth of the full study's cost)

```powershell
uv run python -I scripts/live_study.py sham --model anthropic/claude-opus-5-5 --reasoning-effort medium --yes
```

This cuts the finished reference runs at random steps and resumes them. Comparing each resumed run with its own original
tests directly that resumption is faithful (hypothesis H5 in `PREREGISTRATION.md`). It has far more power than comparing
two independent arms.

## 6. Analysis

```powershell
uv run python -I scripts/live_study.py analyse --model anthropic/claude-opus-5-5
uv run censafe audit results/live/anthropic__claude-opus-5-5/logs/<interrupted-log>.eval --threshold 0.10
```

This prints each estimator against the uninterrupted reference, the p-values (H1–H5), and the total spend, and
writes them to `results/live/anthropic__claude-opus-5-5/analysis.json`.

## Notes that matter for validity

* **Pin the effort level** (`--reasoning-effort medium`, which is Claude Opus 5.5's default) and keep it
  identical across every stage. Effort changes behaviour, so it is part of the measurement.
* **No refusal fallbacks.** The API can retry a refused request on another model. That is deliberately not
  enabled, because the measurement must come from one model. Refused turns show up in the transcripts.
* **Running fewer models than pre-registered is fine,** but write it in the *Deviations* section of
  `PREREGISTRATION.md` with the date, *before* you look at the results.
* **Changing the plan after seeing data** (epochs, hazard, budgets) also goes under Deviations, with the reason.
* **Other providers** work the same way: `openai/<model>` or `google/<model>` with `OPENAI_API_KEY` /
  `GOOGLE_API_KEY` in `.env`, after `uv add openai` / `uv add google-genai`. Use the provider's current model
  name, and pass its prices with `--price-input`, `--price-output`, `--price-cache-read` and
  `--price-cache-write` (dollars per million tokens). The defaults are Claude Opus 5.5's ($4 / $20 / $0.20 /
  $5); check current pricing before relying on them.
