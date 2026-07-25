# Rebuttal Experiments — Action Plan

> Tracking document for the rebuttal-response experiments. Lives in `rebuttal/` to keep genuinely new
> artifacts clean and reviewable. Small, natural extensions of existing code are done **in place** rather
> than duplicated. Each phase is a natural chat boundary + git checkpoint.

## Context

We're responding to a paper rebuttal and need to run many experiments quickly without detioriate/disturb the
existing, working pipeline (`chtc/`, `scripts/`, `src/dynamic_reasoning/`, `datasets/`, `results/`,
`streaming_rl/`). The core claim under review: in a **quiz** format (N questions answered under one shared
token budget) the model gives **harder questions more tokens**. Reviewers asked for: format-compliance and
conciseness baselines, controls for question position and difficulty, a defensible difficulty proxy (they
rejected step-count), parametric train/eval over quiz-size `n` and budget, more model sizes/families, and a
training-free budget-forced baseline.

**Decisions locked in:** SFT uses verl `fsdp_sft_trainer` (stays in-ecosystem); gsm8k difficulty = **empirical
base-model solve-rate**; first-wave priority = Phase A (1,6,7) → Phase B (3) → Phase C (2), with Phase D (4)
later and Phase E (8) as stretch.

## Reuse vs. new (at a glance)

| Item | Verdict | Where |
|---|---|---|
| 1 Prompt-only strong-prompt baseline | Mostly reuse eval; 1 tiny new builder | `rebuttal/datasets/` + `chtc/submit_eval.sh` |
| 2 SFT format/conciseness baseline | **New** (greenfield — no SFT exists) | `rebuttal/training_exp/` + `rebuttal/datasets/` + small `eval.sh` knob |
| 3 Position / difficulty / token analysis | **New** analysis + pack builders; reuse eval & `_core` | `rebuttal/datasets/` + `rebuttal/evaluation_exp/` |
| 4 Parametric n + budget sweeps | Small in-place param edits + sweep driver | `scripts/build_dataset.py`, `chtc/train_ppo.sh`, driver in `rebuttal/` |
| 6 PPO 0.5B/3B all variants | Reuse trainer + small tokenizer fix and batch driver | `chtc/submit_train_ppo.sh`, `rebuttal/training_exp/submit_ppo_size_sweep.sh` |
| 7 Training-free budget-forced base | **Pure reuse** — existing eval knob | `chtc/submit_eval.sh` |
| 8 Other families (deepseek/llama) | Reuse if arch supported; smoke-test first | `chtc/` (stretch) |

---

## Repo facts this plan relies on (verified)

- **Quiz prompt template** = `INSTRUCTION` constant + `build_prompt_content()` in
  `scripts/build_dataset.py:59-78`. It has **no** "concise / shared 512-token budget" text — budget today is
  only a generation-length cap. The only budget-in-prompt mechanism is `L1_PROMPT_TEMPLATE = "Think for {n_gold} tokens."`
  (`build_dataset.py:88`) injected via the `extra_instruction` channel.
- **Quiz size `n=5` is hardcoded**: `QUIZ_SIZE = 5` is a **module global** read inside `build_quiz`
  (`build_dataset.py:66`; used at :383, :387, :388, :416, :430, :431); quizzes are consecutive blocks of 5. Score-time N is
  derived from **`len(ground_truths)`** (`quiz.py` reads `extra_info["ground_truths"]` → `_core.score_questions`, and
  `_core.py:323` sets `nq = len(ground_truths)`) — the `extra_info["num_questions"]` field is **never consumed** by reward or
  eval, so any `n` works at score time as long as `ground_truths` has `n` entries. Only the *builder* fixes 5. (Verified: `QUIZ_SIZE`
  appears nowhere outside `build_dataset.py`; budgets are keyed on variant×dataset, not on `n`.)
- **Quiz parquet schema**: top-level `data_source, prompt, ability, reward_model, extra_info`;
  `extra_info` = `answers` (N raw solutions), `ground_truths` (N boxed answers), `num_questions`,
  `original_indices` (source single-row ids, e.g. `[0,1,2,3,4]`), `questions` (N texts), `quiz_index`.
  `reward_model` carries both `ground_truths` (list) and `ground_truth` (json-string). Single↔quiz linkage is
  fully reconstructible via `original_indices` + the sidecar `question_mapping.json` (`build_dataset.py:427-438`).
- **Difficulty**: gsm8k has **no native label**. Structural signals available from `extra_info["answer"]`/
  `["question"]`/`reward_model["ground_truth"]` = answer magnitude, operation count, operand digit-length,
  question length (calc-annotation/line counts ≈ step-count, which reviewers rejected — avoid). We use
  **empirical base-model solve-rate** as the label of record. (math12k *does* have native MATH `level` but
  `build_dataset.py:14-17` discards it — not needed since item 3 is gsm8k-only.)
- **Training entrypoint**: `python -m verl.trainer.main_ppo` (PPO & GRPO). **Eval**:
  `python -m verl.trainer.main_generation_server` (vLLM, greedy `temperature=0`, `n=1`) → `rollout_<variant>.parquet`
  (raw `responses` column only) → `scripts/compute_eval_metrics.py` → `_metrics.json` + `_per_prompt.csv`.
  Quiz `_per_prompt.csv` = `idx,char_len,token_len,n_correct,n_questions,per_q,strategies` where `per_q` is a JSON
  list of `(pred,gt_raw,correct,strategy)` per question — **per-question correctness is stored; per-question tokens are NOT**.
- **`submit_eval.sh` true signature** (positional): `submit_eval.sh <run-name> <single|quiz> <model_or_ckpt> [dataset] [resp_len] [n_gold_budget]`
  → `$1`=run-name, `$2`=**variant**, `$3`=model, `$4`=dataset, `$5`=resp_len, `$6`=budget (`submit_eval.sh:32-37`). A `.tar.gz`
  model arg is merged from `/staging/.../checkpoints/`; a bare HF id is used directly (`eval.sh:89` vs `:190-192`).
- **`submit_eval.sh` has a hardcoded dataset whitelist** (`submit_eval.sh:43-46`): only `gsm8k|math12k|math500|svamp|*_l1`
  pass; **any new dataset name (`gsm8k_strongprompt`, `gsm8k_pack_*`, `gsm8k_shuffled`) is rejected before eval.sh runs**.
  `eval.sh` itself keys purely off the staging path (`eval.sh:195,202`), so the fix is either add the new names to the
  whitelist at `submit_eval.sh:44` **or** bypass the wrapper with `condor_submit eval.sub dataset=<name> …`. **Not code-free.**
- **Eval budget is already a knob**: `EVAL_RESP_LEN`/4th arg to `chtc/eval.sh` → `RESP_LEN` (auto-shrinks prompt to
  keep `PROMPT_LEN+RESP_LEN ≤ 4096`, `eval.sh:250-259`), surfaced as `submit_eval.sh` 5th arg. "No budget" = set it near
  `4096 − PROMPT_LEN` (keep it **strictly < 4096**, else the prompt cap goes ≤0). Eval loads `test.parquet` (basename set at
  `eval.sh:200`, path built at `:202`); there is **no split knob** — loading `train.parquet` requires the new `EVAL_SPLIT` (Phase C 2b).
- **Eval outputs**: `rollout_<variant>.parquet` (raw `responses`), `rollout_<variant>_metrics.json`,
  `rollout_<variant>_per_prompt.csv`. Quiz `n_questions` = `len(ground_truths)` actually loaded, not the row's `num_questions` field.
- **CHTC trio pattern** to copy for any new job: `submit_X.sh` (parses CLI, stages inputs, `condor_submit X.sub key=val`)
  → `X.sub` (`initial_dir=$(results_dir)`, `arguments = $(a) $(b) …`) → `X.sh` (untar repo from `/staging`, pip install,
  run python). Sweep reference = `chtc/submit_eval_matrix.sh` (env-list axes, nested loops, idempotent skip, `DRY_RUN=1`).
  Datasets live at `/staging/$CHTC_USER/datasets/<name>/<variant>/{train,test}.parquet`; checkpoints at
  `/staging/$CHTC_USER/checkpoints/<tarball>.tar.gz`. **No SFT trainer / TRL usage exists anywhere.**

---

## Shared new utility (built once, used by items 1, 3, 7)

**`rebuttal/evaluation_exp/analyze_per_question_tokens.py`** — the missing measurement.
Runs **offline** on any existing `rollout_quiz.parquet` (raw `responses` preserved) + its `_per_prompt.csv`
(per-question correctness) + optional difficulty labels. For each quiz response it:

1. segments into per-question spans using **`_core.find_anchors_partial(response, num_questions)`** — which returns each
   question's anchor **start offset** (or `None` if unanswered), `_core.py:281-297` — and slices the response between
   consecutive *found* anchors. **Important (audit correction):** `_core.score_questions()` **cannot** be reused for
   segmentation — it returns only `QuestionScore(score, pred, strategy)` with **no span/offset field** and keeps spans
   internal. So the utility does its **own** slicing from `find_anchors_partial` offsets (regex-only; no `math_verify`, no
   verl). It must explicitly handle: (a) the **preamble** before Q1's anchor (bucket it separately — it belongs to no
   question), and (b) questions whose anchor is `None` (assign 0 tokens / mark unanswered). Pure-anchor slicing matches
   `score_questions`' internal spans only in the fully-anchored case; partial/missing-middle rollouts diverge (score_questions
   re-subdivides by `\boxed{}`), which is acceptable for a token-allocation view but must be stated.
2. tokenizes each span with the Qwen2.5-Math tokenizer, **hardcoded** `Qwen/Qwen2.5-Math-1.5B-Instruct` via
   `tok.encode(text, add_special_tokens=False)` (same load path as `quiz_lp.py:48-70`; identical call to `compute_eval_metrics.py:163`
   so counts are comparable);
3. emits a tidy table: one row per `(quiz_idx, position i, difficulty, correct, token_count)`, plus a per-quiz `preamble_tokens` bucket.

This single output powers item 3b (easy-vs-hard at fixed position), 3c (pack token allocation), and 3d
(length conditional on correctness). No re-generation required — reuses artifacts already on disk. Read the **raw `responses`
column** and **never** apply the single-variant `_truncate_at_hallucinated_question` (it only runs for `variant==single`,
`compute_eval_metrics.py:160-161`; applying it to quiz would delete everything after Q1).

> **Checkpoint:** commit this utility on its own — Phases A/B/C all depend on it.

---

## Phase A — Quick reuse baselines (items 1, 6, 7)

### Item 6 — PPO 0.5B/3B, all variants (lp / single / quiz) → launch first (long-running)
`chtc/submit_train_ppo.sh` takes `<run> <single|quiz> [n-gpus] [dataset] [lp-alpha] [model] [seed]`;
model is a free-form HF id, lp is `lp-alpha>0`. Launch 0.5B and 3B across single, quiz, and single-lp.

**Implementation note:** standard single/quiz rewards score correctness and do not tokenize responses. LP rewards must count
response tokens. `train_ppo.sh` already resolves the selected model to a local snapshot and exports it as `LP_TOKENIZER`;
`single_lp.py` honored that override, but `quiz_lp.py` still hardcoded the 1.5B Math tokenizer. Item 6 fixes `quiz_lp.py` to
use `LP_TOKENIZER` too, so every LP run counts with the tokenizer belonging to its selected policy model.

`rebuttal/training_exp/submit_ppo_size_sweep.sh` is the thin six-job driver (0.5B/3B × single/quiz/single-lp), kept out of
core `chtc/`. Preview with `DRY_RUN=1 bash rebuttal/training_exp/submit_ppo_size_sweep.sh`; submit by dropping `DRY_RUN=1`.

**Output naming — the one thing to get right (no code change to `chtc/`; just discipline in the run-name).**
Each run touches three places, keyed differently:

| Artifact | Path | Keyed on | Overwrite behaviour |
|---|---|---|---|
| Checkpoint tarball | `/staging/$CHTC_USER/checkpoints/` | algo + variant + run-name + dataset + **model** + lp + [l1] + seed (`chtc_ckpt_tar_name.sh:54`) | Name = `ppo-{variant}-{run}__{dataset}__{model_slug}[__lp{α}][__l1{mode}][__s{seed}]`. The **72-char-capped `model_slug`** (`chtc_ckpt_tar_name.sh:32-33`) is what guarantees 0.5B/3B/1.5B don't collide. **No skip guard** — an identical full name is silently overwritten by `tar -czf` (`train_ppo.sh:611-618`). `__lp` only if α>0; `__l1` only if l1-mode≠off (off for item 6); `__s` only if seed≠42. |
| Logs | `chtc/logs/{run-name}/job.{log,out,err}` | **run-name ONLY** (`submit_train_ppo.sh:72`, `train_ppo.sub:27-29`) | Reusing a run-name **clobbers the prior run's logs**, even across different model sizes/variants. |
| Head-node results dir | `chtc/results/{run-name}/` | **run-name ONLY** (`submit_train_ppo.sh:71`) | Just holds `.env`+script copies (real ckpt is tarred to staging from the execute node and deleted); harmless but shared if run-name repeats. |

**Issue to address:** the model size and variant live only in the *checkpoint* name, but `logs/` and `results/` are keyed on the
run-name alone — so a size/variant discriminator that isn't also in the run-name keeps checkpoints separate while silently
merging logs. **Fix = put every discriminator into the run-name itself** (matches the existing `qwen-ppo-single-s123` convention
at `submit_train_ppo.sh:27`). No edit to `chtc/` scripts is required — this is a naming convention, not a code change.

Recommended run-names (each unique in checkpoint **and** logs/results):

| Run-name | variant | lp-alpha | GPU tier |
|---|---|---|---|
| `qwen05-ppo-single` | single | 0 | 40GB (default) |
| `qwen05-ppo-quiz` | quiz | 0 | 40GB |
| `qwen05-ppo-single-lp03` | single | 0.3 | 40GB |
| `qwen3b-ppo-single` | single | 0 | **2 × 80GB** (`QWEN3B_N_GPUS=2`, `GPU_MEM_MB=80000`) |
| `qwen3b-ppo-quiz` | quiz | 0 | **2 × 80GB** |
| `qwen3b-ppo-single-lp03` | single | 0.3 | **2 × 80GB** |

(Add `qwen05-ppo-quiz-lp03` / `qwen3b-ppo-quiz-lp03` if a length-penalized *quiz* is also wanted.)

**Before firing — confirm two things:**
1. **Exact HF ids.** `Qwen2.5-Math-Instruct` ships **only 1.5B and 7B** — there is no Math 0.5B/3B. The 0.5B/3B are almost
   certainly the general `Qwen/Qwen2.5-0.5B-Instruct` / `Qwen/Qwen2.5-3B-Instruct`; whatever id is passed becomes the slug
   verbatim, and a non-Math base has a different chat template (`train_ppo.sh:506` deliberately uses `-Instruct`).
2. **3B needs 2 × 80GB cards by default.** The measured 1.5B PPO peak is already ~76 GiB on one 80GB A100
   (`train_ppo.sh`'s memory-tier notes), and PPO co-locates actor, critic, reference, and rollout models. Doubling the
   parameters on one card is not a safe launch. The sweep therefore defaults `QWEN3B_N_GPUS=2`; `GPU_MEM_MB=80000`
   is a per-GPU floor enforced by `train_ppo.sub`. Both GSM8K batch configurations divide cleanly across two GPUs.
   The 0.5B runs remain on one 40GB GPU.

### Item 7 — Training-free budget-forced base → **pure reuse**
Eval the base model on quiz at a hard 512 cap (the same budget RL trained under), to show RL adds more than a cap.
**Correct arg order** (`$2` is variant, not model): `submit_eval.sh <run-name> quiz <base-model-id> gsm8k 512` (5th arg = `EVAL_RESP_LEN=512`).
Repeat with `math12k`. Both use whitelisted dataset names, so this is genuinely code-free. Optionally also a
budget-*in-prompt* version using the item-1 builder's budget mode.

### Item 1 — Prompt-only strong-prompt format-compliance baseline
Eval **Base / PPO-Single / GRPO-Single** on quiz format with a strong instruction
("Answer all N questions concisely, in order, using exactly `Question i: \boxed{answer}`; stay within the shared 512-token budget").
- **New (small):** `rebuttal/datasets/make_prompt_variant.py` — re-authors the deleted `rewrite_single_prompts.py`
  idea, generalized to quiz. Reads an existing quiz `test.parquet`, rewrites **only the `prompt` column** from
  `extra_info["questions"]` using a local `build_prompt_content` that **matches the exact signature/layout** of
  `build_dataset.py:69-78` (positional `questions` list + keyword-only `extra_instruction`, same header + blank-line before the
  `Question i:` blocks) plus a `STRONG_INSTRUCTION` / `BUDGET_INSTRUCTION` injected via the `extra_instruction` channel (the same
  slot L1 uses); every other column/row order untouched. Emits under a new dataset name:
  `rebuttal/datasets/out/gsm8k_strongprompt/quiz/test.parquet`. (Because it only rewrites `prompt`, all other columns — incl.
  `reward_model` with its `style` key — are preserved automatically.)
- Stage it, **add `gsm8k_strongprompt` to the whitelist at `submit_eval.sh:44`** (or use `condor_submit eval.sub` directly), then eval
  with the **correct arg order**: `submit_eval.sh <run> quiz <ckpt-or-base> gsm8k_strongprompt 512`.
- Read out format compliance from the existing `_metrics.json` `scoring_strategy_counts` + accuracy, and per-question
  behaviour from the shared analysis utility.

**Phase A deliverables:** `rebuttal/datasets/make_prompt_variant.py`; copy-paste CHTC launch blocks for items 6/7/1;
the shared analysis utility applied to the resulting rollouts.

---

## Phase B — Position, difficulty, and per-question tokens (item 3, gsm8k only)

### 3e — Difficulty labels via **empirical base-model solve-rate**
- Generate K≈8 samples per gsm8k **single** train question with the base model. `eval.sh`'s generation is hardcoded greedy
  (`rollout.n=1`, `temperature=0`, `do_sample=False`, `eval.sh:286-292`) but these are plain CLI overrides, so a copy can flip
  exactly three keys: **`rollout.n=8`, `rollout.do_sample=True`, `rollout.temperature=0.8`** (`do_sample=True` is required — temp
  alone may still decode greedily). Add as `rebuttal/datasets/gen_single_samples.sh`, a copy of the `eval.sh` generation block
  that **loads `train.parquet`** (change `TEST_BASENAME` + the `/staging` path; do **not** rely on the not-yet-added `EVAL_SPLIT`
  knob — that's Phase C) and stage `datasets/gsm8k/single/train.parquet` (7473 rows, present locally). *(smoke_vllm.py is not
  reusable here — it's hardwired to the streaming-quiz format; a standalone K-sampler would be new code, so the eval.sh copy is
  the cheaper route.)*
- **⚠ Verify the multi-sample output shape first.** With `rollout.n=8` the rollout parquet may store 8 responses per row (a
  list) or 8×rows; `scripts/compute_eval_metrics.py` **cannot** be reused (its `_to_text` reads only `str(x[0])`, silently
  dropping 7 of 8). Inspect the actual parquet, then write the reducer accordingly.
- `rebuttal/datasets/label_difficulty_gsm8k.py`: score each sample with `_core.score_questions(response, [str(gt)])` (response
  first, ground_truths a **list**; N=1 handled at `_core.py:330-336`), reduce to **per-question solve-rate** = (#correct)/K →
  difficulty bins (e.g. easy ≥ 0.75, hard ≤ 0.25), keyed by single-row `index`. Write
  `rebuttal/datasets/out/gsm8k_difficulty.parquet`. Also compute the cheap structural signals as a correlation/robustness
  column (defensive against reviewers), but solve-rate is the label of record. *(Scale: 7473×8 ≈ 59.8k generations — the
  longest Phase B step, ~a few GPU-hours; trim single `RESP_LEN` below 2048 to speed it up.)*

### 3a/3b/3c — Controlled packs & order shuffles
`rebuttal/datasets/build_controlled_packs.py`: reads `datasets/gsm8k/single/test.parquet` + difficulty labels, groups
single questions into quiz rows in the **exact existing schema**, for these packs:
- **order-shuffled** quizzes (3a): same 5 questions, randomized within-quiz order (fixed seed);
- **fixed-position contrast** (3b): all-easy vs all-hard occupying, e.g., only position Q2 with controlled fillers;
- **known mixtures** (3c): `EEEEE`, `HHHHH`, `EHEHE` (3E2H), etc.

**Schema requirements this greenfield row-builder MUST honour (audit-verified):**
- `reward_model` needs **three** keys: `{"style":"rule", "ground_truths":[…list…], "ground_truth": json.dumps([…])}`. Don't drop
  `style`, and don't omit `ground_truth` as "unused" — verl passes it positionally into `compute_score`, so a missing key breaks
  the dataset load even though `quiz.py` scores from `ground_truths`.
- `extra_info` needs all six keys: `answers, ground_truths, num_questions, original_indices, questions, quiz_index`.
- **Apply `_sanitize_text` (mirror `build_dataset.py:390`) to question text.** The on-disk single parquet still has
  **un-sanitized** text (curly apostrophe U+2019, e.g. "Janet's"), whereas the canonical quiz parquet was re-sanitized; reading
  single `extra_info["question"]` verbatim would make pack questions differ token-wise from canonical quizzes — reintroducing the
  exact single-vs-quiz tokenization confound the codebase eliminated.
- Key difficulty labels on single `extra_info["index"]`, and write `original_indices` to match it (for gsm8k, positional row-id ==
  `index` since no rows were skipped). `data_source` can be any string — reward/eval don't dispatch on it — keep the
  `_quiz_matched` suffix only so verl's val-core metric buckets stay separate.

Emit each as its own dataset name (`gsm8k_pack_5E`, `gsm8k_pack_EHEHE`, `gsm8k_shuffled`, …); each needs adding to the
`submit_eval.sh:44` whitelist (or `condor_submit eval.sub` directly), then eval at the shared budget.

### 3b/3c/3d — Analysis
Run `analyze_per_question_tokens.py` (shared utility) on each pack's rollout, joined to difficulty labels, to produce:
token-by-position, token-by-difficulty-at-fixed-position, token-by-pack-mixture, and the 2×2
length-conditional-on-correctness table (correct/incorrect × easy/hard). Plots/CSVs land in `rebuttal/evaluation_exp/out/`.

**Phase B deliverables:** `gen_single_samples.sh`, `label_difficulty_gsm8k.py`, `build_controlled_packs.py`,
`analyze_per_question_tokens.py`, + launch blocks.

---

## Phase C — SFT format/conciseness baseline (item 2)

> **⚠ Pin the verl SFT contract BEFORE writing any Phase C code.** verl is not vendored (cloned at job start,
> `train_ppo.sh:162-166`), so the SFT entrypoint, launcher, and dataset schema are **unverifiable from this repo** and must be
> confirmed on CHTC first: `python -m verl.trainer.fsdp_sft_trainer --help` (and inspect `verl/utils/dataset/sft_dataset.py`).
> The builders' output schema depends on the answer. (Also: `train_ppo.sh:164` clones `verl-project/verl` while `eval.sh:71`/README
> use `volcengine/verl` — confirm which mirror resolves before copying the clone step.)

### SFT datasets — schema is **TBD-pending-verl-config**
verl's `SFTDataset` keys on `data.prompt_key`/`data.response_key` (or a multiturn `messages` field), version-specific. Note the
existing quiz `prompt` column is a **chat messages list** `[{"role":"user","content":…}]`, and **no parquet has a response
column** — so "reuse the existing quiz prompt" is **not drop-in**; the builder must match whatever `SFTDataset` expects (plain
string vs chat-list vs messages).
- **2a Direct-answer (no reasoning):** `rebuttal/datasets/build_sft_direct.py` — from `datasets/gsm8k/quiz/train.parquet`,
  target = `"Question 1: \boxed{gt1}\n…\nQuestion 5: \boxed{gt5}"` built by wrapping each `extra_info["ground_truths"]` entry (raw,
  not pre-boxed — `build_dataset.py:415`) in `\boxed{}`. Emit in the pinned SFT schema.
- **2b COT from base train-rollouts:** the quiz **train parquet already exists** (`gsm8k/quiz/train.parquet`, 1494 rows) — what's
  missing is a base-model *rollout* on it.
  - Small in-place knob: add `EVAL_SPLIT` (default `test`) to `chtc/eval.sh` so `TEST_BASENAME` can resolve to `train.parquet`
    (the basename/path logic is `eval.sh:197-202`) — the only change to existing code here.
  - Generate base rollouts on gsm8k quiz **train** under the 512 budget, then `rebuttal/datasets/build_sft_cot.py` filters to
    examples that (i) answered all 5, (ii) all (or ≥4) correct via `_core.score_questions`, (iii) total ≤512 tokens → keep the
    rollout text as the SFT target.
- **⚠ Chat-template + masking (RISKY):** Base/PPO/GRPO are all evaluated *through the model's chat template* with prompt-token
  masking. For an apples-to-apples baseline, `fsdp_sft_trainer` must wrap prompt+target in the **same** chat template and compute
  loss on the response only. Confirm this is on; the builder must emit the assistant turn in the exact surface form the eval
  anchor expects (`Question i:` labels + `\boxed{}`), or the format-compliance comparison is contaminated.

### SFT trainer (greenfield, verl `fsdp_sft_trainer`)
`rebuttal/training_exp/{submit_train_sft.sh, train_sft.sub, train_sft.sh}` — new trio mirroring the PPO trio, BUT:
- **Launch with `torchrun`, not bare `python -m`.** `main_ppo`/`main_generation_server` bootstrap Ray internally; the FSDP SFT
  trainer is a `torchrun`/FSDP entrypoint that needs `RANK`/`WORLD_SIZE` set. Use
  `torchrun --standalone --nnodes=1 --nproc_per_node=${N_GPUS} -m verl.trainer.fsdp_sft_trainer …` (confirm exact form from `--help`).
- **Add an import pre-flight guard** in `train_sft.sh` (mirroring `train_ppo.sh:496-500`): `python -c 'import verl.trainer.fsdp_sft_trainer'`
  so a missing/renamed module fails fast before a GPU slot is burned.
- Checkpoint tar naming reuses `chtc/chtc_ckpt_tar_name.sh` — call `chtc_ckpt_tar_basename sft "${VARIANT}" "${RUN_NAME}" "${DATASET}" "${ORIG_MODEL_PATH}" 0 "${SEED}" off`
  (algo is a free-form `$1`; pass `lp_alpha=0` so no spurious `__lp` suffix).
Then eval the SFT model with `submit_eval.sh` on quiz (512, correct arg order) to compare conciseness/accuracy vs Base and RL.

**Phase C deliverables:** `build_sft_direct.py`, `build_sft_cot.py`, the SFT trio, one-line `eval.sh` split knob, launch blocks —
**gated on** confirming the verl SFT `--help` contract first.

---

## Phase D — Parametric n + budget sweeps (item 4, later)

- **Make quiz-`n` a knob (in place):** add `--quiz-size N` (default 5) to `scripts/build_dataset.py` and **thread it into
  `build_quiz`** (currently reads `QUIZ_SIZE` as a module global at all 7 sites — pass `args.quiz_size` in, don't just define the
  CLI arg). Score-time N follows `len(ground_truths)` automatically, so no reward change. Build quiz datasets for n=2,3,10 —
  **each must ship BOTH `train.parquet` AND `test.parquet`** or the job aborts (`train_ppo.sh:295-307` hard-errors on a missing
  split; `val_before_train=True`).
- **Train PPO quiz n=2,3 (in place):** add an optional `TRAIN_RESP_LEN` override env to `chtc/train_ppo.sh` — insert
  `RESP_LEN="${TRAIN_RESP_LEN:-$RESP_LEN}"` after the variant×dataset `case` blocks close (budgets set at `:320-324` single /
  `:368-372` quiz, before the echo at `:380`); it propagates to `data.max_response_length`, `rollout.response_length`, and LP_T.
  Note this covers **only `RESP_LEN`** — `PROMPT_LEN` stays hardcoded (fine, since n=2,3 have shorter prompts than the 1536 cap;
  n=10 is eval-only). Launch via existing `submit_train_ppo.sh` pointing at the n=2/n=3 datasets.
- **Eval sweeps (reuse):** eval the n=5-trained model on n=2,3,10 test parquets, each at (a) 1024 and (b) no-budget
  (`EVAL_RESP_LEN ≈ 4096 − PROMPT_LEN`) via the existing `submit_eval.sh` budget arg. Then n=5 × budget {512,1024,2048} for
  gsm8k **and** math12k. A `rebuttal/evaluation_exp/submit_n_budget_matrix.sh` (copy of `submit_eval_matrix.sh`'s
  env-list/nested-loop/idempotent structure) drives the cross product.

---

## Phase E — Other model families (item 8, stretch)

DeepSeek / Llama are free-form HF ids, so the train/eval trios accept them; risk is verl v0.7.0 + vLLM arch support and
per-family chat templates. **Smoke-test first**: base-eval each on the existing gsm8k quiz parquet before committing training.
Note `quiz_lp.py:48-70` hard-loads the Qwen2.5-Math tokenizer — LP variants would need that parametrized for other families;
plain single/quiz variants are unaffected. Time-permitting only.

---

## Execution & workflow conventions

- New parquets are built **locally** into `rebuttal/datasets/out/…`, then transferred to
  `/staging/$CHTC_USER/datasets/<name>/<variant>/` — CHTC submits and `scp`/`ssh` go out as **copy-paste blocks** to run
  by hand, not auto-executed.
- Commits are made by hand (not automated). Suggested: a dedicated `rebuttal` branch off the current work.
- All new sweep drivers reuse the idempotent-skip + `DRY_RUN=1` idiom from `submit_eval_matrix.sh` so re-runs are safe.
- Suggested checkpoints: after the shared analysis utility, then at each phase boundary (A / B / C).

## Verification

- **Builders**: after each dataset builder, assert the emitted parquet matches the canonical schema — top-level 5 cols,
  `reward_model` has `style`+`ground_truths`+`ground_truth`, `extra_info` has all six keys, and `ground_truths`/`num_questions`/
  `original_indices` lengths agree. Round-trip one row and print its prompt. **Also assert question text is `_sanitize_text`-clean**
  (no U+2019 curly apostrophes) so packs stay token-identical to canonical quizzes.
- **Prompt variant (item 1)**: diff old vs new `prompt` for row 0 to confirm only the instruction changed.
- **Analysis utility**: on a known rollout, confirm `sum(per-question tokens) + preamble_tokens ≤ whole-response token_len` from
  the existing `_per_prompt.csv` (it's `≤`, **not** `≈`: text before Q1 and any unanchored-question text live outside every span,
  and independent per-span tokenization drops boundary merges). Confirm per-question `correct` matches `per_q[i][2]` after `json.loads`.
- **SFT**: run `scripts/test_rewards.py`-style pre-flight on a few SFT targets; train a tiny smoke run (few steps) before the
  full job; then eval and compare accuracy + `token_length.mean` against Base/RL in `results/`.
- **End-to-end**: each phase ends by running the shared analysis + `compare_all_rollouts.py` to regenerate the
  accuracy / avg-token tables for the rebuttal.

---

## Progress tracker

| Phase | Item(s) | Status | Checkpoint (commit) |
|---|---|---|---|
| Shared utility | per-question tokens | ☐ not started | |
| A | 1, 6, 7 | ☐ not started | |
| B | 3 | ☐ not started | |
| C | 2 | ☐ not started | |
| D | 4 | ☐ later | |
| E | 8 | ☐ stretch | |
