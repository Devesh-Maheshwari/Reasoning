# Dynamic Reasoning

**RL fine-tuning of a small math LLM under a tight reasoning-token budget.**
We ask: if you train a model to solve **5 GSM8K questions inside the same
token budget it normally uses for 1**, does it learn to reason more
efficiently — and does that efficiency carry over (or destroy) its
single-question performance?

Base model: `Qwen/Qwen2.5-Math-1.5B-Instruct`.
Algorithms: PPO and GRPO (via [verl](https://github.com/volcengine/verl)).
Compute: UW–Madison CHTC (HTCondor, 1× A100 per job).

---

## The research question

For a math reasoning model, the natural unit of "thinking" is tokens. A
typical Qwen2.5-Math chain-of-thought on a GSM8K problem runs ~300
tokens. If we force the model to answer **5** questions inside a single
prompt with a **512-token** response budget — about 100 tokens per
question, ~3× tighter than its comfortable working length — two things
can happen during RL fine-tuning:

1. **The model learns to compress** its reasoning, finding shorter
   correct paths, and this generalizes back to single-question prompts.
2. **The model collapses**: token pressure forces it to skip steps,
   accuracy tanks, and the policy degrades on its original task.

We instrument both possibilities. Each trained checkpoint is evaluated
on **both** the single-question test set (1319 problems) and the
matched 5-question quiz test set (263 quizzes covering 1315 of the
same problems), so format and policy effects can be separated.

A secondary question is which RL algorithm handles the budget pressure
better — vanilla PPO (single rollout per prompt, learned critic) or
GRPO (8 rollouts per prompt, group-relative advantage, no critic).

---

## Experimental setup

### The two prompt formats

| Format     | Prompt                                                            | Response budget | Questions / prompt |
|------------|-------------------------------------------------------------------|----------------:|-------------------:|
| **single** | One GSM8K problem, plain instruction-following format.            |        2048 tok |                  1 |
| **quiz**   | 5 GSM8K problems concatenated, one `\boxed{...}` answer per Q.   |  **512 tok**    |                  5 |

The "matched" quiz test set groups the same 1315 GSM8K test questions
into 263 quizzes so single vs. quiz comparisons are apples-to-apples
(see `codebase/Documentation/MATCHED_COMPARISON_GUIDE.md`).

### The four training runs

All trained from the same base model on GSM8K-train, with a custom
verl `compute_score` reward (see `src/dynamic_reasoning/rewards/`).

| run            | algo | format | rollout n | response_length | reward                                    |
|----------------|------|--------|----------:|----------------:|-------------------------------------------|
| `ppo-single`   | PPO  | single |         1 |             512 | `rewards/single.py` (math_verify)         |
| `ppo-quiz`     | PPO  | quiz   |         1 |        **512**  | `rewards/quiz.py` (#correct in [0,5])     |
| `grpo-single`  | GRPO | single |         8 |             512 | `rewards/single.py` (math_verify)         |
| `grpo-quiz`    | GRPO | quiz   |         8 |        **512**  | `rewards/quiz.py` (#correct in [0,5])     |

The reward functions defend against Qwen's habit of producing multiple
`\boxed{...}` blocks at temperature 1.0 — they take the **last**
boxed answer (single) or the **i-th** boxed answer for question i
(quiz), and combine `math_verify` with a simple numeric fallback.

### Evaluation matrix

Five policies × two test formats = ten evaluation cells. All use
greedy decoding (temperature=0) and the same scorer used at training
time.

| policy            | what it is                                                   |
|-------------------|--------------------------------------------------------------|
| `base`            | `Qwen/Qwen2.5-Math-1.5B-Instruct`, no RL.                    |
| `π_single`        | base + PPO on single-question format.                        |
| `π_quiz`          | base + PPO on quiz format (token budget = 512).              |
| `π1_single`       | base + GRPO on single-question format.                       |
| `π1_quiz`         | base + GRPO on quiz format (token budget = 512).             |

---

## Results

Accuracy on GSM8K test (1319 single questions / 1315 questions across
263 quizzes), greedy decoding:

| policy            | single (1319) | quiz (1315) | Δ vs base, single | Δ vs base, quiz |
|-------------------|--------------:|------------:|------------------:|----------------:|
| `base`            |     **85.06** |   **63.19** |                 — |               — |
| `π_single`  (PPO) |         86.13 |       62.66 |             +1.07 |           −0.53 |
| `π_quiz`    (PPO) |         84.99 |       70.42 |             −0.07 |       **+7.23** |
| `π1_single` (GRPO)|         85.67 |       62.89 |             +0.61 |           −0.30 |
| `π1_quiz`   (GRPO)|     **86.20** |   **75.59** |         **+1.14** |     **+12.40**  |

(Numbers are `correct / total × 100`. Source files: `project_results/eval_results/eval-*-on-*/eval_*.json`.)

### Headline findings

1. **Quiz-format training transfers — and doesn't hurt single.**
   `π1_quiz` simultaneously sets the **best** single-question accuracy
   (86.20%) and the best quiz accuracy (75.59%). Training under tight
   per-question budget recovers efficiency that generalizes back to
   the easier single-question regime.
2. **GRPO > PPO under budget pressure.** On quiz, GRPO improves +12.4 pp
   over base; PPO improves only +7.2 pp. The 8-completions-per-prompt
   group baseline is decisive when the reward signal is dense
   ([0,5] integer count) and noisy.
3. **Single-format training does ~nothing.** `π_single` and `π1_single`
   essentially reproduce base accuracy — there's no headroom on
   single-question GSM8K for this model, which is why the budget-pressure
   experiment exists in the first place.
4. **Format alone costs ~21 pp** for the base model (85% → 63%). Most
   of that gap is closed by quiz-format training: `π1_quiz` narrows
   it to ~10 pp.

---

## Repo layout

```
Dynamic_Reasoning/
├── src/dynamic_reasoning/rewards/   verl-compatible reward functions
│       single.py                    last-\boxed{} math_verify + numeric fallback
│       quiz.py                      i-th \boxed{} per question, sum in [0,5]
│
├── codebase/                        Original experiment scripts (data prep, eval, analysis)
│   ├── Single-Question Pipeline/    GSM8K base preprocessing + rollout/eval shell
│   ├── Quiz Format Pipeline/        Matched 5-question quiz dataset builder + eval
│   ├── Utilities/                   Comparison + diagnostic scripts (3-way, pass/fail, repetition)
│   ├── Documentation/               In-depth guides (evaluation, matched comparison, fixes)
│   └── Optional/                    Reference PPO bash + analysis examples
│
├── chtc/                            HTCondor submit/exec scripts for CHTC
│   ├── README.md                    End-to-end CHTC workflow
│   ├── prepare_data.{sh,sub}        One-shot CPU job: build all 4 parquets onto /staging
│   ├── train_ppo.{sh,sub}           PPO trainer (variant: single|quiz)
│   ├── train_grpo.{sh,sub}          GRPO trainer (variant: single|quiz)
│   ├── eval.{sh,sub}                Single-checkpoint eval submitter
│   ├── run_eval_batch_interactive.sh   Batch all evals in one interactive GPU shell
│   └── transfer.sh                  Tar+rsync laptop → CHTC head node
│
├── scripts/                         Local analysis (run on laptop)
│   ├── compute_eval_metrics.py      per-prompt token length + accuracy CSV
│   ├── compare_two_rollouts.py      paired length/correctness comparison of two policies
│   │                                ("for prompt x, does π_quiz emit fewer tokens than π_single?")
│   ├── aggregate_evals.py           collect all eval_*.json into one table
│   ├── dump_wandb_metrics.py        export wandb run metrics to local parquet
│   └── test_rewards.py              pre-flight reward-fn sanity check (run before each train)
│
├── eval_outputs/                    Earlier base-model rollouts + 3-way summary jsons
├── project_results/eval_results/    The 10-cell evaluation matrix (eval-{policy}-on-{variant}/)
├── wandb_dump/                      Cached W&B run histories (training curves)
└── pyproject.toml                   Python 3.10–3.12; `pip install -e .[gpu]` for the train stack
```

The `codebase/` tree is the original notebook-style workflow (preserved
verbatim so reward/eval logic stays bit-for-bit comparable to the
baseline numbers). Newer infrastructure for CHTC, parametrised reward
functions, and cross-policy analysis lives under `src/`, `chtc/`, and
`scripts/`.

---

## Reproducing the experiment

### 0. Local install (laptop, for data prep + analysis)

```bash
cd Dynamic_Reasoning
pip install -e ".[dev]"
```

### 1. CHTC: one-time setup

```bash
cp chtc/.env.example chtc/.env       # CHTC_USER, HF_TOKEN, WANDB_API_KEY
./chtc/transfer.sh                   # tar repo → /staging/$CHTC_USER/Dynamic_Reasoning.tar.gz
```

### 2. Build all 4 parquets (single train/test + quiz train/test) on CHTC

```bash
ssh $CHTC_USER@ap2001.chtc.wisc.edu
cd ~/Dynamic_Reasoning/chtc
./submit_prepare_data.sh             # CPU job, ~5 min, writes to /staging/.../datasets/
```

### 3. Train the four policies

```bash
cd ~/Dynamic_Reasoning/chtc
./submit_train_ppo.sh   ppo-single-v1   single
./submit_train_ppo.sh   ppo-quiz-v1     quiz
./submit_train_grpo.sh  grpo-single-v1  single
./submit_train_grpo.sh  grpo-quiz-v1    quiz
```

Each writes a tarball to `/staging/$CHTC_USER/checkpoints/`; the basename includes **dataset**, **model slug**, and (for PPO with `lp_alpha>0`) **`__lp…`** so runs do not overwrite each other (see [chtc/chtc_ckpt_tar_name.sh](chtc/chtc_ckpt_tar_name.sh) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

### 4. Evaluate (each policy on both formats)

The fast path is the batch script — one interactive GPU slot, all 10
evals back-to-back:

```bash
condor_submit -i chtc/interactive.sub
# inside the interactive shell:
bash run_eval_batch_interactive.sh
```

Or one at a time with batch submits:

```bash
./submit_eval.sh eval-base-on-single   Qwen/Qwen2.5-Math-1.5B-Instruct  single
./submit_eval.sh eval-base-on-quiz     Qwen/Qwen2.5-Math-1.5B-Instruct  quiz
./submit_eval.sh eval-pi_quiz-on-quiz  ppo-quiz-ppo-quiz-v1__gsm8k__Qwen_Qwen2.5-Math-1.5B-Instruct.tar.gz quiz
# ... etc.
```

### 5. Analyze on the laptop

```bash
# pull results back from CHTC, then:
python scripts/aggregate_evals.py project_results/eval_results
python scripts/compare_two_rollouts.py \
    --a project_results/eval_results/eval-pi_quiz-on-single/rollout_single_per_prompt.csv \
    --b project_results/eval_results/eval-base-on-single/rollout_single_per_prompt.csv \
    --label-a pi_quiz --label-b base --variant single
```

`compare_two_rollouts.py` is the answer to *"does π_quiz emit fewer
tokens than base on the same prompt?"* — paired sign test + bootstrap
CI on per-prompt length difference.

---

## Key implementation notes

- **Reward function path must be absolute.** verl's Hydra changes
  CWD before the custom reward loads; a relative path silently falls
  back to the default scorer (which returns 0 for `\boxed{}` answers
  and gave us a day of wandb runs with reward=0). See the comment
  block in `chtc/train_grpo.sh` around `REWARD_PATH_ABS`.
- **Multi-`\boxed{}` defense.** At temperature=1.0, Qwen often
  produces several boxed answers ("let me try… actually…"). Both
  reward functions extract the **last** boxed block (single) or the
  **i-th** boxed block per question (quiz), not the first. This is the
  same convention used by the eval scorer.
- **FSDP merge before vLLM.** verl saves checkpoints as FSDP shards
  with no `config.json`. The eval pipeline runs `verl.model_merger`
  to produce HF-format weights before vLLM can load them. The batch
  eval script does this once per checkpoint and reuses across
  variants (see `chtc/run_eval_batch_interactive.sh`).
- **Quiz format originally suffered from repetition loops** (model
  stuck on "Question 1: …" until token cutoff). Fixed by tightening
  the prompt template and rebalancing prompt/response length —
  details in `codebase/Documentation/ISSUES_AND_FIXES.md`.

---

## What's next

- Length-distribution analysis: confirm `π1_quiz` actually emits
  shorter responses (not just more accurate ones) on single-question
  prompts. Run `scripts/compare_two_rollouts.py` on the cached
  per-prompt CSVs in `project_results/eval_results/`.
- Sweep `questions_per_quiz` ∈ {3, 5, 10} to map the
  budget-pressure → accuracy curve.
- Try the same recipe on a larger backbone (Qwen2.5-Math-7B) to test
  whether the budget-compression effect scales.

---

## Citation / context

This is a UW–Madison CS research project by Devesh Maheshwari
(`dmaheshwar22@cs.wisc.edu`). It builds on:

- [verl](https://github.com/volcengine/verl) — RL trainer, reward
  function plumbing, vLLM-based rollout server.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k) — the math
  reasoning benchmark.
- [Qwen2.5-Math-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct)
  — base model.
