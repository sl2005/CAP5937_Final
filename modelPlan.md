# TimeBlind model direction

## Current ground truth from this repo

- The active repo default baseline path is now:
  - **Molmo2-4B**
  - **32 fps**
  - **pairwise-margin**
- The old Molmo fps sweeps were initially misleading because `max_fps` was wired incorrectly in the Molmo path. That bug is fixed.
- Once the fps bug was fixed, fps **did matter** on the corrected 50-instance yes/no slice:
  - **4B** improved from `0.68 -> 0.82 I_Acc` when moving from `4 -> 32 fps`
  - **8B** moved less and did not clearly beat 4B
- On the **full public set**, the completed `Molmo2-4B @ 32 fps` run reached:
  - `Q_Acc = 0.7958`
  - `I_Acc = 0.6850`
- The strongest previously validated hidden-test-safer Molmo path is still the older swap-safe reranker result built on the old Molmo artifact:
  - `I_Acc = 0.6933`
- The rebuilt independent V-JEPA temporal artifact is complete, but **V-JEPA alone remains weak** and the fused lift is still small:
  - Molmo-only reranker: `I_Acc = 0.6933`
  - V-JEPA-only reranker: `I_Acc = 0.0467`
  - fused reranker: `I_Acc = 0.7000`

## What is already implemented

### 1. Safe Molmo baseline path

- `pairwise-margin` is implemented as the main safe pairwise decision policy
- long baseline runs now support checkpointing and resume
- the baseline wrapper defaults were switched to `Molmo2-4B @ 32 fps`

### 2. Temporal extraction + safe reranking

- the standalone temporal extractor was rebuilt and made resumable
- the full temporal artifact exists at:
  - `outputs/temporal/vjepa-temporal-full-r2/score_details.json`
- swap-safe reranking and frozen-feature fusion-head evaluation are already in place

### 3. Offline Gemini teacher pipeline

- a resumable offline teacher pipeline is implemented in:
  - `scripts/label_timeblind_with_gemini.py`
- it supports:
  - `key.env` / env-based API key loading
  - per-instance checkpoints
  - clean resume from partial teacher artifacts
  - compact structured pairwise labels
  - automatic fallback from the preferred model to a smaller Gemini model
- a starter teacher batch already exists for sample IDs `0..9`
- current blocker:
  - the key/account currently does **not** reliably allow the intended teacher workflow at the scale we want
  - so teacher distillation is **implemented but not presently the main active path**

### 4. Lightweight Molmo temporal attention adapter

A new lightweight adapter branch is now scaffolded around the current `Molmo2-4B @ 32 fps` baseline.

- core module:
  - `experiments/timeblind/molmo_temporal_adapter.py`
- feature extractor:
  - `scripts/extract_timeblind_molmo_temporal_features.py`
- grouped-CV trainer/evaluator:
  - `scripts/train_timeblind_temporal_adapter.py`
- Slurm entrypoints:
  - `scripts/slurm/run_timeblind_temporal_adapter_extract.sbatch`
  - `scripts/slurm/run_timeblind_temporal_adapter.sbatch`
  - `scripts/slurm/submit_timeblind_temporal_adapter.sh`

### Adapter design

- keep Molmo frozen
- extract Molmo `image_hidden_states`
- reshape them into **per-frame embeddings**
- use a small **question-conditioned temporal attention** module over frames
- score each trial with a shared head
- form the final pair decision as:
  - **left trial score - right trial score**

That keeps the adapter lightweight and makes the pairwise decision path naturally **swap-safe**.

## Current live temporal adapter run

The first full temporal adapter chain has already been submitted:

- extraction job: `29656430`
- dependent grouped-CV adapter job: `29656431`

Expected runtime once started:

- extraction: roughly **8-12 hours**
- grouped-CV adapter eval: roughly **1-3 hours**

## What has changed strategically

Earlier guidance in this file assumed:

- `1 fps` remained the safer default
- teacher distillation was the highest-upside immediate move
- temporal attention was still a future architectural idea

The current repo state is more specific:

1. **The user-chosen operating baseline is now `Molmo2-4B @ 32 fps`.**
2. **The offline teacher path exists, but quota/access makes it unreliable right now.**
3. **The lightweight temporal adapter is now the main open/local next improvement branch.**

## Best current interpretation

### What is strongest right now

- safest previously validated hidden-test-oriented result:
  - old Molmo swap-safe reranker (`I_Acc = 0.6933`)

### What is currently deployed by default

- user-directed default operating path:
  - `Molmo2-4B @ 32 fps + pairwise-margin`

### What is most promising to improve next without depending on Gemini

- **frozen Molmo temporal attention adapter**

Why this is the best active branch now:

- it uses the already-chosen `4B @ 32 fps` visual evidence
- it avoids relying on weak V-JEPA-only signal
- it does not require a reliable closed teacher account
- it preserves a much lower overfitting risk than broad Molmo finetuning

## What still should not be prioritized yet

### 1. Full backbone finetuning

Still too risky for this benchmark size.

### 2. Broad high-rank DoRA

Still not first. It makes more sense only after:

- stronger temporal supervision
- a better adapter signal
- or a larger synthetic / teacher-distilled training set

### 3. Fusion-head retraining from the current weak temporal branch

Still blocked.

The current V-JEPA temporal signal is not strong enough on its own to justify making fusion-head retraining the main path.

## Highest-value next steps

### Track A: finish the temporal adapter evaluation

1. complete the submitted extraction + grouped-CV run
2. inspect:
   - overall `I_Acc`
   - yes/no vs multiple-choice behavior
   - `speed`, `duration`, `order_alignment`, `state_change`
3. compare directly against:
   - `Molmo2-4B @ 32 fps + pairwise-margin`
   - old swap-safe Molmo reranker baseline

### Track B: if the adapter helps, strengthen it carefully

- try a slightly larger hidden size
- try fewer / more retained frames
- try stronger question conditioning
- try adding Molmo margin as an explicit scalar feature (already supported in the current design)

### Track C: if the adapter is flat, switch to better temporal sampling before any larger tuning

The next move should be:

- sparse multi-clip temporal coverage
- not blindly increasing fps further
- not unfreezing the whole vision backbone

### Track D: keep the Gemini teacher path ready, but secondary

If the account situation improves, resume teacher collection and use it to supervise:

- pair winner
- confidence margin
- temporal category

Then use that to train the temporal adapter more effectively.

## Bottom line

- **Current default baseline:** `Molmo2-4B @ 32 fps + pairwise-margin`
- **Current strongest previously validated safe result:** old Molmo swap-safe reranker (`I_Acc = 0.6933`)
- **Current temporal branch to push next:** lightweight frozen Molmo temporal attention adapter
- **Current teacher status:** implemented, resumable, but not dependable enough right now to be the main path
- **Current V-JEPA status:** usable as a reference temporal branch, but still too weak to center the strategy around


-**IGNORE**
but the clean version is:

Molmo2-4B @ 32 fps -> temporal attention adapter features -> swap-safe
reranker

The important nuance is that pairwise-margin should not be a separate final
stage after the reranker. It is better treated as:

 - the baseline Molmo decision signal
 - a source of per-trial margins/features
 - or the fallback baseline

Then the swap-safe reranker becomes the final decision layer.

So the best formulation is:

 1. Molmo2-4B @ 32 fps produces raw candidate scores.
 2. Compute the usual positive-vs-negative margin for each trial.
 3. The temporal attention adapter adds a temporal score from frozen Molmo 
frame features.
 4. The swap-safe reranker combines:
  - Molmo margin
  - temporal adapter score
  - optional question/context features
 5. Final prediction is made pairwise, so swapping left/right only flips 
the sign, not the judgment.

So conceptually: yes.
But operationally, I would describe it as:

Molmo2-4B 32 fps + temporal adapter + swap-safe reranker, with 
pairwise-margin as the baseline feature/fallback, not as another separate
decision layer on top.