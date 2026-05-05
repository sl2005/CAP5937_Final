# TimeBlind Challenge Summary

## What this challenge is

The **CV4Smalls 2026 TimeBlind Challenge** focuses on **fine-grained temporal video understanding**. It uses the **TimeBlind** benchmark to test whether a model can distinguish **paired videos that look nearly identical statically but differ in temporal structure**. Development happens on the public benchmark, while final rankings are computed on a **hidden test set**. The primary leaderboard metric is **Instance Accuracy (I-Acc)**.

At a high level, this is **not** a generic video QA challenge. It is a diagnostic benchmark built to answer a narrower question: **does the model actually understand time, or is it relying on static visual cues and language priors?**

## Why TimeBlind is different

TimeBlind is designed around two anti-shortcut ideas:

1. **Temporal minimal pairs**: each instance contains two videos with near-identical static content, but a different temporal pattern.
2. **Complementary questions**: the paired questions are constructed so the correct answer flips across the two videos, reducing language-only guessing.

This makes TimeBlind harder than standard video benchmarks that can often be partially solved from objects, scenes, or question priors alone.

The paper explicitly shows that shortcut baselines stay near chance:

| Setting | I-Acc |
| --- | ---: |
| Random chance | 6.3% |
| Single frame only | 4.5% |
| Language only | 1.5% |
| Shuffled frames / visual cue shortcut | 3.0% |

That is the main reason this benchmark matters: **solving it requires real temporal reasoning**.

## Benchmark structure

| Item | Details |
| --- | --- |
| Public benchmark size | **600** curated instances |
| Total trials | **2400** video-question pairs |
| Per logical instance | **2 videos + 2 complementary questions = 4 trials** |
| Question types | **yes/no** and **multiple choice (A/B)** |
| Typical video length | Mostly **0-15 seconds** |
| Typical question length | Mostly **under 30 words** |
| Data sources | **24.0%** internet retrieval, **57.7%** human recording, **18.3%** simulation |

Each dataset row in `TimeBlind/data.jsonl` contains:

- `index`
- `video_path`
- `question`
- `answer`
- `type`

In the official evaluation code, the dataset is grouped into instances by `sample_id = index // 4`. That means the public `data.jsonl` is stored as **individual trials**, but evaluation happens at the level of the **four-trial instance**.

## What the benchmark measures

TimeBlind organizes temporal reasoning into **three high-level levels** and **11 fine-grained categories**.

### 1. Events — what changes

- **Fine-Grained Actions**: similar-looking actions with different temporal dynamics, such as opening vs. closing
- **State Transitions**: changes in properties over time, such as color, shape, size, or other states

### 2. Event Attributes — how it changes

- **Speed**
- **Direction**
- **Duration**
- **Repetition**
- **Force**
- **Magnitude**

This is the category where current models struggle the most, because it requires sensitivity to subtle physical dynamics rather than simple action labels.

### 3. Structural Event Logic — how events compose

- **Temporal Topology**: includes all **13 Allen interval relations**, not just before/after
- **Causal Contingency**: whether one event causes another
- **Cross-Event Comparison**: reasoning across events, such as which lasted longer

This structure makes the benchmark useful for diagnosing *where* a model fails, not just *whether* it fails.

## Evaluation metrics

The official code reports four metrics:

| Metric | Meaning |
| --- | --- |
| **Acc** | Standard accuracy over individual video-question trials |
| **Q-Acc** | Question consistency across both videos |
| **V-Acc** | Video consistency across both questions for a single video |
| **I-Acc** | Entire four-trial instance solved correctly |

**I-Acc is the primary metric.** It is the strictest and most important measure because it requires the model to answer all four linked trials correctly.

This is important operationally: a model can look decent on **Acc** while still being weak on **I-Acc**. In other words, partial correctness is not enough; the challenge rewards **consistent temporal discrimination**.

## What the current results say

The benchmark is genuinely difficult:

| Model / reference point | I-Acc |
| --- | ---: |
| Random chance | 6.3% |
| Best reported model (Gemini 3 Pro) | 48.2% |
| GPT-5 | 46.3% |
| Best reported open-source model (Molmo2-8B) | 31.2% |
| Human performance | 98.2% |

The paper's main takeaway is that even strong frontier models remain **"time-blind"** on fine-grained temporal reasoning. They often perform much better on regular accuracy than on I-Acc, which suggests they still rely on shortcuts more than genuine temporal logic.

Two especially important observations from the paper:

- **Event Attributes** are especially hard. Even strong models struggle with speed, force, and magnitude.
- **More frames or more thinking does not solve the problem**. The reported gains from extra frames or deeper inference-time reasoning are modest.

## Practical implications for our project

If we want to do well on this challenge, the system needs to be optimized for **temporal discrimination**, not just general video captioning or broad VQA.

The main implications are:

1. **Paired-video consistency matters.** A model that answers one trial correctly but flips inconsistently across the pair will still score poorly on I-Acc.
2. **Output format matters.** The official benchmark expects normalized outputs aligned with `yes/no` or `A/B`.
3. **Category-wise analysis will matter.** We should expect failure modes around subtle kinematics, force, duration, and causal/relational reasoning.
4. **A simple "more compute" strategy is unlikely to be enough.** The benchmark is structured to expose fundamental temporal weaknesses.

## Challenge logistics

From the public challenge page:

- **Early April 2026**: challenge announcement and public resources
- **April to mid-May 2026**: public development phase
- **Mid-May 2026**: hidden test phase opens
- **Late May 2026**: final scoring and verification
- **CVPR 2026 workshop day**: winners announced

Other important rules:

- Development uses the **public TimeBlind release**
- Final scoring uses a **hidden test set**
- Hidden test labels will **not** be released
- Teams must submit predictions in the **official format**
- Submission frequency may be limited in the final phase
- Top teams may be asked for a short method description or lightweight verification materials

## What "good progress" looks like for us

For this workspace, the most sensible short-term milestones are:

1. Build a **prediction pipeline** that reads the official dataset and writes outputs in the benchmark format
2. Run the official evaluation and track **Acc / Q-Acc / V-Acc / I-Acc**
3. Add **category-wise error analysis**, especially for event attributes and structural logic
4. Compare model behavior under different frame sampling or prompting strategies
5. Optimize for **I-Acc**, not just raw single-trial accuracy

## Local workspace status

This workspace is already aligned with the benchmark setup:

- `benchmark/` contains the upstream TimeBlind code
- `benchmark/TimeBlind/` contains the dataset
- `environment.yml` defines the base Conda environment
- `scripts/setup_timeblind.sh` bootstraps the benchmark
- `scripts/smoke_check.sh` verifies dataset loading and evaluation wiring

The official evaluator already runs successfully in the current setup.

## Primary links

- Challenge page: <https://cv4smalls2026.sites.northeastern.edu/timeblind-challenge/>
- Project page: <https://baiqi-li.github.io/timeblind_project/>
- Dataset: <https://huggingface.co/datasets/BaiqiL/TimeBlind>
- Paper: <https://arxiv.org/abs/2602.00288>
