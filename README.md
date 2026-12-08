# Anomaly-LR

**Industrial Anomaly Detection via Defect-Grounded Reasoning in Visual Latent Space**

Jaron Yeh\*, Yen-Wei Chang\*, Jiang Liu, Shao-Yuan Lo — *\*equal contribution*
National Taiwan University · AMD GenAI

> Status: under review. This repository is released for reproducibility; the paper
> reference will be updated if and when it is accepted.

Anomaly-LR supervises the **intermediate hidden states** of a multimodal LLM with the visual
embeddings of annotated defect regions. Localized evidence is refined inside the latent space
rather than by re-cropping the image or calling external tools, so inference needs only the
query image — no retrieved reference, no agentic toolchain.

The assistant target is written in three phases:

```
<think> global textual reasoning </think>   <lvr>^N   <answer> ... </answer>
```

During training the `N` latent positions are teacher-forced with the visual embeddings of the
defect region and supervised by a cosine reconstruction loss. At inference the model feeds its
own hidden state back for a fixed `K = 8` steps, then resumes textual decoding.

---

## Results on MMAD

Average accuracy over the four source datasets and then the seven subtasks, both unweighted,
following the official MMAD implementation. Anomaly Discrimination is balanced accuracy over
normal and abnormal images. Evaluated 0-shot on 32,059 held-out questions whose images are
disjoint from the training split.

| Model | Scale | Shot | Average |
|---|---|---|---|
| AgentIAD | 3B | 1 | 82.88 |
| Human (expert) | — | — | 86.65 |
| **Anomaly-LR** | **3B** | **0** | **86.00** |
| **Anomaly-LR** | **7B** | **0** | **87.12** |

The 7B model attains the best reported score on all seven subtasks. The 3B model exceeds every
published 7B and 8B entry as well as a 72B general-purpose backbone.

Full per-subtask tables and ablations are in the paper.

---

## Data

`data/IAD-LR-7.6K.json` is the full training set used in the paper: 7,613 image-question
instances over 1,600 MMAD images (800 normal / 800 anomalous, 38 categories). Each instance has a
concise global textual reasoning trace (`<think>`), the latent placeholder (`<lvr>`), the answer,
and normalised defect boxes (`bboxes`, `[x1, y1, x2, y2]` in `[0, 1]`; empty for normal images).
See `data/README.md` for the fields.

The annotations reference images from MMAD by relative path (`image`); the images are not
redistributed and must be obtained from the MMAD release. Every MMAD question whose image appears
in this file is excluded from evaluation.

Model checkpoints (3B and 7B) will be released on Hugging Face soon.

---

## Setup

```bash
conda env create -f environment.yaml
conda activate lvr
```

The SLURM scripts under `scripts/` run inside a Singularity image (`SIF_PATH`, default
`$REPO/lvr.sif`) built from that environment. Paths appear as `/path/to/workspace` and
`YOUR_SLURM_ACCOUNT`, and `REPO` defaults to `/path/to/workspace/Anomaly-LR`; set them for
your site before submitting.

### Data

`data/IAD-LR-7.6K.json` is included. Images are read from the MMAD release (`IMAGE_FOLDER`).

## Training

```bash
sbatch scripts/train_anomaly_lr_3b.sbatch                  # Anomaly-LR 3B
sbatch scripts/train_anomaly_lr_7b.sbatch                  # Anomaly-LR 7B
```

| | Anomaly-LR 3B | Anomaly-LR 7B |
|---|---|---|
| initialisation | Qwen2.5-VL-3B-Instruct | Qwen2.5-VL-7B-Instruct |
| GPUs × batch × accum | 1 × 1 × 8 | 8 × 1 × 1 |
| learning rate | 1e-5 | 5e-6 |
| visual tokens per image (min–max) | 64–1280 | 128–5120 |
| DeepSpeed | ZeRO-2 | ZeRO-3 + grad. ckpt |
| latent loss | cosine | cosine |

Shared: seed 42, effective batch size 8, three epochs, cosine learning-rate schedule with 3%
warmup, weight decay 0.1, bf16, λ = 0.1 for the latent loss. The vision encoder and projector
are frozen and the language model is fully fine-tuned (no LoRA).

## Evaluation

```bash
MODEL_PATH=/path/to/workspace/runs/anomaly_lr_3b OUTPUT_DIR=/path/to/workspace/results/anomaly_lr_3b \
  sbatch scripts/eval_holdout.sbatch                       # 8 shards, one GPU each
python analysis/score_holdout.py \
  "Anomaly-LR 3B=/path/to/workspace/results/anomaly_lr_3b/shard_*/mmad_holdout_answers_zero_shot.json"
```

Questions whose image appears in the training json are excluded, which leaves 32,059 questions
on 6,766 images. Evaluation uses at most 1,280 visual tokens per image (the official MMAD
configuration), a budget of 320 generated positions of which `K = 8` are latent steps, and the
trained prompt with no extra instruction (`--no-extra-prompt`). Decoding uses the checkpoint's
`generation_config.json` (the Qwen2.5-VL default, sampling at temperature 1e-6, which is
effectively greedy) with the repetition penalty set to 1.0.

`analysis/score_holdout.py` implements the official MMAD protocol: unweighted averaging over the
four source datasets and then the seven subtasks, `Object Structure` and `Object Details` folded
into `Object Analysis`, and balanced accuracy for Anomaly Discrimination.

It differs from the official script in one respect: answers that cannot be parsed to an option
letter are counted **wrong**, whereas the official implementation drops them from the
denominator. This affects 0.07–0.11% of questions and makes the reported scores slightly
conservative.

---

## Repository layout

```
src/          model, dataset and trainer code (derived from LVR — see NOTICE)
data/         IAD-LR-7.6K training json
evaluation/   MMAD inference
analysis/     official-protocol scorer
scripts/      SLURM submission scripts for the reported runs
```

## Citation

```bibtex
@misc{anomalylr2026,
  title  = {Industrial Anomaly Detection via Defect-Grounded Reasoning
            in Visual Latent Space},
  author = {Jaron Yeh and Yen-Wei Chang and Jiang Liu and Shao-Yuan Lo},
  year   = {2026},
  note   = {Under review}
}
```

## License

Apache License 2.0. This work builds on
[LVR](https://github.com/VincentLeebang/lvr), also Apache-2.0; see `NOTICE` for the list of
modified files.
