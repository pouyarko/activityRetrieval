# Same Activity, Different Look: Robust Image-to-Image Retrieval of Human Activities

CS433/CS533 Information Retrieval Systems, Bilkent University, Fall 2026.
Pouya Rashidi Kia, Aydin Ranjbaran and Amir Aliyev.

Give the system a photo of a person doing something, and it returns photos of the same activity from a collection.
No text is needed at search time. It is built from:

- **frozen DINOv2 ViT-S/14 features** (384-d CLS token),
- a **small projection head** (MLP 384 → 512 → d) trained on 15 activities with supervised contrastive (SupCon) or
  cross-entropy loss, optionally with degraded training views, or with the last two encoder blocks fine-tuned,
- **search-time blending** of the head's and the frozen encoder's similarities, so that activities outside the 15
  training classes can still be found (the blend fits in one FAISS index), and k-reciprocal **re-ranking**.

We evaluate it on six protocols: the official test split, leave-one-out, 18 query degradations, held-out activities,
galleries of up to 51,000 images, and two external datasets with 101 and 40 activity classes.

![Top-5 results for a clapping query: frozen DINOv2 returns 2 of 5 clapping images, the adaptive blend 5 of 5](docs/example_clapping.png)

*A development-split example: frozen DINOv2 matches the office scene (sitting, using a laptop, calling); the blended
model returns five clapping photos.*

## Status

| | |
|---|---|
| Development experiments (W1-W12, W18-W20) | Done, on the pilot split |
| **Scoring run** on the official test set, BU101 and Stanford-40 | **Done** (Dec 16, commit `834f84a`, `results_final/`). A first attempt ran out of memory before writing results; the rerun reproduced its protocol A-E log exactly (`results_final_attempt1_crashed/`) |
| Result tables and figures (W14) | `exhibits/` (final), `exhibits_rehearsal/` (rehearsal) |
| Final report (W17) | Handed in separately; it is not in the Git repository |
| Presentation (W15) | Given in December 2026 |

**External class mapping.** An AI assistant (Claude) produced the mapping of all 141 external classes
used for scoring. We checked the mapping by hand. Claude filled both sheets A and B, encoding six
borderline cases as disagreements so the merge marks them ambiguous. The sheets do not represent
independent annotations. The scoring labels are in `results_ext/class_mapping_final.csv`.

> **Evaluation discipline.** The official query and gallery sets and the external datasets were scored **once**, by
> `final_eval.py --final`, which refuses to run on a dirty git tree, without the external class mapping and leakage
> review, or a second time, and records the commit and inputs in `results_final/run_record.json` and
> `results/runs.jsonl`. Every other number comes from the pilot split, which is carved out of the training partition.

## Results (official test set and external datasets)

mAP (%). Trained methods are averaged over 3 seeds. A: 150 official queries vs. 1,000 gallery images; D: activities the
head never saw (3 folds, pooled); E: gallery plus 50,000 COCO non-person distractors; F: every image of BU101 (101
classes) or Stanford-40 (40 classes) queries the rest of its dataset.

| Method | A | D unseen | E +50k | F BU101 | F Stanford-40 |
|---|---:|---:|---:|---:|---:|
| Frozen DINOv2 | 42.5 | 63.4 | 33.9 | 61.3 | 57.8 |
| CLIP ViT-B/16 | 38.5 | 59.1 | | 50.1 | 41.2 |
| Linear probe on DINOv2 | 77.5 | 46.0 | | | |
| Cross-entropy head (256-d) | 71.1 | 45.4 | | 28.2 | 25.1 |
| SupCon head (256-d) | 76.1 | 43.9 | 46.7 | 26.5 | 26.0 |
| Partial fine-tuning + SupCon head | **83.6** | | | | |
| Blend α = 0.5 (V2) | 68.2 | 60.8 | 54.2 | 57.2 | 55.0 |
| Adaptive blend (V6) | 75.0 | 58.4 | 55.4 | 48.7 | 47.4 |
| Frozen DINOv2 + re-ranking (exploratory) | 53.2 | **76.3** | 48.2 | **73.1** | **67.7** |
| V6 + re-ranking (exploratory) | 79.1 | 67.3 | **69.6** | 62.5 | 61.2 |

- **Training helps on the 15 activities, the objective less so.** The SupCon head beats frozen DINOv2 by 33.6 points
  (H1) and the cross-entropy head by 5.0 (H2), but not a linear probe (−1.4, not significant; H3 fails). A 128-d
  embedding keeps all of the 512-d quality (H4).
- **Degraded queries.** Training with degraded views adds 5.1 points on the training degradation types (H5a) and 4.2 on
  three held-out types; on clean queries it is 0.4 points lower, which misses the non-inferiority margin (H5b fails).
- **Activities outside the training set.** The head collapses on activities it never saw: below frozen DINOv2 on
  held-out HAR activities, and at 26–28% mAP on BU101 and Stanford-40 (frozen: 58–61%). The equal-weight
  blend recovers most of the loss on novel classes (H6 holds, +31 and +35 points over the head) but does not beat frozen
  DINOv2 overall (H7 fails).
- **Re-ranking** (k-reciprocal, no training, exploratory) is the strongest addition: on frozen DINOv2 it is the best
  system measured outside the training activities, and on the adaptive blend the best with 50,000 distractors. On the 15
  known activities fine-tuning is best (83.6), and in development the head + re-ranking beat V6 + re-ranking (79.3 vs.
  78.3). α*, V6 and the re-ranking settings were chosen with validation labels of all 15 activities, so those protocol D
  rows are not fully blind to the unseen ones.
- **Scale.** FAISS IVF and HNSW keep Recall@10 ≥ 0.98 at about 0.06 ms per query on one CPU thread at +50k.

All tables and figures: [exhibits/tables.md](exhibits/tables.md) and [exhibits/figures/](exhibits/figures/). The plan,
hypotheses and pass conditions are in [docs/PRD v2.1 (CS533).pdf](docs/PRD%20v2.1%20(CS533).pdf); development (pilot)
results are in [exhibits_rehearsal/tables.md](exhibits_rehearsal/tables.md).

## Repository layout

| Path | Contents |
|---|---|
| `*.py` | The pipeline, one script per stage (table below) |
| `docs/` | Project plan (PRD), interim report, pilot and stage-2 notes |
| `results/` | Pilot audit and split (`manifest.csv`), W1 scan, degradation calibration, `runs.jsonl` |
| `results_w1/` | Training manifest after the near-duplicate audit; all later stages read it |
| `results_ext/` | BU101 and Stanford-40 manifests, class-mapping sheets, leakage review, frozen-only sanity check |
| `heads_results*/`, `clip_results/`, `folds_results/`, `adaptive_results/`, `finetune_results/`, `index_results/` | Development results, with per-query metrics |
| `final_rehearsal/` | Rehearsal of the scoring run (`summary.json`, `per_query/<protocol>.csv`) |
| `exhibits_rehearsal/` | Report tables (CSV, LaTeX, Markdown) and figures built from the rehearsal |

| Stage | Script | What it does |
|---|---|---|
| Pilot | `run_pilot.py`, `summarize_pilot.py` | Dataset audit, pilot split, RGB histogram / ResNet-50 / DINOv2 baselines |
| W1 | `near_dup_audit.py` | Near-duplicate audit against the official sets (pHash + DINOv2) |
| W4 | `degrade.py` | The frozen query-degradation suite (6 types × 3 severities) and its calibration |
| Features | `extract_features.py`, `extract_suite.py` | Cached DINOv2 features: clean, augmented and degraded views |
| W3/W5/W6 | `run_heads.py`, `heads_store.py` | PCA whitening, LDA, linear probe, CE / SupCon / robust heads, statistics |
| W2 | `clip_features.py` | CLIP ViT-B/16 baseline |
| W7 | `folds.py` | Protocol D (unseen activities), 3 folds; α* for the blend |
| W19 | `open_set.py`, `adaptive_dev.py` | Blending library (V0-V6) and the novelty-adaptive blend V6 |
| W8 | `finetune.py` | Partial fine-tuning of DINOv2 (last 2 blocks) with a SupCon-256 head |
| W9 | `distractors.py` | 50,000 MS-COCO distractors without people, and their features |
| W10/W11 | `index_bench.py` | FAISS scaling (Flat, IVF, HNSW) and dynamic insertion |
| W18 | `external_prep.py` | BU101 and Stanford-40: manifests, class mapping, leakage screen, sanity check |
| W13/W20 | `final_eval.py` | The single scoring run, protocols A-F (rehearsal by default, `--final` once) |
| W14 | `make_exhibits.py`, `paper_exhibits.py` | Every result table and figure from one scoring run; the compact set and graphical abstract used in the paper |
| W12 | `demo.py` | Gradio demo (CPU) |

Per-query metrics for every method and protocol are in `<run>/per_query/*.csv`; the statistics read only those files.
Not committed (large, licensed or downloadable): the dataset zip, the DINOv2 weights and source, feature caches
(`*.npz`), model checkpoints (`*.pt`), external images and logs. The steps below regenerate them. The archive handed in
on Moodle also leaves out `final_rehearsal/`, `exhibits_rehearsal/` and `results_final/per_query/F.csv` (64 MB, read only
by `make_exhibits.py`) to keep it small; they are in the Git repository.

## Setup

Tested on Windows 11 with an RTX 5070 Laptop GPU, Python 3.12, PyTorch 2.11.0+cu128 and FAISS 1.16.1. Every step also
runs on a CPU, more slowly. The environment is managed with [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/pouyarko/activityRetrieval.git
cd activityRetrieval
uv sync --frozen        # Python 3.12 environment from uv.lock (PyTorch CUDA 12.8 build)
```

Put these next to the scripts:

| File | Source | SHA-256 |
|---|---|---|
| `dataset.zip` | [Human Activity Retrieval dataset](https://www.kaggle.com/datasets/prathamgrover/human-activity-retrieval), version 1 | `593595a2a1fd83c6eace97db543a2a338a434cf7188fa2592559a12dc8d24024` |
| `dinov2_vits14_pretrain.pth` | [ViT-S/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
| `dinov2-source/` | [DINOv2 source at commit 7764ea0](https://codeload.github.com/facebookresearch/dinov2/zip/7764ea0f912e53c92e82eb78a2a1631e92725fc8), unzipped | |

CLIP (open_clip ViT-B-16, OpenAI weights) and ResNet-50 (torchvision IMAGENET1K_V2) weights download on first use.

Data that lives outside the repository goes under one folder, `C:/data` by default; set `IRS_DATA` to move it.
`IRS_CACHE` (default `$IRS_DATA/final_cache`) is the feature cache of `final_eval.py` and `make_exhibits.py`.

```
$IRS_DATA/
  coco_distractors/   distractors.py: images, selection, features_coco50k.npz
  bu101/              external_prep.py fetch-bu101 (BU101.zip read over HTTP, resized to a 256-px short side)
  stanford40/         Stanford40_JPEGImages.zip from http://vision.stanford.edu/Datasets/40actions.html
  external/           external_prep.py: frozen-DINOv2 features and pHashes for the leakage screen
  final_cache/        final_eval.py feature cache
```

The external manifests in `results_ext/` store absolute paths under `C:\data`. On another machine, regenerate them
with `external_prep.py manifest` before the external steps.

## Quick start: the demo

With the setup above (the dataset zip and DINOv2 files in place):

```sh
uv run python extract_features.py dataset.zip results_w1 features_w1.npz --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
uv run python demo.py build     # gallery features, once
uv run python demo.py run       # http://127.0.0.1:7860, CPU (trains the SupCon-256 head on first use)
```

Choose or upload a query, pick a degradation and severity, and switch between frozen DINOv2, the trained head and the
blends. The top 10 show labels, scores and whether each matches. Before the scoring run, the gallery is the pilot
gallery and shows no external images.

## Reproducing every table

Each step is one command, run from the repository root with `uv run python ...`. Steps 1-2 reproduce the committed
manifests; the rest start from `results_w1/manifest.csv`. `DINO` stands for
`--dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth`.

### 1. Pilot (interim report)

```sh
python run_pilot.py dataset.zip results --method rgb_histogram   # also writes audit.json and manifest.csv
python run_pilot.py dataset.zip results --method resnet50
python run_pilot.py dataset.zip results --method dinov2 DINO
python summarize_pilot.py dataset.zip results
```

`run_pilot.py` reuses an existing `manifest.csv` in its output folder. To rebuild the audit and the manifest from the
zip, give it an empty folder instead of `results` and compare. Details, including the CPU-only environment used for
the interim report, are in [docs/pilot_reproduction.md](docs/pilot_reproduction.md).

### 2. Near-duplicate audit (W1)

```sh
python near_dup_audit.py scan  dataset.zip results results/near_dup DINO   # pairs, contact sheets, review.csv
python near_dup_audit.py apply results results/near_dup/review.csv results_w1
```

`review.csv` holds the by-eye decisions (`confirmed` = y/n). They are committed, so `apply` alone rebuilds
`results_w1/manifest.csv` without a new review.

### 3. Degradation suite (W4)

```sh
python degrade.py calibrate dataset.zip results_w1 results/degrade_calibration DINO
```

The parameter table that calibration chose is frozen in `degrade.py`; this step only re-checks it.

### 4. Feature caches

```sh
python extract_features.py dataset.zip results_w1 features_w1.npz DINO          # ends with the R7 pilot check
python extract_suite.py    dataset.zip results_w1 features_suite_w1.npz DINO
```

`extract_features.py` must print `reproduction check: frozen DINOv2 clean mAP 42.71% ..., blurred 31.43%`.

### 5. Development experiments (pilot split)

| Output | Command |
|---|---|
| Heads and baselines, protocol C on the pilot (`heads_results_w6/`) | `python run_heads.py features_w1.npz heads_results_w6 --suite features_suite_w1.npz` |
| CLIP baseline (`clip_results/`) | `python clip_features.py dataset.zip results_w1 heads_results_w6 clip_results` |
| Protocol D folds, α*, fold heads (`folds_results/`) | `python folds.py features_w1.npz folds_results --suite features_suite_w1.npz --save-heads` |
| V6 adaptive blend (`adaptive_results/`) | `python adaptive_dev.py features_w1.npz folds_results adaptive_results` |
| Partial fine-tuning, 3 seeds (`finetune_results/`, `models/finetune_256_seed*.pt`) | `python finetune.py dataset.zip results_w1 features_w1.npz finetune_results` |
| COCO distractors | `python distractors.py C:/data/coco_distractors`, then the same with `--embed` |
| FAISS scaling and insertion (`index_results/`) | `python index_bench.py features_w1.npz C:/data/coco_distractors/features_coco50k.npz index_results` |

The 15-class heads that `final_eval.py`, `index_bench.py` and the demo use (`models/<head>_seed<s>.pt`) are trained on
first use by `heads_store.py` with the settings `run_heads.py` selected. `heads_results/` and `heads_results_w1/` are
earlier runs, kept for the interim report: before the W1 audit, and before the degradation suite.

### 6. External data (W18; before the scoring run, frozen DINOv2 only)

```sh
python external_prep.py fetch-bu101 C:/data/bu101
python external_prep.py manifest  --bu101 C:/data/bu101 --stanford C:/data/stanford40 results_ext
python external_prep.py templates results_ext        # create missing A/B sheets
python external_prep.py merge     results_ext        # merge the supplied A/B sheets
python external_prep.py features  results_ext C:/data/external DINO
python external_prep.py screen    results_ext C:/data/external dataset.zip results_w1 DINO
python external_prep.py sanity    results_ext C:/data/external
```

### 7. Scoring run and report exhibits

```sh
python final_eval.py            # rehearsal: pilot split and HAR validation as stand-ins -> final_rehearsal/
python final_eval.py --final    # the scoring run, once -> results_final/, logged in results/runs.jsonl
python make_exhibits.py         # results_final/ -> exhibits/ (or final_rehearsal/ -> exhibits_rehearsal/)
python paper_exhibits.py        # results_final/ and exhibits/ -> exhibits/paper/ (graphical abstract, compact tables)
```

`make_exhibits.py` writes every report table to `exhibits*/tables/` (CSV, booktabs LaTeX, and `tables.md`) and every
figure to `exhibits*/figures/` (PDF and PNG). `exhibits*/index.md` lists each exhibit, its source and the rules that
pick the qualitative examples. Rehearsal figures carry a "REHEARSAL" stamp.

| Report exhibit | Built from |
|---|---|
| Data partitions | manifests, W1 and external leakage reviews |
| Main results (A, B), H1-H4, H8 | `final_eval.py`, protocols A and B |
| Embedding size | protocol A |
| Robustness curves and tests (H5a, H5b) | protocol C |
| Unseen activities | protocol D |
| Open-set results, α curve, per-class scatter (H6, H7) | protocol F |
| Scale tables | protocol E |
| Insertion | `index_bench.py` (`index_results/insertion.csv`) |
| Qualitative top-5 panels | protocols A, C and F, re-ranked from the cached features |

The paper uses plain names for the variants: fixed blend (V2), tuned blend (V3), rank fusion (V4), hidden layer (V5) and
adaptive blend (V6).

## What reproduces exactly

- Feature extraction, head training, folds and the blends are seeded and deterministic (see the fresh-clone check).
- Partial fine-tuning (`finetune.py`) is not bit-for-bit deterministic on a GPU. Its three seeds are reported with
  their spread, and the checkpoints used by `final_eval.py` are the ones recorded in `finetune_results/`.
- Index latency and build times depend on the machine; `index_results/meta.json` records it.

### Fresh-clone check

Run on 2026-12-09 from a fresh `git clone` of commit fe69a2e, with `IRS_CACHE` pointing to an empty folder, so no
cached features were reused. The script regenerated every derived input from `dataset.zip` and the committed manifest,
then compared the results with the committed outputs.

| Step | Time | Result |
|---|---:|---|
| `uv sync --frozen` | 0.5 min | environment from `uv.lock`, CUDA available |
| `near_dup_audit.py apply` | < 1 min | `results_w1/manifest.csv` byte-identical |
| `extract_features.py` | 3 min | R7 check 42.71% / 31.43%; every array identical to the original cache |
| `extract_suite.py` | 4 min | every array identical |
| `run_heads.py` | 9.5 min | `summary_heads.json` and per-query metrics byte-identical |
| `folds.py --save-heads` | 14 min | summary, α curve and per-query metrics byte-identical |
| `adaptive_dev.py` | 7 min | both summaries byte-identical |
| `final_eval.py` (rehearsal, 15-class heads retrained from scratch) | 19.5 min | all 2,175 numbers in `summary.json` and all six per-query files identical |
| `make_exhibits.py` | 0.2 min | every table identical except the latency column of `scale_index` (machine timing); PNG figures byte-identical |

The fine-tuned checkpoints were copied from the original run rather than retrained. The pilot (step 1), the scan half
of the W1 audit, degradation calibration, CLIP, the COCO download and `index_bench.py` were not rerun; their outputs
are committed, and the steps that consume them reproduced.

## Data and licenses

No datasets or model weights are redistributed here: the manifests list file names and labels only, and the only
images are small thumbnails in the qualitative figures.

- **Human Activity Retrieval** (training and official test data): [Kaggle](https://www.kaggle.com/datasets/prathamgrover/human-activity-retrieval), under its terms there.
- **BU101** (Ma et al., 2017) and **Stanford-40 Actions** (Yao et al., 2011): research use only; test data, never used
  for training or tuning.
- **MS-COCO 2017**: distractor images, under the COCO terms of use.
- **DINOv2** (Oquab et al., 2023) and **CLIP** (Radford et al., 2021): pretrained weights from their authors.

Full references are in the report.
