# Robust Image-to-Image Retrieval of Human Activities

CS433/CS533 Information Retrieval Systems, Bilkent University.
Pouya Rashidi Kia, Aydin Ranjbaran and Amir Aliyev.

Given a photo of a person doing something, the system returns gallery photos of the same activity. It uses frozen
DINOv2 ViT-S/14 features, small projection heads trained with supervised contrastive (SupCon) or cross-entropy loss,
and a blend of head and frozen features. The blend covers activities outside the 15 training classes.
The project plan, hypotheses and protocols are in [docs/PRD v2.1 (CS533).pdf](docs/PRD%20v2.1%20(CS533).pdf).

> **Evaluation discipline.** The official query and gallery sets and the external datasets (BU101, Stanford-40) are
> scored **once**, by `final_eval.py --final`. Until then every number in this repository comes from the pilot split,
> which is carved out of the training partition, or from a rehearsal that uses the pilot split as a stand-in.
> `final_eval.py --final` refuses to run on a dirty git tree, without the external class mapping and leakage review,
> or a second time.

## Contents

| Stage | Script | What it does |
|---|---|---|
| Pilot | `run_pilot.py`, `summarize_pilot.py` | Dataset audit, pilot split (`results/manifest.csv`), RGB histogram / ResNet-50 / DINOv2 baselines |
| W1 | `near_dup_audit.py` | Near-duplicate audit against the official sets (pHash + DINOv2), writes `results_w1/manifest.csv` |
| W4 | `degrade.py` | The frozen query-degradation suite (6 types x 3 severities) and its calibration |
| Features | `extract_features.py`, `extract_suite.py` | Cached DINOv2 features: clean, augmented and degraded views |
| W3/W5/W6 | `run_heads.py`, `heads_store.py` | Baselines (PCA whitening, LDA, linear probe) and CE / SupCon / robust heads, with statistics |
| W2 | `clip_features.py` | CLIP ViT-B/16 baseline |
| W7 | `folds.py` | Protocol D (unseen activities), 3 folds; alpha* for the blend |
| W19 | `open_set.py`, `adaptive_dev.py` | Blending library (V0-V6) and the novelty-adaptive blend V6 |
| W8 | `finetune.py` | Partial fine-tuning of DINOv2 (last 2 blocks) with a SupCon-256 head |
| W9 | `distractors.py` | 50,000 MS-COCO distractors without people, and their features |
| W10/W11 | `index_bench.py` | FAISS scaling (Flat, IVF, HNSW) and dynamic insertion |
| W18 | `external_prep.py` | BU101 and Stanford-40: manifests, class-mapping sheets, leakage screen, frozen-only sanity check |
| W13/W20 | `final_eval.py` | The single scoring run, protocols A-F (rehearsal by default, `--final` once) |
| W14 | `make_exhibits.py` | Every report table (CSV + LaTeX) and figure from one scoring run |
| W12 | `demo.py` | Gradio demo (CPU) |
| W17 | `report/main.tex` | Final report (ACM sigconf); inputs the exhibit tables and figures |

Committed outputs: manifests (`results/`, `results_w1/`, `results_ext/`), every development result folder
(`heads_results*/`, `folds_results/`, `adaptive_results/`, `clip_results/`, `finetune_results/`, `index_results/`),
the rehearsal (`final_rehearsal/`, `exhibits_rehearsal/`), and `results/runs.jsonl`, the record of scoring runs.
Per-query metrics for every method and protocol are in `<run>/per_query/*.csv`; the statistics read only those files.

Not committed (large or downloadable): the dataset zip, the DINOv2 weights and source, feature caches (`*.npz`),
model checkpoints (`*.pt`) and logs. The steps below regenerate them.

## Setup

Tested on Windows 11 with an RTX 5070 Laptop GPU (driver 610.74), Python 3.12, PyTorch 2.11.0+cu128, FAISS 1.16.1.
Every step also runs on CPU, more slowly.

```sh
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

## Reproducing

Each step is one command, run from the repository root with `uv run python ...`. Steps 1-2 reproduce the committed
manifests; the rest start from `results_w1/manifest.csv`. Times are for the RTX 5070 laptop. `DINO` stands for
`--dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth`.

### 1. Pilot (interim report)

```sh
python run_pilot.py dataset.zip results --method rgb_histogram   # also writes audit.json and manifest.csv
python run_pilot.py dataset.zip results --method resnet50
python run_pilot.py dataset.zip results --method dinov2 DINO
python summarize_pilot.py dataset.zip results
```

`run_pilot.py` reuses an existing `manifest.csv` in its output folder. To rebuild the audit and the manifest from the
zip, give it an empty folder instead of `results` and compare. Details of the pilot, including the CPU-only environment used for the interim report, are in
[docs/pilot_reproduction.md](docs/pilot_reproduction.md).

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
| Protocol D folds, alpha*, fold heads (`folds_results/`) | `python folds.py features_w1.npz folds_results --suite features_suite_w1.npz --save-heads` |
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
python external_prep.py templates results_ext        # two blank class-mapping sheets, one per mapper
python external_prep.py merge     results_ext        # after both mappers: class_mapping_final.csv
python external_prep.py features  results_ext C:/data/external DINO
python external_prep.py screen    results_ext C:/data/external dataset.zip results_w1 DINO
python external_prep.py sanity    results_ext C:/data/external
```

### 7. Scoring run and report exhibits

```sh
python final_eval.py            # rehearsal: pilot split and HAR validation as stand-ins -> final_rehearsal/
python final_eval.py --final    # the scoring run, once -> results_final/, logged in results/runs.jsonl
python make_exhibits.py         # results_final/ -> exhibits/ (or final_rehearsal/ -> exhibits_rehearsal/)
```

`make_exhibits.py` writes every report table to `exhibits*/tables/` (CSV, booktabs LaTeX, and `tables.md`) and every
figure to `exhibits*/figures/` (PDF and PNG). `exhibits*/index.md` lists each exhibit, its source and the rules
that pick the qualitative examples. Rehearsal figures carry a "REHEARSAL" stamp.

| Report exhibit | Built from |
|---|---|
| Data partitions | manifests, W1 and external leakage reviews |
| Main results (A, B), H1-H4, H8 | `final_eval.py`, protocols A and B |
| Embedding size | protocol A |
| Robustness curves and tests (H5a, H5b) | protocol C |
| Unseen activities | protocol D |
| Open-set results, alpha curve, per-class scatter (H6, H7) | protocol F |
| Scale tables | protocol E |
| Insertion | `index_bench.py` (`index_results/insertion.csv`) |
| Qualitative top-5 panels | protocols A, C and F, re-ranked from the cached features |

### 8. Report

```sh
cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`report/main.tex` inputs its tables and figures from `exhibits_rehearsal/` while `inalfalse` is set (draft: pilot numbers
in orange, open-set section pending) and from `exhibits/` after the scoring run with `inaltrue`. On Overleaf, upload
`report/` together with the exhibits folder so the relative paths resolve.

### 9. Demo

```sh
python demo.py build     # gallery features, once
python demo.py run       # http://127.0.0.1:7860, CPU
```

Before the scoring run, the demo gallery is the pilot gallery and shows no external images.

## What reproduces exactly

- Feature extraction, head training, folds and the blends are seeded and deterministic. See the fresh-clone check
  below.
- Partial fine-tuning (`finetune.py`) is not bit-for-bit deterministic on a GPU. Its three seeds are reported with
  their spread, and the checkpoints used by `final_eval.py` are the ones recorded in `finetune_results/`.
- Index latency and build times depend on the machine; `index_results/meta.json` records it.

## Fresh-clone check

Run on 2026-12-09 from a fresh `git clone` of commit fe69a2e (W16), on the machine above, with
`IRS_CACHE` pointing to an empty folder, so no cached features were reused. The script regenerated every derived
input from `dataset.zip` and the committed manifest, then compared the results with the committed outputs.

| Step | Time | Result |
|---|---:|---|
| `uv sync --frozen` | 0.5 min | environment from `uv.lock`, CUDA available |
| `near_dup_audit.py apply` | < 1 min | `results_w1/manifest.csv` byte-identical |
| `extract_features.py` | 3 min | R7 check 42.71% / 31.43%; every array identical to the original cache |
| `extract_suite.py` | 4 min | every array identical |
| `run_heads.py` | 9.5 min | `summary_heads.json` and per-query metrics byte-identical |
| `folds.py --save-heads` | 14 min | summary, alpha curve and per-query metrics byte-identical |
| `adaptive_dev.py` | 7 min | both summaries byte-identical |
| `final_eval.py` (rehearsal, 15-class heads retrained from scratch) | 19.5 min | all 2,175 numbers in `summary.json` and all six per-query files identical |
| `make_exhibits.py` | 0.2 min | every table identical except the latency column of `scale_index` (machine timing); PNG figures byte-identical |

The fine-tuned checkpoints were copied from the original run rather than retrained (see above). The pilot (step 1),
the scan half of the W1 audit, degradation calibration, CLIP, COCO download and `index_bench.py` were not rerun.
Their outputs are committed, and the steps that consume them reproduced.
