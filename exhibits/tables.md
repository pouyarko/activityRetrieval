# Tables (final run, commit 834f84a, from results_final/)

## Data partitions after both near-duplicate audits

| Dataset | Partition | Classes | Images | Note |
|---|---|---|---|---|
| HAR | fit (training) | 15 | 9,055 | head training |
| HAR | reserved validation | 15 | 1,129 | model selection |
| HAR | pilot query / gallery | 15 | 150 / 990 | development |
| HAR | removed by the audits |  | 119 | 19 copies of official images, 100 redundant training copies |
| HAR | official query / gallery | 15 | 150 / 1,000 | scored once (final run) |
| BU101 | all images (leave-one-out) | 101 | 23,801 | 3 copies of HAR images dropped; classes: 2 overlapping, 94 novel, 5 ambiguous |
| Stanford-40 | all images (leave-one-out) | 40 | 9,530 | 2 copies of HAR images dropped; classes: 6 overlapping, 33 novel, 1 ambiguous |

External copies were confirmed by eye (pHash ≤ 8 or DINOv2 cosine ≥ 0.95). BU101 and Stanford-40 share 1,977 near-duplicate pairs with each other; each is scored separately, so this does not leak across query and gallery.

## Main results on the 15 HAR activities (protocol A: official queries vs. gallery; protocol B: leave-one-out in the gallery)

| Method | A mAP | A P@5 | A P@10 | A MAP@R | B mAP | B MAP@R |
|---|---|---|---|---|---|---|
| Frozen DINOv2 | 42.48 | 64.67 | 61.20 | 30.55 | 41.57 | 29.29 |
| CLIP ViT-B/16 | 38.49 | 68.80 | 64.60 | 26.94 | 36.55 | 25.33 |
| PCA whitening | 31.60 | 60.00 | 55.27 | 21.69 | 30.49 | 20.69 |
| LDA | 69.64 | 75.73 | 75.47 | 58.19 | 70.43 | 59.24 |
| Linear probe | 77.51 | 78.13 | 79.33 | 67.92 | 79.32 | 69.76 |
| CE-128 | 71.43 ± 0.62 | 79.91 | 79.53 | 61.09 | 71.93 ± 0.40 | 61.58 |
| CE-256 | 71.08 ± 0.67 | 79.91 | 79.82 | 60.91 | 71.92 ± 0.17 | 61.87 |
| CE-512 | 71.63 ± 0.60 | 80.84 | 80.47 | 61.63 | 71.72 ± 0.45 | 61.61 |
| SupCon-128 | 76.24 ± 0.37 | 82.84 | 82.11 | 66.64 | 76.80 ± 0.54 | 67.14 |
| SupCon-256 | 76.08 ± 0.13 | 81.82 | 81.80 | 66.45 | 76.87 ± 0.25 | 67.25 |
| SupCon-512 | 75.93 ± 0.40 | 81.02 | 81.51 | 66.34 | 76.84 ± 0.60 | 67.39 |
| SupCon-256 + blur views | 75.73 ± 0.40 | 81.20 | 81.40 | 65.81 | 76.85 ± 0.43 | 67.12 |
| Robust-256 | 75.66 ± 0.26 | 81.11 | 81.22 | 65.91 | 77.01 ± 0.25 | 67.38 |
| Fine-tuned SupCon-256 | 83.65 ± 0.16 | 86.36 | 86.56 | 75.83 | 84.31 ± 0.58 | 76.47 |
| V2 blend α = 0.5 | 68.20 ± 0.19 | 80.40 | 77.96 | 55.85 | 68.50 ± 0.26 | 56.26 |
| V3 blend α* | 53.12 ± 0.13 | 73.24 | 69.56 | 40.16 | 52.79 ± 0.12 | 39.49 |
| V4 rank fusion | 65.56 ± 0.18 | 81.69 | 79.42 | 51.47 | 65.66 ± 0.18 | 51.15 |
| V5 hidden layer | 63.91 ± 0.78 | 78.04 | 76.29 | 52.35 | 63.57 ± 0.33 | 51.78 |
| V6 adaptive blend | 75.03 ± 0.16 | 81.87 | 81.31 | 64.80 | 75.59 ± 0.32 | 65.46 |
| Frozen DINOv2 + re-ranking | 53.23 | 67.73 | 65.27 | 41.74 | 51.65 | 40.37 |
| V6 + re-ranking | 79.06 ± 0.44 | 82.53 | 82.07 | 70.63 | 78.79 ± 0.35 | 70.25 |

All values in %. ± is the SD over 3 training seeds (per-query AP is averaged over seeds). Blends V2–V6 use the SupCon-256 head; their CE versions are in main_results_ce_blends.csv.

## Blends built on the CE-256 head (protocols A and B)

| Method | A mAP | B mAP |
|---|---|---|
| V2 blend α = 0.5 (CE) | 65.21 ± 0.12 | 65.62 ± 0.15 |
| V3 blend α* (CE) | 51.97 ± 0.05 | 51.65 ± 0.07 |
| V4 rank fusion (CE) | 63.66 ± 0.18 | 63.88 ± 0.03 |
| V5 hidden layer (CE) | 60.83 ± 0.01 | 60.05 ± 0.14 |
| V6 adaptive blend (CE) | 70.12 ± 0.50 | 70.75 ± 0.24 |

## Family A tests (Holm-corrected within each protocol) and H4, H8

| Test | Comparison | Δ (pp) | 95% CI | p (Holm) | Significant / outcome |
|---|---|---|---|---|---|
| H1 (A) | SupCon-256 vs. frozen | +33.61 | [+30.59, +36.64] | < 0.001 | yes |
| H2 (A) | SupCon-256 vs. CE-256 | +5.01 | [+3.50, +6.52] | < 0.001 | yes |
| H3 (A) | SupCon-256 vs. Linear probe | -1.43 | [-2.95, +0.17] | 0.121 | no |
| H1 (B) | SupCon-256 vs. frozen | +35.30 | [+34.17, +36.45] | < 0.001 | yes |
| H2 (B) | SupCon-256 vs. CE-256 | +4.96 | [+4.28, +5.64] | < 0.001 | yes |
| H3 (B) | SupCon-256 vs. Linear probe | -2.45 | [-3.09, -1.81] | < 0.001 | yes |
| H4 (A) | SupCon-128 / SupCon-512 mAP ratio | 1.004 | [0.996, 1.013] |  | passes |
| H8 (A) | V2 blend vs. SupCon-256 head (non-inferiority) | -7.89 | [-9.21, -6.64] |  | fails |
| exploratory | Fine-tuned vs. SupCon-256 head | +7.56 | [+5.56, +9.61] | < 0.001 |  |
| exploratory | V6 + re-ranking vs. SupCon-256 head | +2.98 | [+1.84, +4.26] | < 0.001 |  |

Δ is the paired mAP difference in percentage points; 95% CI from a class-stratified bootstrap; p from a paired sign-flip test. H4 passes if the ratio's 95% lower bound is ≥ 0.95; H8 if the 90% lower bound is > −1 pp.

## Robustness (protocol C): mAP on clean queries and averaged over the 9 training-type and 9 held-out-type conditions

| Method | Clean | Training types | Held-out types |
|---|---|---|---|
| Frozen DINOv2 | 42.48 | 36.37 | 35.99 |
| CLIP ViT-B/16 | 38.49 | 22.94 | 24.82 |
| Linear probe | 77.51 | 66.80 | 65.05 |
| LDA | 69.64 | 59.14 | 57.76 |
| CE-256 | 71.08 | 58.34 | 57.36 |
| SupCon-256 | 76.08 | 64.05 | 63.35 |
| SupCon-256 + blur views | 75.73 | 66.88 | 65.52 |
| Robust-256 | 75.66 | 69.14 | 67.59 |
| Fine-tuned SupCon-256 | 83.65 | 71.69 | 69.58 |
| V2 blend α = 0.5 | 68.20 | 58.56 | 57.70 |
| V6 adaptive blend | 75.03 | 63.44 | 62.71 |
| Frozen DINOv2 + re-ranking | 53.23 | 45.15 | 43.71 |
| V6 + re-ranking | 79.06 | 67.01 | 66.10 |

## Robustness tests (protocol C)

| Test | Comparison | Δ (pp) | 95% CI | p | Outcome |
|---|---|---|---|---|---|
| H5a | Robust-256 vs. SupCon-256, training types | +5.09 | [+3.76, +6.44] | < 0.001 |  |
| H5b | Robust-256 vs. SupCon-256, clean (non-inferiority) | -0.42 | [-1.55, +0.68] |  | fails |
| E-held | Robust-256 vs. SupCon-256, held-out types | +4.24 | [+3.00, +5.54] | < 0.001 | exploratory |

H5b passes if the 90% lower bound of Δ is > −1 pp.

## Unseen activities (protocol D): mAP (%) on unseen / seen activities per fold

| Fold | Unseen activities | Frozen DINOv2 | SupCon-256 | V3 blend α* | V6 adaptive blend | Frozen DINOv2 + re-ranking | V6 + re-ranking |
|---|---|---|---|---|---|---|---|
| fold 0 | eating, fighting, running, texting, using laptop | 66.7 / 48.7 | 45.2 / 82.7 | 67.4 / 60.3 | 59.5 / 80.8 | 81.5 / 58.3 | 68.8 / 83.9 |
| fold 1 | calling, clapping, drinking, hugging, laughing | 56.5 / 51.6 | 31.0 / 80.6 | 56.3 / 63.6 | 52.4 / 77.7 | 70.6 / 63.3 | 63.7 / 82.8 |
| fold 2 | cycling, dancing, listening to music, sitting, sleeping | 67.1 / 48.4 | 55.6 / 84.9 | 68.6 / 61.0 | 63.4 / 83.7 | 76.9 / 61.0 | 69.5 / 85.8 |
| pooled | all 15 (each when unseen) | 63.4 | 43.9 | 64.1 | 58.4 | 76.3 | 67.3 |

Heads are trained on the 10 seen activities of each fold only. α*, V6 and the re-ranking settings were chosen on validation images that include the unseen activities.

## Open-set retrieval (protocol F): mAP (%) by class group, all images as leave-one-out queries

| Method | Novel classes | Overlapping classes | All classes |
|---|---|---|---|
| BU101 | n = 22,378 | n = 468 | n = 23,801 |
| V0 frozen DINOv2 | 59.76 | 67.82 | 61.32 |
| CLIP ViT-B/16 | 48.59 | 42.10 | 50.12 |
| V1 SupCon-256 head | 23.90 | 68.40 | 26.53 |
| V2 blend α = 0.5 | 55.24 | 77.34 | 57.23 |
| V3 blend α* | 59.36 | 73.39 | 61.06 |
| V4 rank fusion | 47.19 | 73.67 | 49.33 |
| V5 hidden layer | 53.59 | 78.29 | 55.61 |
| V6 adaptive blend | 46.37 | 75.81 | 48.67 |
| V0 frozen + re-ranking | 71.84 | 84.03 | 73.08 |
| V6 + re-ranking | 60.74 | 82.18 | 62.49 |
| Stanford-40 | n = 7,766 | n = 1,534 | n = 9,530 |
| V0 frozen DINOv2 | 63.19 | 32.61 | 57.75 |
| CLIP ViT-B/16 | 45.20 | 22.00 | 41.24 |
| V1 SupCon-256 head | 22.22 | 43.65 | 26.00 |
| V2 blend α = 0.5 | 57.27 | 44.16 | 54.99 |
| V3 blend α* | 62.93 | 37.83 | 58.48 |
| V4 rank fusion | 48.40 | 43.35 | 47.55 |
| V5 hidden layer | 55.20 | 42.52 | 52.83 |
| V6 adaptive blend | 47.56 | 46.39 | 47.38 |
| V0 frozen + re-ranking | 73.17 | 42.33 | 67.68 |
| V6 + re-ranking | 62.92 | 52.97 | 61.24 |

Overlap with the 15 HAR activities was mapped before scoring (by an AI assistant, see the text); ambiguous classes count only in 'all'. Nothing was tuned on external data. Blends on the CE-256 head are in open_set_ce.csv.

## Open-set retrieval (protocol F) with the CE-256 head: mAP (%) by class group

| Method | Novel classes | Overlapping classes | All classes |
|---|---|---|---|
| BU101 | n = 22,378 | n = 468 | n = 23,801 |
| V1 SupCon-256 head (CE) | 25.94 | 67.95 | 28.24 |
| V2 blend α = 0.5 (CE) | 55.09 | 76.79 | 57.04 |
| V3 blend α* (CE) | 59.33 | 73.27 | 61.02 |
| V4 rank fusion (CE) | 48.46 | 73.83 | 50.46 |
| V5 hidden layer (CE) | 54.51 | 77.27 | 56.49 |
| V6 adaptive blend (CE) | 51.28 | 74.33 | 53.14 |
| Stanford-40 | n = 7,766 | n = 1,534 | n = 9,530 |
| V1 SupCon-256 head (CE) | 22.75 | 37.31 | 25.07 |
| V2 blend α = 0.5 (CE) | 57.19 | 41.44 | 54.32 |
| V3 blend α* (CE) | 62.86 | 36.85 | 58.22 |
| V4 rank fusion (CE) | 49.28 | 39.96 | 47.53 |
| V5 hidden layer (CE) | 56.07 | 38.95 | 52.72 |
| V6 adaptive blend (CE) | 51.84 | 41.68 | 49.92 |

Overlap with the 15 HAR activities was mapped before scoring (by an AI assistant, see the text); ambiguous classes count only in 'all'. Nothing was tuned on external data.

## Family B tests (Holm within each dataset; BU101 confirmatory, Stanford-40 replication) and H8

| Test | Comparison | Δ (pp) | 95% CI | p | Outcome |
|---|---|---|---|---|---|
| H6 (BU101, confirmatory) | V2 vs. V1 head, novel classes | +31.34 | [+31.15, +31.54] | < 0.001 | passes |
| H7 (BU101, confirmatory) | V2 vs. V0 frozen, all classes | -4.09 | [-4.17, -4.01] | < 0.001 | fails |
| exploratory (BU101) | V6 vs. V1 head, novel classes | +22.47 | [+22.31, +22.64] | < 0.001 |  |
| exploratory (BU101) | V6 vs. V0 frozen, all classes | -12.65 | [-12.80, -12.50] | < 0.001 |  |
| exploratory (BU101) | V6 + re-ranking vs. V1 head, novel classes | +36.84 | [+36.62, +37.06] | < 0.001 |  |
| exploratory (BU101) | V6 + re-ranking vs. V0 frozen, all classes | +1.17 | [+1.02, +1.32] | < 0.001 |  |
| H6 (Stanford-40, exploratory) | V2 vs. V1 head, novel classes | +35.04 | [+34.73, +35.36] | < 0.001 | passes |
| H7 (Stanford-40, exploratory) | V2 vs. V0 frozen, all classes | -2.76 | [-2.91, -2.61] | < 0.001 | fails |
| exploratory (Stanford-40) | V6 vs. V1 head, novel classes | +25.34 | [+25.03, +25.65] | < 0.001 |  |
| exploratory (Stanford-40) | V6 vs. V0 frozen, all classes | -10.38 | [-10.64, -10.11] | < 0.001 |  |
| exploratory (Stanford-40) | V6 + re-ranking vs. V1 head, novel classes | +40.69 | [+40.32, +41.08] | < 0.001 |  |
| exploratory (Stanford-40) | V6 + re-ranking vs. V0 frozen, all classes | +3.49 | [+3.22, +3.75] | < 0.001 |  |
| H8 (HAR, protocol A) | V2 vs. V1 head, non-inferiority | -7.89 | [-9.21, -6.64] |  | fails |

H6 and H7 pass if p (Holm) < 0.05 and Δ ≥ 1 pp. H8 passes if the 90% lower bound of Δ is > −1 pp.

## Scale (protocol E): exact search over the official gallery plus COCO no-person distractors

| Method | mAP, +10k | P@10, +10k | mAP, +50k | P@10, +50k |
|---|---|---|---|---|
| Frozen DINOv2 | 38.12 | 58.60 | 33.89 | 56.93 |
| SupCon-256 | 57.86 | 74.89 | 46.67 | 66.73 |
| V2 blend α = 0.5 | 60.96 | 74.58 | 54.19 | 72.38 |
| V6 adaptive blend | 63.97 | 78.84 | 55.43 | 75.73 |
| Frozen DINOv2 + re-ranking | 50.02 | 62.47 | 48.21 | 61.47 |
| V6 + re-ranking | 73.40 | 80.58 | 69.62 | 78.62 |

All values in %. The no-distractor numbers are in the main results table (protocol A).

## Scale (protocol E): approximate search with FAISS

| Distractors | Embedding | Index | Recall@10 | AP@1000 (%) | Latency (ms/query) | Memory (MB) |
|---|---|---|---|---|---|---|
| +10k | Frozen DINOv2 | flat | 1.000 | 37.80 | 0.42 | 16.9 |
| +10k | Frozen DINOv2 | IVF, nprobe 16 | 0.983 | 37.20 | 0.03 | 17.6 |
| +10k | Frozen DINOv2 | HNSW, efSearch 64 | 0.998 | 38.48 | 0.04 | 19.9 |
| +10k | SupCon-256 | flat | 1.000 | 57.41 | 0.24 | 11.3 |
| +10k | SupCon-256 | IVF, nprobe 16 | 0.997 | 56.84 | 0.02 | 11.8 |
| +10k | SupCon-256 | HNSW, efSearch 64 | 1.000 | 57.59 | 0.03 | 14.3 |
| +50k | Frozen DINOv2 | flat | 1.000 | 33.51 | 3.39 | 78.3 |
| +50k | Frozen DINOv2 | IVF, nprobe 16 | 0.978 | 33.63 | 0.06 | 80.1 |
| +50k | Frozen DINOv2 | HNSW, efSearch 64 | 0.977 | 34.06 | 0.06 | 92.2 |
| +50k | SupCon-256 | flat | 1.000 | 45.94 | 2.12 | 52.2 |
| +50k | SupCon-256 | IVF, nprobe 16 | 0.994 | 45.76 | 0.05 | 53.6 |
| +50k | SupCon-256 | HNSW, efSearch 64 | 1.000 | 46.21 | 0.06 | 66.1 |

One CPU thread. Recall@10 is the overlap with exact search; AP@1000 scores the top 1,000 results. IVF uses nlist = 4√N. The SupCon-256 index uses the seed-0 head.

