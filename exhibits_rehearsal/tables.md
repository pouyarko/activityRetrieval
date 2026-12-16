# Tables (rehearsal run, commit 1229ebb, from final_rehearsal/)

## Data partitions after both near-duplicate audits

| Dataset | Partition | Classes | Images | Note |
|---|---|---|---|---|
| HAR | fit (training) | 15 | 9,055 | head training |
| HAR | reserved validation | 15 | 1,129 | model selection |
| HAR | pilot query / gallery | 15 | 150 / 990 | development |
| HAR | removed by W1 audit |  | 119 | near-duplicates of official images |
| HAR | official query / gallery | 15 | 150 / 1,000 | scored once (final run) |
| BU101 | all images (leave-one-out) | 101 | 23,801 | 3 copies of HAR images dropped; classes: mapping pending |
| Stanford-40 | all images (leave-one-out) | 40 | 9,530 | 2 copies of HAR images dropped; classes: mapping pending |

External copies were confirmed by eye (pHash ≤ 8 or DINOv2 cosine ≥ 0.95). BU101 and Stanford-40 share 1,977 near-duplicate pairs with each other; each is scored separately, so this does not leak across query and gallery.

## Main results on the 15 HAR activities (protocol A: official queries vs. gallery; protocol B: leave-one-out in the gallery)

| Method | A mAP | A P@5 | A P@10 | A MAP@R | B mAP | B MAP@R |
|---|---|---|---|---|---|---|
| Frozen DINOv2 | 42.71 | 66.53 | 62.87 | 29.85 | 40.35 | 27.92 |
| CLIP ViT-B/16 | 39.37 | 74.00 | 68.13 | 27.49 | 36.43 | 25.34 |
| PCA whitening | 30.84 | 60.40 | 56.27 | 20.68 | 29.49 | 19.72 |
| LDA | 69.76 | 78.13 | 77.13 | 57.41 | 68.05 | 55.50 |
| Linear probe | 77.81 | 79.87 | 80.33 | 67.06 | 76.73 | 66.01 |
| CE-128 | 73.96 ± 1.08 | 83.47 | 83.58 | 63.75 | 71.57 ± 0.09 | 60.87 |
| CE-256 | 73.19 ± 0.91 | 82.58 | 82.62 | 63.08 | 70.99 ± 0.41 | 60.33 |
| CE-512 | 73.83 ± 0.46 | 84.13 | 83.60 | 63.60 | 71.55 ± 0.34 | 60.99 |
| SupCon-128 | 77.22 ± 0.54 | 82.80 | 82.82 | 66.72 | 75.75 ± 0.55 | 65.01 |
| SupCon-256 | 76.94 ± 0.45 | 82.84 | 83.04 | 66.35 | 75.65 ± 0.60 | 64.90 |
| SupCon-512 | 76.74 ± 0.24 | 82.71 | 83.07 | 66.47 | 75.65 ± 0.40 | 65.10 |
| SupCon-256 + blur views | 77.83 ± 0.82 | 83.56 | 83.62 | 67.39 | 75.34 ± 0.21 | 64.49 |
| Robust-256 | 77.47 ± 0.55 | 83.96 | 83.71 | 66.92 | 75.37 ± 0.11 | 64.53 |
| Fine-tuned SupCon-256 | 83.72 ± 0.42 | 87.47 | 87.38 | 75.14 | 81.89 ± 0.42 | 73.05 |
| V2 blend α = 0.5 | 68.89 ± 0.14 | 79.78 | 79.33 | 55.91 | 66.51 ± 0.22 | 53.12 |
| V3 blend α* | 53.93 ± 0.10 | 75.16 | 71.87 | 39.98 | 51.03 ± 0.04 | 37.29 |
| V4 rank fusion | 66.44 ± 0.10 | 81.42 | 80.53 | 51.40 | 64.12 ± 0.23 | 48.88 |
| V5 hidden layer | 63.75 ± 0.63 | 78.58 | 77.40 | 51.45 | 61.07 ± 0.44 | 48.35 |
| V6 adaptive blend | 75.49 ± 0.20 | 81.16 | 81.60 | 64.55 | 74.13 ± 0.39 | 62.90 |
| Frozen DINOv2 + re-ranking | 53.38 | 68.13 | 66.07 | 41.29 | 50.25 | 38.21 |
| V6 + re-ranking | 78.28 ± 0.10 | 81.29 | 81.58 | 67.99 | 77.79 ± 0.48 | 67.75 |

All values in %. ± is the SD over 3 training seeds (per-query AP is averaged over seeds). Blends V2–V6 use the SupCon-256 head; their CE versions are in main_results_ce_blends.csv.

## Blends built on the CE-256 head (protocols A and B)

| Method | A mAP | B mAP |
|---|---|---|
| V2 blend α = 0.5 (CE) | 67.08 ± 0.64 | 64.00 ± 0.36 |
| V3 blend α* (CE) | 53.14 ± 0.28 | 50.11 ± 0.13 |
| V4 rank fusion (CE) | 65.52 ± 0.44 | 62.53 ± 0.35 |
| V5 hidden layer (CE) | 60.02 ± 0.28 | 57.60 ± 0.07 |
| V6 adaptive blend (CE) | 72.42 ± 0.99 | 69.57 ± 0.38 |

## Family A tests (Holm-corrected within each protocol) and H4, H8

| Test | Comparison | Δ (pp) | 95% CI | p (Holm) | Significant / outcome |
|---|---|---|---|---|---|
| H1 (A) | SupCon-256 vs. frozen | +34.23 | [+31.49, +36.92] | < 0.001 | yes |
| H2 (A) | SupCon-256 vs. CE-256 | +3.75 | [+2.41, +5.13] | < 0.001 | yes |
| H3 (A) | SupCon-256 vs. Linear probe | -0.87 | [-2.52, +0.83] | 0.317 | no |
| H1 (B) | SupCon-256 vs. frozen | +35.31 | [+34.15, +36.42] | < 0.001 | yes |
| H2 (B) | SupCon-256 vs. CE-256 | +4.66 | [+4.00, +5.35] | < 0.001 | yes |
| H3 (B) | SupCon-256 vs. Linear probe | -1.08 | [-1.73, -0.42] | 0.002 | yes |
| H4 (A) | SupCon-128 / SupCon-512 mAP ratio | 1.006 | [0.997, 1.015] |  | passes |
| H8 (A) | V2 blend vs. SupCon-256 head (non-inferiority) | -8.05 | [-9.21, -6.93] |  | fails |
| exploratory | Fine-tuned vs. SupCon-256 head | +6.79 | [+4.56, +9.16] | < 0.001 |  |
| exploratory | V6 + re-ranking vs. SupCon-256 head | +1.35 | [+0.46, +2.32] | 0.010 |  |

Δ is the paired mAP difference in percentage points; 95% CI from a class-stratified bootstrap; p from a paired sign-flip test. H4 passes if the ratio's 95% lower bound is ≥ 0.95; H8 if the 90% lower bound is > −1 pp.

## Robustness (protocol C): mAP on clean queries and averaged over the 9 training-type and 9 held-out-type conditions

| Method | Clean | Training types | Held-out types |
|---|---|---|---|
| Frozen DINOv2 | 42.71 | 35.63 | 35.26 |
| CLIP ViT-B/16 | 39.37 | 22.82 | 25.54 |
| Linear probe | 77.81 | 66.69 | 65.36 |
| LDA | 69.76 | 58.36 | 56.97 |
| CE-256 | 73.19 | 58.73 | 57.47 |
| SupCon-256 | 76.94 | 64.45 | 63.32 |
| SupCon-256 + blur views | 77.83 | 67.93 | 66.83 |
| Robust-256 | 77.47 | 69.96 | 67.45 |
| Fine-tuned SupCon-256 | 83.72 | 71.29 | 69.38 |
| V2 blend α = 0.5 | 68.89 | 58.54 | 57.66 |
| V6 adaptive blend | 75.49 | 63.80 | 62.73 |
| Frozen DINOv2 + re-ranking | 53.38 | 43.15 | 41.93 |
| V6 + re-ranking | 78.28 | 67.32 | 66.36 |

## Robustness tests (protocol C)

| Test | Comparison | Δ (pp) | 95% CI | p | Outcome |
|---|---|---|---|---|---|
| H5a | Robust-256 vs. SupCon-256, training types | +5.51 | [+4.41, +6.64] | < 0.001 |  |
| H5b | Robust-256 vs. SupCon-256, clean (non-inferiority) | +0.53 | [-0.39, +1.41] |  | passes |
| E-held | Robust-256 vs. SupCon-256, held-out types | +4.14 | [+3.14, +5.19] | < 0.001 | exploratory |

H5b passes if the 90% lower bound of Δ is > −1 pp.

## Unseen activities (protocol D): mAP (%) on unseen / seen activities per fold

| Fold | Unseen activities | Frozen DINOv2 | SupCon-256 | V3 blend α* | V6 adaptive blend | Frozen DINOv2 + re-ranking | V6 + re-ranking |
|---|---|---|---|---|---|---|---|
| fold 0 | eating, fighting, running, texting, using laptop | 71.5 / 47.3 | 44.0 / 82.5 | 72.1 / 60.3 | 64.7 / 80.7 | 84.5 / 57.8 | 72.3 / 84.3 |
| fold 1 | calling, clapping, drinking, hugging, laughing | 54.3 / 54.6 | 31.3 / 82.4 | 54.2 / 66.6 | 50.5 / 79.5 | 68.0 / 66.4 | 60.5 / 83.7 |
| fold 2 | cycling, dancing, listening to music, sitting, sleeping | 69.1 / 49.2 | 53.7 / 83.9 | 70.7 / 61.2 | 62.7 / 82.6 | 81.1 / 61.5 | 69.4 / 84.8 |
| pooled | all 15 (each when unseen) | 64.9 | 43.0 | 65.7 | 59.3 | 77.9 | 67.4 |

Heads and α* are trained or chosen on the 10 seen activities of each fold only.

## Open-set retrieval (protocol F): mAP (%) by class group, all images as leave-one-out queries

| Method | Novel classes | Overlapping classes | All classes |
|---|---|---|---|
| Stand-in (HAR validation) | n = 368 | n = 761 | n = 1,129 |
| V0 frozen DINOv2 | 33.34 | 44.58 | 40.91 |
| V1 SupCon-256 head | 68.44 | 78.96 | 75.53 |
| V2 blend α = 0.5 | 59.09 | 70.68 | 66.90 |
| V3 blend α* | 43.87 | 55.61 | 51.78 |
| V4 rank fusion | 57.15 | 67.99 | 64.46 |
| V5 hidden layer | 54.36 | 65.76 | 62.04 |
| V6 adaptive blend | 67.11 | 77.66 | 74.22 |
| V0 frozen + re-ranking | 42.12 | 54.70 | 50.60 |
| V6 + re-ranking | 72.76 | 80.06 | 77.68 |

Overlap with the 15 HAR activities was mapped before scoring (by an AI assistant, see the text); ambiguous classes count only in 'all'. Nothing was tuned on external data. Blends on the CE-256 head are in open_set_ce.csv.

## Open-set retrieval (protocol F) with the CE-256 head: mAP (%) by class group

| Method | Novel classes | Overlapping classes | All classes |
|---|---|---|---|
| Stand-in (HAR validation) | n = 368 | n = 761 | n = 1,129 |
| V1 SupCon-256 head (CE) | 64.69 | 74.95 | 71.61 |
| V2 blend α = 0.5 (CE) | 57.51 | 68.43 | 64.87 |
| V3 blend α* (CE) | 43.33 | 54.64 | 50.95 |
| V4 rank fusion (CE) | 56.04 | 66.76 | 63.27 |
| V5 hidden layer (CE) | 53.00 | 61.60 | 58.79 |
| V6 adaptive blend (CE) | 63.40 | 73.67 | 70.33 |

Overlap with the 15 HAR activities was mapped before scoring (by an AI assistant, see the text); ambiguous classes count only in 'all'. Nothing was tuned on external data.

## Family B tests (Holm within each dataset; BU101 confirmatory, Stanford-40 replication) and H8

| Test | Comparison | Δ (pp) | 95% CI | p | Outcome |
|---|---|---|---|---|---|
| H6 (Stand-in (HAR validation), exploratory) | V2 vs. V1 head, novel classes | -9.35 | [-10.29, -8.41] | < 0.001 | fails |
| H7 (Stand-in (HAR validation), exploratory) | V2 vs. V0 frozen, all classes | +25.99 | [+25.17, +26.80] | < 0.001 | passes |
| exploratory (Stand-in (HAR validation)) | V6 vs. V1 head, novel classes | -1.33 | [-1.65, -1.01] | < 0.001 |  |
| exploratory (Stand-in (HAR validation)) | V6 vs. V0 frozen, all classes | +33.31 | [+32.24, +34.36] | < 0.001 |  |
| exploratory (Stand-in (HAR validation)) | V6 + re-ranking vs. V1 head, novel classes | +4.33 | [+3.65, +5.06] | < 0.001 |  |
| exploratory (Stand-in (HAR validation)) | V6 + re-ranking vs. V0 frozen, all classes | +36.76 | [+35.63, +37.88] | < 0.001 |  |
| H8 (HAR, protocol A) | V2 vs. V1 head, non-inferiority | -8.05 | [-9.21, -6.93] |  | fails |

H6 and H7 pass if p (Holm) < 0.05 and Δ ≥ 1 pp. H8 passes if the 90% lower bound of Δ is > −1 pp.

## Scale (protocol E): exact search over the official gallery plus COCO no-person distractors

| Method | mAP, +10k | P@10, +10k | mAP, +50k | P@10, +50k |
|---|---|---|---|---|
| Frozen DINOv2 | 37.56 | 60.33 | 32.49 | 56.87 |
| SupCon-256 | 58.27 | 76.44 | 46.98 | 70.20 |
| V2 blend α = 0.5 | 60.58 | 76.31 | 53.00 | 72.69 |
| V6 adaptive blend | 63.64 | 78.82 | 55.05 | 75.73 |
| Frozen DINOv2 + re-ranking | 50.84 | 64.47 | 47.06 | 60.87 |
| V6 + re-ranking | 72.32 | 79.58 | 69.71 | 78.60 |

All values in %. The no-distractor numbers are in the main results table (protocol A).

## Scale (protocol E): approximate search with FAISS

| Distractors | Embedding | Index | Recall@10 | AP@1000 (%) | Latency (ms/query) | Memory (MB) |
|---|---|---|---|---|---|---|
| +10k | Frozen DINOv2 | flat | 1.000 | 37.26 | 1.12 | 16.9 |
| +10k | Frozen DINOv2 | IVF, nprobe 16 | 0.991 | 37.03 | 0.07 | 17.6 |
| +10k | Frozen DINOv2 | HNSW, efSearch 64 | 0.995 | 37.99 | 0.12 | 19.9 |
| +10k | SupCon-256 | flat | 1.000 | 58.50 | 0.59 | 11.3 |
| +10k | SupCon-256 | IVF, nprobe 16 | 0.989 | 57.82 | 0.06 | 11.8 |
| +10k | SupCon-256 | HNSW, efSearch 64 | 1.000 | 58.53 | 0.11 | 14.2 |
| +50k | Frozen DINOv2 | flat | 1.000 | 32.10 | 5.34 | 78.3 |
| +50k | Frozen DINOv2 | IVF, nprobe 16 | 0.981 | 32.41 | 0.18 | 80.1 |
| +50k | Frozen DINOv2 | HNSW, efSearch 64 | 0.967 | 32.55 | 0.19 | 92.2 |
| +50k | SupCon-256 | flat | 1.000 | 47.29 | 3.99 | 52.2 |
| +50k | SupCon-256 | IVF, nprobe 16 | 0.983 | 46.94 | 0.12 | 53.6 |
| +50k | SupCon-256 | HNSW, efSearch 64 | 0.999 | 47.71 | 0.15 | 66.1 |

One CPU thread. Recall@10 is the overlap with exact search; AP@1000 scores the top 1,000 results. IVF uses nlist = 4√N. The SupCon-256 index uses the seed-0 head.

