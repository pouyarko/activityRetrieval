# Preliminary work for the proposal presentation

**CS433/CS533 Information Retrieval Systems**  
**Pouya Rashidi Kia, Aydin Ranjbaran, and Amir Aliyev**  
**Bilkent University, November 24, 2026**

## Executive summary

We audited all 12,593 images in the course-recommended Human Activity Retrieval dataset and ran three retrieval baselines on a training-derived validation split. All images decoded and annotation keys matched the archive. Exact RGB pixel hashing identified 10 training images that also occur in the official test partitions, plus 100 redundant training copies after removing those overlaps. One official gallery image exactly matches an official query image. We reserved the official query and gallery sets for final retrieval scoring.

The pilot uses 150 queries and a clean gallery of 990 images, with 10 queries and 66 gallery images per activity across 15 activities. Frozen DINOv2 reached **42.71% clean mAP**, compared with **30.91%** for pretrained ResNet-50 and **10.17%** for RGB histograms. Blurring only the query images reduced DINOv2 mAP to **31.43%**. These results establish an initial frozen-model baseline and show that retrieval is sensitive to blur. The contrastive-training hypothesis remains open.

## Slide 1 to add after “How we measure and stress-test”

**Dataset audit and pilot split**

- **12,593 images** decoded successfully. The archive has 11,443 training images, 1,000 official gallery images and 150 official queries.
- **110 training files excluded**: 10 exact matches with official test images and 100 redundant copies within the retained training pool.
- **Pilot:** 150 queries and 990 gallery images sampled from a stratified validation set drawn from the cleaned training partition. All 15 activities are represented.
- One exact gallery–query match was found in the official sets. Near-duplicate screening is pending.

**Say (~55 seconds).** “We started by checking that every image decodes and has an annotation. The filenames were unique across the three original partitions, but comparing decoded pixels showed ten training images that also appear in the official test sets. We excluded those and removed one hundred redundant training copies. We then drew a balanced pilot from validation images: ten queries and sixty-six gallery images per activity. We also found a direct duplicate between one official query and the gallery, which we’ll account for in final evaluation.”

## Slide 2 to add

**Preliminary retrieval results**

| Method | Clean mAP | Clean P@5 | Clean P@10 | Blurred-query mAP |
|---|---:|---:|---:|---:|
| Uniform random ranking (expected) | 7.28% | 6.67% | 6.67% | 7.28% |
| RGB histogram | 10.17% | 15.07% | 14.27% | 9.98% |
| Frozen ResNet-50 | 30.91% | 48.80% | 45.47% | 18.00% |
| Frozen DINOv2 ViT-S/14 | **42.71%** | **66.53%** | **62.87%** | **31.43%** |

*Validation pilot with 150 queries and 990 gallery images. The blur condition applies Gaussian blur with radius 3 at native resolution to queries only. All measured models use the same gallery and exact cosine ranking.*

**Say (~75 seconds).** “Precision at five tells us how many of the first five results show the same activity. DINOv2 averaged about 3.3 out of five. Mean average precision also rewards placing the relevant images near the top across the full ranking. DINOv2 scored 42.7 percent mAP, roughly 11.8 percentage points ahead of ResNet-50. We ran a first robustness check using the same queries with Gaussian blur and the same clean gallery. DINOv2 lost about 11.3 percentage points. That makes it the strongest baseline we measured and gives us a concrete target for the supervised contrastive model.”

**Optional detail for questions.** The paired, class-stratified 95% bootstrap interval for the clean DINOv2 minus ResNet-50 mAP gap is **+9.88 to +13.71 percentage points** over queries, conditional on the fixed gallery. The DINOv2 minus histogram gap is **+32.55 points** with a 95% interval of **+30.48 to +34.60 points**. Exploratory paired sign-randomization tests used 10,000 draws and Holm correction across the two clean comparisons. These intervals describe variability across pilot queries. They do not quantify transfer to a different dataset or variability across trained models.

## Slide 3 to add if time permits

**Qualitative example: cycling query**

Insert `results/cycling_top5.png`. It shows the actual rankings for the first sampled cycling query. Matching activity labels among the top five were **0/5** for the RGB histogram, **4/5** for ResNet-50, and **5/5** for DINOv2. The ResNet-50 rank-four result is labeled *running* and shows a road race with wheeled equipment. The panel labels come from the dataset. The texting panel is available as a backup.

**Say (~40 seconds).** “Here is one actual query from the pilot. The color histogram ranked five images from other activities. ResNet-50 ranked four cycling images, and DINOv2 ranked five. One ResNet result is a running image that also contains wheeled equipment. The model might be using that shared visual cue, although the ranking alone can’t establish why it made the match. In the aggregate results, DINOv2 averaged 86.4 percent AP for cycling and 27.6 percent for texting, with ten queries per class.”

## How to fit ten minutes

| Time | Material |
|---|---|
| 0:00–0:30 | Title, research question and one-line agenda |
| 0:30–2:00 | Retrieval task, motivation and one user example |
| 2:00–2:45 | Dataset and label-based relevance |
| 2:45–4:45 | Embeddings, ranking, training comparisons and metrics |
| 4:45–7:45 | Audit, quantitative pilot, and one real retrieval example |
| 7:45–8:30 | Hypotheses and what the pilot established |
| 8:30–9:30 | Work plan and conclusion |
| 9:30–10:00 | Buffer |

The two supplied decks contain the same nine slides of text. Fold “Who would use it” into one sentence on the motivation slide if time is tight. Add the short agenda after the title and put the three result slides after the metrics slide. End with a conclusion and a reference slide, and renumber in the course’s slide/total format. Keep the example on the original problem slide explicitly illustrative.

**Closing line.** “The pilot establishes a clean and blurred reference point for frozen image features. Our next experiment uses DINOv2 with matched projection heads and compares cross-entropy with supervised contrastive learning to test whether the ranking improves.”

## Questions to prepare for

**Why can a classifier help, and why test contrastive loss?** Cross-entropy trains an embedding to support class prediction. Supervised contrastive loss directly organizes the embedding space by pulling same-label examples together relative to other labels. For the main comparison, use the same DINOv2 backbone, projection head, and data split. Compare both trained embeddings against the frozen features.

**What is mAP here?** For each query, average the precision at ranks where a matching activity appears, dividing by the total number of relevant gallery images. Average that number over all 150 queries. P@5 and P@10 describe the first screen of results. The pilot uses 66 relevant gallery images per query.

**Why does chance mAP differ from chance P@5?** The latter is exactly the relevant fraction, 66/990. In a finite random ranking, AP computes precision only at ranks occupied by relevant items. Its expected value is slightly higher here, at 7.28%.

**Did you train the proposed model?** The measured pilot includes inference with frozen pretrained ResNet-50 and DINOv2, plus the color baseline. CLIP, supervised contrastive training, cross-entropy training and partial fine-tuning are upcoming comparisons.

**Does the pilot prove that the model understands activities?** The measured relevance criterion is a shared activity label. Models can benefit from correlated cues such as bicycles, phones, people, backgrounds or image sources. Blur at one setting measures sensitivity to one image degradation. The next robustness tests cover multiple severities, JPEG compression and brightness changes.

**What will you do about duplicates?** Fit and validation come from the cleaned training pool. For the official query–gallery overlap, report the standard scoring protocol alongside a sensitivity check that excludes the exact match for its corresponding query. Audit resized, cropped or recompressed candidate duplicates before final scoring and document the policy.

**Why exact cosine search?** A gallery with 990 images can be scored directly by a matrix product with the unit-normalized query. Exact ranking lets us measure the quality of the image representation without adding approximation from the search index.

## References for the deck

- P. Grover. *Human Activity Retrieval*. Kaggle dataset, version 1. https://www.kaggle.com/datasets/prathamgrover/human-activity-retrieval
- K. He, X. Zhang, S. Ren and J. Sun. *Deep Residual Learning for Image Recognition*. CVPR, 2016. https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html
- A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision*. ICML, 2021. https://proceedings.mlr.press/v139/radford21a.html
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. https://arxiv.org/abs/2304.07193
- P. Khosla et al. *Supervised Contrastive Learning*. NeurIPS, 2020. https://proceedings.neurips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html
