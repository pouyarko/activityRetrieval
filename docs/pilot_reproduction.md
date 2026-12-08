# Reproducing the CS433/CS533 pilot

The study uses version 1 of Pratham Grover's [Human Activity Retrieval dataset](https://www.kaggle.com/datasets/prathamgrover/human-activity-retrieval). Download its ZIP and name it `dataset.zip`. The ZIP used for this run has SHA-256 `593595a2a1fd83c6eace97db543a2a338a434cf7188fa2592559a12dc8d24024`. The package includes the evaluation scripts, numerical outputs, split manifest, and rendered retrieval examples. Download the source dataset and model weights separately.

This run used Python 3.12, NumPy 2.3.5, Pillow 13.0.0, PyTorch 2.15.0+cpu and torchvision 0.29.2+cpu. The panel renderer uses DejaVu Sans and DejaVu Sans Bold. CPU inference is sufficient. Use an empty output directory to regenerate the dataset audit and manifest.

```sh
python -m pip install numpy Pillow
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python run_pilot.py dataset.zip replicated_results --method rgb_histogram
python run_pilot.py dataset.zip replicated_results --method resnet50
```

The second command uses torchvision's ResNet-50 IMAGENET1K_V2 weights (`resnet50-11ad3fa6.pth`, SHA-256 `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`). For DINOv2, unpack the [exact source archive](https://codeload.github.com/facebookresearch/dinov2/zip/7764ea0f912e53c92e82eb78a2a1631e92725fc8) and download the [ViT-S/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) with SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. Pass the extracted repository directory below.

```sh
python run_pilot.py dataset.zip replicated_results --method dinov2 \
  --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
python summarize_pilot.py dataset.zip replicated_results
```

Run methods sequentially on a new output directory. The first run generates `audit.json` and `manifest.csv`. Subsequent runs reuse that manifest, and the summary script verifies that clean and blurred query IDs match across methods.

- `audit.json` reports image decoding and exact pixel duplicates, checked after EXIF orientation correction and RGB conversion.
- `manifest.csv` records the deterministic training/validation allocation. The pilot gallery and queries are both inside the training-derived validation split.
- `*_metrics.csv` holds per-query AP, P@5 and P@10 for clean and blurred queries. The blur uses Pillow GaussianBlur radius 3 at native image resolution, before the model's resizing. The same clean gallery is used twice.
- `*_examples.csv` records the top-five clean rankings for the first sampled cycling and texting query. The query selection is fixed by the manifest and does not depend on outcomes.
- `summary.json` includes the analytic expected random score, aggregate and per-activity metrics, stratified paired bootstrap intervals across queries conditional on the fixed gallery, and two exploratory paired sign-randomization comparisons with Holm adjustment. Each resampling calculation used 10,000 draws.
- `*_top5.png` visualizes the actual retrieved photos. All photos are from the Kaggle dataset above.

Exact pixel hashing does not detect cropped, resized, or re-encoded near duplicates. The official gallery and query partitions were inspected for integrity and overlap, but all scoring used the training-derived validation images.
