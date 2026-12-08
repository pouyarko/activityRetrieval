# Stage 2: trained heads (run tonight, about 30 minutes in total)

Put both scripts in your pilot folder, next to `results/` (which holds the pilot's `manifest.csv`) and `dataset.zip`.

## 1. Environment (RTX 5070 laptop)

The RTX 50 series needs a CUDA 12.8 (or newer) build of PyTorch:

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy pillow scikit-learn
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Smoke test (about 1 minute, synthetic data)

```sh
python run_heads.py --smoke smoke_out
```

This runs the whole pipeline, including the PyTorch head training, on fake features. It must finish without errors before you go on.

## 3. Cache features (estimated 5-15 minutes on the laptop GPU)

```sh
python extract_features.py dataset.zip results features.npz
# or, with the pilot's exact local DINOv2 files:
python extract_features.py dataset.zip results features.npz --dino-source ./dinov2-source --dino-checkpoint ./dinov2_vits14_pretrain.pth
```

The last lines must print a **reproduction check** close to 42.71% (clean) and 31.43% (blurred).
On Windows, if the DataLoader workers fail, add `--workers 0`.

## 4. Train and evaluate (estimated 10-20 minutes)

```sh
python run_heads.py features.npz heads_results
```

This runs 33 head trainings: 12 tuning runs, plus 3 dimensions x 2 objectives x 3 seeds, plus 3 blur-aware runs.
It also fits PCA whitening, LDA and a linear probe, and computes the planned statistics.
Tuning uses only the reserved validation images. The official query and gallery sets are not touched.

## 5. Send back

Upload `heads_results/log.txt` and `heads_results/summary_heads.json` in the chat. The report's results table and abstract will be updated from them.

## Free Colab fallback

Runtime > Change runtime type > T4 GPU. Upload `dataset.zip`, the `results/` folder and both scripts, then run steps 3 and 4 with `!python ...`. Colab already has torch, numpy, pillow and scikit-learn.
