"""Saved 15-class heads (models/<name>_seed<s>.pt), shared by index_bench.py, the demo and the final run.

A head is trained once with the setting run_heads.py chose (read from its summary) and saved; training is
deterministic, so the saved head is the same model whose numbers run_heads.py reported.
"""
import json
from pathlib import Path
from types import SimpleNamespace

MODELS = Path("models")
SUMMARY = Path("heads_results_w6") / "summary_heads.json"


def get_head(d, name, seed, device, models_dir=MODELS, summary=SUMMARY):
    import torch
    from adaptive_dev import load_head
    from run_heads import train_head
    path = Path(models_dir) / f"{name}_seed{seed}.pt"
    if path.exists():
        return load_head(path, device)
    cfg = json.loads(Path(summary).read_text())["methods"][name]["config"]
    objective = "ce" if name.startswith("ce") else "supcon"
    args = SimpleNamespace(epochs=60, eval_every=5, per_class=16)
    views = ("clean", "aug", "blur") if cfg.get("blur_views") else ("clean", "aug")
    emb, val, epoch = train_head(d, objective, cfg, cfg["dim"], seed, views, args, device,
                                 degrade_p=cfg.get("degrade_p", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": emb.head.state_dict(), "mu": emb.mu, "sd": emb.sd, "config": cfg, "seed": seed,
                "val_loo_map": val, "best_epoch": epoch, "classes": d["classes"]}, path)
    print(f"trained and saved {path} (val {val:.4f}, epoch {epoch})", flush=True)
    return load_head(path, device)
