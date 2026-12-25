"""W14: build every report exhibit (PRD "Final report" list) from one scoring run's outputs.

Reads <results>/summary.json and <results>/per_query/*.csv (written by final_eval.py), index_results/ (W10/W11
development benchmark, for the insertion figure), the manifests, and the cached features in $IRS_CACHE (default C:/data/final_cache)
(qualitative panels only). Nothing is re-scored except the top-5 lists drawn in the qualitative figure.

Outputs in <out>/:
  tables/<name>.csv, tables/<name>.tex (booktabs, for the ACM report), tables.md (all tables, for review)
  figures/<name>.pdf + .png (300 dpi)
  index.md (exhibit list, sources, selection rules)

Figures from a rehearsal are stamped "REHEARSAL" so they cannot be mistaken for final results.

Usage
  python make_exhibits.py                      # results_final/ if it exists, else final_rehearsal/
  python make_exhibits.py --results final_rehearsal --out exhibits_rehearsal
  python make_exhibits.py --skip qualitative   # no image reading / feature cache needed
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("IRS_CACHE", Path(os.environ.get("IRS_DATA", "C:/data")) / "final_cache"))

# reference palette (dataviz skill, light mode): categorical slots 1-3 + neutral reference
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
GOOD, BAD = "#008a17", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

NAMES = {
    "frozen": "Frozen DINOv2", "V0_frozen": "V0 frozen DINOv2", "clip_vitb16": "CLIP ViT-B/16",
    "pca_white": "PCA whitening", "lda": "LDA", "linear_probe": "Linear probe",
    "ce_128": "CE-128", "ce_256": "CE-256", "ce_512": "CE-512",
    "supcon_128": "SupCon-128", "supcon_256": "SupCon-256", "supcon_512": "SupCon-512",
    "supcon_blur_256": "SupCon-256 + blur views", "robust_256": "Robust-256", "finetune_256": "Fine-tuned SupCon-256",
    "V1_head": "V1 SupCon-256 head", "V1_head_ce": "V1 CE-256 head",
    "V2_blend05": "V2 blend α = 0.5", "V3_blendstar": "V3 blend α*", "V4_rrf": "V4 rank fusion",
    "V5_hidden": "V5 hidden layer", "V6_adaptive": "V6 adaptive blend",
    "frozen_rerank": "Frozen DINOv2 + re-ranking", "V0_frozen_rerank": "V0 frozen + re-ranking",
    "V6_adaptive_rerank": "V6 + re-ranking",
}
TYPE_NAMES = {"gaussian_blur": "Gaussian blur", "jpeg": "JPEG", "low_light": "Low light",
              "motion_blur": "Motion blur", "gaussian_noise": "Gaussian noise", "low_resolution": "Low resolution"}


def name(m):
    if m.endswith("_ce") and m[:-3] in NAMES:
        return NAMES[m[:-3]] + " (CE)"
    return NAMES.get(m, m)


def pct(x, nd=2):
    return f"{100 * x:.{nd}f}"


def ci(t):
    return f"[{t['ci95_pp'][0]:+.2f}, {t['ci95_pp'][1]:+.2f}]"


def pval(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ============================================================================ tables
TEX_SUB = {"α": r"$\alpha$", "±": r"$\pm$", "Δ": r"$\Delta$", "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$",
           "%": r"\%", "&": r"\&", "_": r"\_", "#": r"\#", "<": r"$<$", ">": r"$>$", "−": "--", "–": "--", "√": r"$\surd$", "✓": r"$\checkmark$",
           "✗": r"$\times$"}


def tex(s):
    return "".join(TEX_SUB.get(ch, ch) for ch in str(s))


class Tables:
    def __init__(self, out, stamp):
        self.dir = out / "tables"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.md = [f"# Tables ({stamp})\n"]

    def add(self, key, caption, header, rows, note="", align=None):
        with (self.dir / f"{key}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        align = align or "l" + "r" * (len(header) - 1)
        # ACM sigconf is two-column (one column holds ~55 characters at \small): a table up to 60 characters wide stays
        # in one column, up to 85 is scaled down to the column width, and wider tables span both columns (table*); a
        # table* wider than ~140 characters is scaled down to the text width
        widths = [max(len(str(r[i])) for r in [header] + [r for r in rows if r != "---"]) for i in range(len(header))]
        width = sum(widths) + 2 * len(header)
        env = "table*" if width > 85 else "table"
        scale = (env == "table" and width > 60) or width > 140
        box = r"\columnwidth" if env == "table" else r"\textwidth"
        lines = [rf"\begin{{{env}}}[tbp]", r"\centering", r"\small", rf"\caption{{{tex(caption)}}}", rf"\label{{tab:{key}}}"]
        lines += [rf"\resizebox{{{box}}}{{!}}{{%"] if scale else []
        lines += [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(tex(h) for h in header) + r" \\", r"\midrule"]
        for r in rows:
            lines.append(r"\midrule" if r == "---" else " & ".join(tex(c) for c in r) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}" + ("}" if scale else "")]
        if note:
            lines.append(rf"\par\smallskip\footnotesize {tex(note)}")
        lines.append(rf"\end{{{env}}}")
        (self.dir / f"{key}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        md = [f"## {caption}\n", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows if r != "---"]
        self.md += md + ([f"\n{note}"] if note else []) + [""]

    def write(self, out):
        (out / "tables.md").write_text("\n".join(self.md) + "\n", encoding="utf-8")


# ============================================================================ figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 5,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
    return plt


class Figures:
    def __init__(self, out, rehearsal):
        self.dir = out / "figures"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rehearsal = rehearsal
        self.plt = setup_mpl()

    def save(self, fig, key):
        if self.rehearsal:
            fig.text(0.0, 1.0, "REHEARSAL (pilot split, not final results)", ha="left", va="bottom",
                     fontsize=6.5, color=BAD, transform=fig.transFigure)
        for ext in ("pdf", "png"):
            fig.savefig(self.dir / f"{key}.{ext}")
        self.plt.close(fig)


# ============================================================================ helpers
def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def seed_sd(e):
    s = e.get("seed_mAPs", [])
    return float(np.std(s, ddof=1)) if len(s) > 1 else None


def map_pm(e):
    sd = seed_sd(e)
    return pct(e["mAP"]) + (f" ± {100 * sd:.2f}" if sd is not None else "")


MAIN_ORDER = ["frozen", "clip_vitb16", "pca_white", "lda", "linear_probe", "---",
              "ce_128", "ce_256", "ce_512", "supcon_128", "supcon_256", "supcon_512", "supcon_blur_256", "robust_256",
              "finetune_256", "---", "V2_blend05", "V3_blendstar", "V4_rrf", "V5_hidden", "V6_adaptive",
              "---", "frozen_rerank", "V6_adaptive_rerank"]


# ============================================================================ exhibits
def ex_data(T, S, args):
    man = read_csv(ROOT / "results_w1" / "manifest.csv")
    roles = Counter(r["role"] for r in man)
    from near_dup_audit import official_items
    with ZipFile(ROOT / "dataset.zip") as z:
        off = Counter(r["role"] for r in official_items(z))  # file listing only; no image is read
        n_train = sum(1 for n in z.namelist() if "/train/" in n and n.lower().endswith(".jpg"))
    kept = sum(roles.values())
    rows = [["HAR", "fit (training)", "15", f"{roles['fit']:,}", "head training"],
            ["HAR", "reserved validation", "15", f"{roles['reserved_validation']:,}", "model selection"],
            ["HAR", "pilot query / gallery", "15", f"{roles['pilot_query']:,} / {roles['pilot_gallery']:,}", "development"],
            ["HAR", "removed by the audits", "", f"{n_train - kept:,}", "19 copies of official images, 100 redundant training copies"],
            ["HAR", "official query / gallery", "15", f"{off.get('official_query', 0):,} / {off.get('official_gallery', 0):,}",
             "scored once (final run)"], "---"]
    review = read_csv(ROOT / "results_ext" / "near_dup_external" / "review.csv")
    F = S["protocols"].get("F", {})
    for ds, label in (("bu101", "BU101"), ("stanford40", "Stanford-40")):
        man_e = read_csv(ROOT / "results_ext" / f"manifest_{ds}.csv")
        drop = sum(1 for r in review if r["kind"] == f"{ds}_vs_har" and r["confirmed"].strip().lower() == "y")
        groups = Counter(F[ds]["class_group"].values()) if ds in F and "class_group" in F[ds] else None
        gtxt = ", ".join(f"{groups[g]} {g}" for g in ("overlapping", "novel", "ambiguous") if groups and groups[g]) \
            if groups else "mapping pending"
        rows.append([label, "all images (leave-one-out)", str(len({r["class"] for r in man_e})),
                     f"{len(man_e) - drop:,}", f"{drop} copies of HAR images dropped; classes: {gtxt}"])
    n_bs = sum(1 for r in review if r["kind"] == "bu101_vs_stanford40")
    T.add("data", "Data partitions after both near-duplicate audits", ["Dataset", "Partition", "Classes", "Images", "Note"],
          rows, note=f"External copies were confirmed by eye (pHash ≤ 8 or DINOv2 cosine ≥ 0.95). BU101 and Stanford-40 "
                     f"share {n_bs:,} near-duplicate pairs with each other; each is scored separately, so this does not "
                     f"leak across query and gallery.", align="llrrl")


def ex_main(T, S, args):
    rows = []
    P = S["protocols"]
    for m in MAIN_ORDER:
        if m == "---":
            rows.append("---")
            continue
        if m not in P["A"]["methods"]:
            continue
        a, b = P["A"]["methods"][m], P.get("B", {}).get("methods", {}).get(m)
        rows.append([name(m), map_pm(a), pct(a["mP@5"]), pct(a["mP@10"]), pct(a["mMAP@R"]),
                     map_pm(b) if b else "", pct(b["mMAP@R"]) if b else ""])
    while rows and rows[-1] == "---":
        rows.pop()
    T.add("main_results", "Main results on the 15 HAR activities (protocol A: official queries vs. gallery; "
                          "protocol B: leave-one-out in the gallery)",
          ["Method", "A mAP", "A P@5", "A P@10", "A MAP@R", "B mAP", "B MAP@R"], rows,
          note="All values in %. ± is the SD over 3 training seeds (per-query AP is averaged over seeds). "
               "Blends V2–V6 use the SupCon-256 head; their CE versions are in main_results_ce_blends.csv.")
    ce = [[name(m), map_pm(P["A"]["methods"][m]), map_pm(P["B"]["methods"][m]) if "B" in P else ""]
          for m in P["A"]["methods"] if m.endswith("_ce")]
    if ce:
        T.add("main_results_ce_blends", "Blends built on the CE-256 head (protocols A and B)", ["Method", "A mAP", "B mAP"], ce)
    # tests
    tA = P["A"]["tests"]
    rows = []
    for proto, fam in (("A", tA["family_A_holm"]), ("B", P.get("B", {}).get("tests", {}).get("family_A_holm_B", {}))):
        for k, t in fam.items():
            hyp = k.split("_")[0]
            vs = {"H1": "SupCon-256 vs. frozen", "H2": "SupCon-256 vs. CE-256"}.get(hyp, f"SupCon-256 vs. {name(S['config']['cheap_projection_for_H3'])}")
            rows.append([f"{hyp} ({proto})", vs, f"{t['delta_pp']:+.2f}", ci(t), pval(t["p_holm"]),
                         "yes" if t["p_holm"] < 0.05 else "no"])
    rows.append("---")
    h4 = tA["H4_supcon128_over_512"]
    rows.append(["H4 (A)", "SupCon-128 / SupCon-512 mAP ratio", f"{h4['ratio']:.3f}", f"[{h4['ci95'][0]:.3f}, {h4['ci95'][1]:.3f}]",
                 "", "passes" if h4["passes"] else "fails"])
    h8 = tA["H8_V2_vs_V1_noninferiority"]
    rows.append(["H8 (A)", "V2 blend vs. SupCon-256 head (non-inferiority)", f"{h8['delta_pp']:+.2f}", ci(h8), "",
                 "passes" if h8["passes"] else "fails"])
    ft = tA["exploratory"].get("finetune256_vs_supcon256")
    if ft:
        rows.append(["exploratory", "Fine-tuned vs. SupCon-256 head", f"{ft['delta_pp']:+.2f}", ci(ft), pval(ft["p"]), ""])
    rr = tA["exploratory"].get("V6_adaptive_rerank_vs_supcon256")
    if rr:
        rows.append(["exploratory", "V6 + re-ranking vs. SupCon-256 head", f"{rr['delta_pp']:+.2f}", ci(rr), pval(rr["p"]), ""])
    T.add("family_A_tests", "Family A tests (Holm-corrected within each protocol) and H4, H8",
          ["Test", "Comparison", "Δ (pp)", "95% CI", "p (Holm)", "Significant / outcome"], rows,
          note="Δ is the paired mAP difference in percentage points; 95% CI from a class-stratified bootstrap; p from a "
               "paired sign-flip test. H4 passes if the ratio's 95% lower bound is ≥ 0.95; H8 if the 90% lower bound "
               "is > −1 pp.", align="llrrrl")


def fig_embedding(Fg, S, args):
    plt = Fg.plt
    A = S["protocols"]["A"]["methods"]
    dims = [128, 256, 512]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for fam, col, lab in (("supcon", BLUE, "SupCon"), ("ce", ORANGE, "Cross-entropy")):
        y = [100 * A[f"{fam}_{d}"]["mAP"] for d in dims]
        sd = [100 * (seed_sd(A[f"{fam}_{d}"]) or 0) for d in dims]
        ax.errorbar(dims, y, yerr=sd, color=col, marker="o", capsize=3, label=lab)
        ax.annotate(lab, (dims[-1], y[-1]), xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=7.5)
    v = 100 * A["linear_probe"]["mAP"]
    ax.axhline(v, color=GRAY, ls="--", lw=1.2)
    ax.annotate(f"Linear probe (15-d) {v:.1f}", (dims[0], v), xytext=(0, 3), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims, [str(d) for d in dims])
    ax.minorticks_off()
    ax.set_xlim(110, 800)
    lo = min(100 * (A[f"{f}_{d}"]["mAP"] - (seed_sd(A[f"{f}_{d}"]) or 0)) for f in ("ce", "supcon") for d in dims)
    ax.set_ylim(np.floor(lo - 2), np.ceil(max(v, 100 * A["supcon_128"]["mAP"]) + 2))
    ax.set_xlabel("Embedding size d")
    ax.set_ylabel("mAP (%), protocol A")
    ax.set_title(f"Frozen DINOv2 (384-d): {100 * A['frozen']['mAP']:.1f}", fontsize=7, color=INK2, loc="left")
    Fg.save(fig, "embedding_size")


def ex_robustness(T, Fg, S, args):
    import degrade
    plt = Fg.plt
    C = S["protocols"]["C"]
    by = C["mAP_by_condition"]
    series = (("frozen", GRAY, "Frozen DINOv2"), ("supcon_256", BLUE, "SupCon-256"), ("robust_256", ORANGE, "Robust-256"))
    types = degrade.TRAIN_TYPES + degrade.HELD_OUT_TYPES
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2), sharey=True)
    for ax, t in zip(axes.flat, types):
        for m, col, lab in series:
            y = [100 * by["clean"][m]] + [100 * by[degrade.condition_name(t, s)][m] for s in (1, 2, 3)]
            ax.plot([0, 1, 2, 3], y, color=col, marker="o", label=lab)
        role = "training type" if t in degrade.TRAIN_TYPES else "held-out type"
        ax.set_title(f"{TYPE_NAMES.get(t, t)} ({role})")
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
    for ax in axes[:, 0]:
        ax.set_ylabel("mAP (%)")
    for ax in axes[1]:
        ax.set_xlabel("Severity")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    Fg.save(fig, "robustness")
    # summary table
    rows = []
    for m in ("frozen", "clip_vitb16", "linear_probe", "lda", "ce_256", "supcon_256", "supcon_blur_256", "robust_256",
              "finetune_256", "V2_blend05", "V6_adaptive", "frozen_rerank", "V6_adaptive_rerank"):
        if m in C["mAP_train_types"]:
            rows.append([name(m), pct(by["clean"][m]), pct(C["mAP_train_types"][m]), pct(C["mAP_held_out_types"][m])])
    T.add("robustness_summary", "Robustness (protocol C): mAP on clean queries and averaged over the 9 training-type "
                                "and 9 held-out-type conditions", ["Method", "Clean", "Training types", "Held-out types"], rows)
    t = C["tests"]
    rows = [["H5a", "Robust-256 vs. SupCon-256, training types", f"{t['H5a_robust_vs_supcon_train_types']['delta_pp']:+.2f}",
             ci(t["H5a_robust_vs_supcon_train_types"]), pval(t["H5a_robust_vs_supcon_train_types"]["p"]), ""],
            ["H5b", "Robust-256 vs. SupCon-256, clean (non-inferiority)", f"{t['H5b_noninferiority_clean']['delta_pp']:+.2f}",
             ci(t["H5b_noninferiority_clean"]), "", "passes" if t["H5b_noninferiority_clean"]["passes"] else "fails"],
            ["E-held", "Robust-256 vs. SupCon-256, held-out types", f"{t['E_held_robust_vs_supcon_held_out']['delta_pp']:+.2f}",
             ci(t["E_held_robust_vs_supcon_held_out"]), pval(t["E_held_robust_vs_supcon_held_out"]["p"]), "exploratory"]]
    T.add("robustness_tests", "Robustness tests (protocol C)", ["Test", "Comparison", "Δ (pp)", "95% CI", "p", "Outcome"],
          rows, note="H5b passes if the 90% lower bound of Δ is > −1 pp.", align="llrrrl")


def ex_unseen(T, Fg, S, args):
    plt = Fg.plt
    D = S["protocols"]["D"]
    folds = sorted(D["folds"])
    show = [m for m in ("supcon_256", "V3_blendstar", "V6_adaptive", "frozen_rerank", "V6_adaptive_rerank")
            if m in D["folds"][folds[0]]["unseen"]]
    fig, axes = plt.subplots(1, len(show), figsize=(2.35 * len(show), 2.5), sharey=True)
    x = np.arange(len(folds))
    for ax, m in zip(np.atleast_1d(axes), show):
        for j, (sub, col) in enumerate((("seen", BLUE), ("unseen", ORANGE))):
            t = [D["folds"][f][sub][m]["vs_frozen"] for f in folds]
            y = np.array([v["delta_pp"] for v in t])
            err = np.array([[v["delta_pp"] - v["ci95_pp"][0], v["ci95_pp"][1] - v["delta_pp"]] for v in t]).T
            ax.bar(x + (j - 0.5) * 0.38, y, 0.36, color=col, yerr=err, capsize=2, error_kw={"lw": 0.8, "ecolor": INK2},
                   label=f"{sub} activities")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [f"fold {f[-1]}" for f in folds])
        ax.set_title(name(m))
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("mAP gain over frozen (pp)")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    Fg.save(fig, "unseen_activities")
    rows = []
    for f in folds:
        fd = D["folds"][f]
        unseen = fd.get("unseen_classes") or unseen_fallback(int(f[-1]))
        rows.append([f"fold {f[-1]}", ", ".join(unseen).replace("_", " ")] +
                    [f"{pct(fd['unseen'][m]['mAP'], 1)} / {pct(fd['seen'][m]['mAP'], 1)}" for m in ["frozen"] + show])
    pu = D["pooled_unseen"]
    rows.append(["pooled", "all 15 (each when unseen)"] + [pct(pu[m]["mAP"], 1) for m in ["frozen"] + show])
    T.add("unseen_activities", "Unseen activities (protocol D): mAP (%) on unseen / seen activities per fold",
          ["Fold", "Unseen activities"] + [name(m) for m in ["frozen"] + show], rows,
          note="Heads are trained on the 10 seen activities of each fold only. α*, V6 and the re-ranking settings were chosen on validation images that include the unseen activities.", align="ll" + "r" * (1 + len(show)))


def unseen_fallback(k):
    """Unseen classes of fold k (older summaries stored them under a key that the results overwrote)."""
    from folds import fold_groups
    from run_heads import load
    classes = list(load(ROOT / "features_w1.npz")["classes"])
    return [classes[c] for c in fold_groups(classes)[k]]


DS_NAME = {"bu101": "BU101", "stanford40": "Stanford-40", "standin_har_val": "Stand-in (HAR validation)"}


def ex_openset(T, S, args):
    F = S["protocols"]["F"]
    order = ["V0_frozen", "clip_vitb16", "V1_head", "V2_blend05", "V3_blendstar", "V4_rrf", "V5_hidden", "V6_adaptive",
             "V0_frozen_rerank", "V6_adaptive_rerank"]
    order_ce = ["V1_head_ce", "V2_blend05_ce", "V3_blendstar_ce", "V4_rrf_ce", "V5_hidden_ce", "V6_adaptive_ce"]
    groups = ("novel", "overlapping", "all")

    def table(methods):
        rows = []
        for ds in F:
            e = F[ds]
            g_avail = [g for g in groups if g in e["groups"]]
            if rows:
                rows.append("---")
            rows.append([f"{DS_NAME.get(ds, ds)}", *[f"n = {e['groups'][g]['n']:,}" if g in e["groups"] else "" for g in groups]])
            for m in methods:
                if m in e["groups"]["all"]["mAP"]:
                    rows.append([name(m), *[pct(e["groups"][g]["mAP"][m]) if g in g_avail else "" for g in groups]])
        return rows
    note = ("An AI assistant produced the class mapping used for scoring. We checked it by hand. "
            "Ambiguous classes count only in 'all'. Nothing was tuned on external data.")
    if "standin_har_val" in F:
        note = ("Rehearsal only. HAR validation images stand in for the external datasets, "
                "with five activities treated as novel.")
    T.add("open_set", "Open-set retrieval (protocol F): mAP (%) by class group, all images as leave-one-out queries",
          ["Method", "Novel classes", "Overlapping classes", "All classes"], table(order),
          note=note + " Blends on the CE-256 head are in open_set_ce.csv.")
    T.add("open_set_ce", "Open-set retrieval (protocol F) with the CE-256 head: mAP (%) by class group",
          ["Method", "Novel classes", "Overlapping classes", "All classes"], table(order_ce), note=note)
    rows = []
    for ds in F:
        fam = F[ds].get("family_B") or F[ds].get("family_B_exploratory", {})
        kind = "confirmatory" if "family_B" in F[ds] else "exploratory"
        for k, t in fam.items():
            hyp, desc = k.split("_")[0], {"H6": "V2 vs. V1 head, novel classes", "H7": "V2 vs. V0 frozen, all classes"}[k.split("_")[0]]
            rows.append([f"{hyp} ({DS_NAME.get(ds, ds)}, {kind})", desc, f"{t['delta_pp']:+.2f}", ci(t), pval(t["p_holm"]),
                         "passes" if t["passes"] else "fails"])
        for k, lab in (("V6_adaptive_vs_V1_novel", "V6 vs. V1 head, novel classes"), ("V6_adaptive_vs_V0_all", "V6 vs. V0 frozen, all classes"),
                       ("V6_adaptive_rerank_vs_V1_novel", "V6 + re-ranking vs. V1 head, novel classes"),
                       ("V6_adaptive_rerank_vs_V0_all", "V6 + re-ranking vs. V0 frozen, all classes")):
            t = F[ds]["exploratory"].get(k)
            if t:
                rows.append([f"exploratory ({DS_NAME.get(ds, ds)})", lab, f"{t['delta_pp']:+.2f}", ci(t), pval(t["p"]), ""])
    h8 = S["protocols"].get("A", {}).get("tests", {}).get("H8_V2_vs_V1_noninferiority")
    if h8:
        rows.append(["H8 (HAR, protocol A)", "V2 vs. V1 head, non-inferiority", f"{h8['delta_pp']:+.2f}", ci(h8), "",
                     "passes" if h8["passes"] else "fails"])
    T.add("open_set_tests", "Family B tests (Holm within each dataset; BU101 confirmatory, Stanford-40 replication) and H8",
          ["Test", "Comparison", "Δ (pp)", "95% CI", "p", "Outcome"], rows,
          note="H6 and H7 pass if p (Holm) < 0.05 and Δ ≥ 1 pp. H8 passes if the 90% lower bound of Δ is > −1 pp.",
          align="llrrrl")


def fig_alpha(Fg, S, args):
    plt = Fg.plt
    F = S["protocols"]["F"]
    astar = S["config"]["alpha_star"]["supcon_256"]
    dss = list(F)
    fig, axes = plt.subplots(1, len(dss), figsize=(3.4 * len(dss), 2.5), sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], dss):
        cur = F[ds]["alpha_curve_supcon_seed0"]
        for g, col, ls in (("novel", ORANGE, "-"), ("overlapping", BLUE, "-"), ("all", GRAY, "--")):
            if g in cur:
                a = sorted(cur[g], key=float)
                y = [100 * cur[g][k] for k in a]
                ax.plot([float(k) for k in a], y, color=col, ls=ls, marker="o" if g != "all" else None, ms=3.5,
                        lw=2 if g != "all" else 1.2, label=f"{g} classes")
        for av, lab in ((0.5, "α = 0.5 (V2)"), (astar, f"α* = {astar:g} (V3)")):
            ax.axvline(av, color=INK2, lw=0.8, ls=":")
            ax.annotate(lab, (av, 0), xycoords=("data", "axes fraction"), xytext=(2, 3), textcoords="offset points",
                        va="bottom", fontsize=6.5, color=INK2)  # bottom: the curves sit higher at these alphas
        ax.set_title(DS_NAME.get(ds, ds))
        ax.set_xlabel("α  (0 = frozen DINOv2, 1 = SupCon-256 head)")
        ax.set_xticks(np.linspace(0, 1, 6))
    axes[0, 0].set_ylabel("mAP (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Fg.save(fig, "alpha_curve")


def fig_perclass(Fg, S, args):
    plt = Fg.plt
    F = S["protocols"]["F"]
    rows = read_csv(args.results / "per_query" / "F.csv")
    ap = defaultdict(list)
    for r in rows:
        if r["method"] in ("V0_frozen", "V1_head"):
            ap[(r["dataset"], r["class"], r["method"])].append(float(r["AP"]))
    dss = list(F)
    fig, axes = plt.subplots(1, len(dss), figsize=(3.2 * len(dss), 3.1), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        cg = F[ds].get("class_group", {})
        for g, col, mk in (("overlapping", BLUE, "o"), ("novel", ORANGE, "o"), ("ambiguous", GRAY, "s")):
            cls = sorted(c for c, gg in cg.items() if gg == g)
            if not cls:
                continue
            x = np.array([100 * np.mean(ap[(ds, c, "V0_frozen")]) for c in cls])
            y = np.array([100 * np.mean(ap[(ds, c, "V1_head")]) for c in cls])
            ax.scatter(x, y, s=16, color=col, marker=mk, edgecolors="white", linewidths=0.6, zorder=3,
                       label=f"{g} ({int((y > x).sum())}/{len(cls)} above diagonal)")
        ax.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls="--", zorder=1)
        ax.set_xlim(0, 100), ax.set_ylim(0, 100)
        ax.set_aspect("equal")
        ax.set_title(DS_NAME.get(ds, ds))
        ax.set_xlabel("Frozen DINOv2 AP per class (%)")
        ax.set_ylabel("SupCon-256 head AP per class (%)")
        ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.2)  # above the diagonal is nearly empty
    fig.tight_layout()
    Fg.save(fig, "per_class_scatter")


def ex_scale(T, S, args):
    E = S["protocols"]["E"]
    nds = list(E["exact"])
    meths = list(E["exact"][nds[0]])
    rows = [[name(m)] + [x for nd in nds for x in (pct(E["exact"][nd][m]["mAP"]), pct(E["exact"][nd][m]["P@10"]))]
            for m in meths]
    T.add("scale_exact", "Scale (protocol E): exact search over the official gallery plus COCO no-person distractors",
          ["Method"] + [h for nd in nds for h in (f"mAP, +{int(nd) // 1000}k", f"P@10, +{int(nd) // 1000}k")], rows,
          note="All values in %. The no-distractor numbers are in the main results table (protocol A).")
    rows, prev = [], None
    for r in E["index"]:
        if prev is not None and r["distractors"] != prev:
            rows.append("---")
        prev = r["distractors"]
        rows.append([f"+{int(r['distractors']) // 1000}k", name(r["method"].replace("_seed0", "")),
                     r["index"].replace("ivf(16)", "IVF, nprobe 16").replace("hnsw(64)", "HNSW, efSearch 64"),
                     f"{r['recall10']:.3f}", pct(r["AP1000"]), f"{r['latency_ms']:.2f}", f"{r['memory_MB']:.1f}"])
    T.add("scale_index", "Scale (protocol E): approximate search with FAISS",
          ["Distractors", "Embedding", "Index", "Recall@10", "AP@1000 (%)", "Latency (ms/query)", "Memory (MB)"], rows,
          note="One CPU thread. Recall@10 is the overlap with exact search; AP@1000 scores the top 1,000 results. "
               "IVF uses nlist = 4√N. The SupCon-256 index uses the seed-0 head.", align="lllrrrr")


def fig_insertion(Fg, S, args):
    plt = Fg.plt
    rows = read_csv(ROOT / "index_results" / "insertion.csv")
    meths = list(dict.fromkeys(r["method"] for r in rows))
    fig, axes = plt.subplots(1, len(meths), figsize=(3.3 * len(meths), 2.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], meths):
        rr = [r for r in rows if r["method"] == m]
        n = [int(r["N"]) / 1000 for r in rr]
        ax.plot(n, [float(r["recall10_incremental"]) for r in rr], color=ORANGE, marker="o", label="incremental inserts")
        ax.plot(n, [float(r["recall10_rebuilt"]) for r in rr], color=BLUE, marker="s", ls="--", label="rebuilt index")
        ax.set_title(f"{name(m)}, IVF")
        ax.set_xlabel("Gallery size (thousands)")
    axes[0, 0].set_ylabel("Recall@10 vs. exact search")
    lo = min(min(float(r["recall10_incremental"]), float(r["recall10_rebuilt"])) for r in rows)
    axes[0, 0].set_ylim(max(0, lo - 0.02), 1.0)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Fg.save(fig, "insertion")


# ---------------------------------------------------------------------------- qualitative
def wrap(s, width=16):
    import textwrap
    return "\n".join(textwrap.wrap(s, width))


def fig_qualitative(Fg, S, args, notes):
    import torch
    import degrade
    import final_eval as fe
    import open_set as osr
    from adaptive_dev import load_head
    from demo import read_image
    from run_heads import load
    plt = Fg.plt
    final = S["mode"] == "final"
    d = load(fe.FEATURES)
    classes = list(d["classes"])
    f_fit = d["fit_views"][:, d["fit_view_names"].index("clean")]
    cpu = torch.device("cpu")
    head = load_head(ROOT / "models" / "supcon_256_seed0.pt", cpu)
    v6 = json.loads((fe.ADAPTIVE / "summary_supcon.json").read_text())["chosen"]
    fstar = json.loads((fe.FOLDS_DIR / "summary_folds.json").read_text())["alpha_star"]
    bl = fe.Blender(head, f_fit, d["fit_labels"], fstar["supcon_256"], v6)
    v6_score = bl.adaptive()

    # HAR query / gallery items, in final_eval's order
    if final:
        from near_dup_audit import official_items
        with ZipFile(fe.DATASET_ZIP) as z:
            off = official_items(z)
        qrows = [r for r in off if r["role"] == "official_query"]
        grows = [r for r in off if r["role"] == "official_gallery"]
        tag = "official"
    else:
        man = read_csv(fe.MANIFEST_DIR / "manifest.csv")
        qrows = [r for r in man if r["role"] == "pilot_query"]
        grows = [r for r in man if r["role"] == "pilot_gallery"]
        tag = "pilot"
    qd = np.load(CACHE / f"{tag}_query_dino.npz")["x"]
    gd = np.load(CACHE / f"{tag}_gallery_dino.npz")["x"][:, 0]
    qidx = {r["archive_path"]: i for i, r in enumerate(qrows)}
    src = str(fe.DATASET_ZIP)

    def pick(rows, key_ok, rule):
        """rows: per-query CSV rows for one setting. Returns (query, AP frozen, AP V6) chosen by rule."""
        a = {(r["query"]): float(r["AP"]) for r in rows if r["method"] in ("frozen", "V0_frozen")}
        b = {(r["query"]): float(r["AP"]) for r in rows if r["method"] == "V6_adaptive"}
        qs = sorted(q for q in a if q in b and key_ok(q))
        gain = np.array([b[q] - a[q] for q in qs])
        if rule == "largest_gain":
            q = qs[int(np.argmax(gain))]
        elif rule == "p90_gain":
            q = qs[int(np.argsort(gain)[int(0.9 * (len(qs) - 1))])]
        else:  # failure: lowest V6 AP
            q = min(qs, key=lambda k: b[k])
        return q, a[q], b[q]

    A = [r for r in read_csv(args.results / "per_query" / "A.csv")]
    Crows = [r for r in read_csv(args.results / "per_query" / "C.csv") if r["condition"] == args.qual_condition]
    examples = []
    for title, rows, cond, rule in (("Clean query, largest gain", A, "clean", "largest_gain"),
                                    (f"Degraded query ({args.qual_condition.replace('_', ' ')}), 90th-percentile gain", Crows,
                                     args.qual_condition, "p90_gain"),
                                    ("Failure: lowest V6 AP on clean queries", A, "clean", "failure")):
        q, a0, a6 = pick(rows, lambda k: True, rule)
        i = qidx[q]
        ci_ = fe.QUERY_CONDS.index(cond)
        Q = {"dino": qd[i:i + 1, ci_]}
        G = {"dino": gd}
        s0, s6 = osr.cos(Q["dino"], G["dino"])[0], v6_score(Q, G)[0]
        img = degrade.center_crop(read_image(src, q))
        if cond != "clean":
            kind, sev = cond.rsplit("_s", 1)
            img = degrade.degrade(img, kind, int(sev), q)
        gal = [(src, r["archive_path"], r["activity"]) for r in grows]
        examples.append((title, img, qrows[i]["activity"], gal, s0, s6, a0, a6))
    # novel activity from protocol F (Stanford-40 in the final run; the HAR stand-in in a rehearsal)
    F = S["protocols"].get("F", {})
    ds = "stanford40" if "stanford40" in F else next(iter(F), None)
    if ds:
        cg = F[ds]["class_group"]
        Frows = [r for r in read_csv(args.results / "per_query" / "F.csv") if r["dataset"] == ds]
        novel_rows = [r for r in Frows if cg.get(r["class"]) == "novel"]
        q, a0, a6 = pick(novel_rows, lambda k: True, "p90_gain")
        if final:
            review = read_csv(fe.EXT_DIR / "near_dup_external" / "review.csv")
            drop = {r["a_path"] for r in review if r["kind"] == f"{ds}_vs_har" and r["confirmed"].strip().lower() == "y"}
            erows = [r for r in read_csv(fe.EXT_DIR / f"manifest_{ds}.csv") if r["path"] not in drop]
            X = np.load(CACHE / f"ext_{ds}_dino.npz")["x"][:, 0]
            items = [(r["source"], r["path"], r["class"]) for r in erows]
            i = [r["path"] for r in erows].index(q)
        else:
            vrows = [r for r in read_csv(fe.MANIFEST_DIR / "manifest.csv") if r["role"] == "reserved_validation"]
            assert [classes.index(r["activity"]) for r in vrows] == list(d["val_labels"]), "validation order mismatch"
            X = d["val_x"]
            items = [(src, r["archive_path"], r["activity"]) for r in vrows]
            i = int(q)
        Q, G = {"dino": X[i:i + 1]}, {"dino": X}
        s0, s6 = osr.cos(Q["dino"], G["dino"])[0], v6_score(Q, G)[0]
        s0[i] = s6[i] = -np.inf  # leave-one-out
        img = degrade.center_crop(read_image(items[i][0], items[i][1]))
        examples.insert(2, (f"Novel activity, {DS_NAME.get(ds, ds)}: 90th-percentile gain", img, items[i][2], items, s0, s6, a0, a6))

    k = 5
    fig = plt.figure(figsize=(7.0, 2.75 * len(examples)))
    subs = fig.subfigures(len(examples), 1, hspace=0.04)
    for sf, (title, qimg, qlab, gal, s0, s6, a0, a6) in zip(np.atleast_1d(subs), examples):
        sf.suptitle(title, x=0.01, ha="left", fontsize=8, fontweight="bold")
        axes = sf.subplots(2, k + 2, gridspec_kw={"wspace": 0.06, "hspace": 0.25, "width_ratios": [0.9, 1] + [1] * k})
        for ax in axes.flat:
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0, 1].imshow(qimg)
        axes[0, 1].set_title(wrap("query: " + qlab.replace('_', ' ')), fontsize=6.5, pad=2)
        for sp in axes[0, 1].spines.values():
            sp.set_visible(True), sp.set_color(INK), sp.set_linewidth(1.5)
        for j, (lab, s, apv) in enumerate((("Frozen\nDINOv2", s0, a0), ("V6 adaptive\nblend", s6, a6))):
            row = axes[j]
            row[0].text(1.0, 0.5, f"{lab}\nAP {100 * apv:.1f}", ha="right", va="center", fontsize=7, transform=row[0].transAxes)
            for c, gi in enumerate(np.argsort(-s)[:k]):
                ax = row[c + 2]
                ax.imshow(degrade.center_crop(read_image(gal[gi][0], gal[gi][1])))
                ok = gal[gi][2] == qlab
                for sp in ax.spines.values():
                    sp.set_visible(True), sp.set_color(GOOD if ok else BAD), sp.set_linewidth(2.2)
                ax.set_title(wrap(("✓ " if ok else "✗ ") + gal[gi][2].replace("_", " ")), fontsize=6.3,
                             color=INK, pad=2)
    Fg.save(fig, "qualitative")
    notes.append("qualitative: queries chosen by fixed rules from the per-query AP files (largest V6 − frozen AP gain on "
                 f"clean queries; 90th-percentile gain under {args.qual_condition}; 90th-percentile gain among novel-class "
                 "queries; lowest V6 AP). Rankings use the seed-0 SupCon-256 head; the AP shown is the 3-seed average "
                 "from the scoring run. ✓/✗ and green/red borders mark same/different activity.")


# ============================================================================ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--qual-condition", default="gaussian_blur_s3")
    args = p.parse_args()
    if args.results is None:
        args.results = ROOT / ("results_final" if (ROOT / "results_final" / "summary.json").exists() else "final_rehearsal")
    S = json.loads((args.results / "summary.json").read_text())
    rehearsal = S["mode"] != "final"
    args.out = args.out or ROOT / ("exhibits_rehearsal" if rehearsal else "exhibits")
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = f"{S['mode']} run, commit {S['commit'][:7]}, from {args.results.name}/"
    T, Fg = Tables(args.out, stamp), Figures(args.out, rehearsal)
    P = S["protocols"]
    notes, done, skipped = [], [], []
    jobs = [("data", ["F"], lambda: ex_data(T, S, args)),
            ("main_results", ["A", "B"], lambda: ex_main(T, S, args)),
            ("embedding_size", ["A"], lambda: fig_embedding(Fg, S, args)),
            ("robustness", ["C"], lambda: ex_robustness(T, Fg, S, args)),
            ("unseen_activities", ["D"], lambda: ex_unseen(T, Fg, S, args)),
            ("open_set", ["F"], lambda: ex_openset(T, S, args)),
            ("alpha_curve", ["F"], lambda: fig_alpha(Fg, S, args)),
            ("per_class_scatter", ["F"], lambda: fig_perclass(Fg, S, args)),
            ("scale", ["E"], lambda: ex_scale(T, S, args)),
            ("insertion", [], lambda: fig_insertion(Fg, S, args)),
            ("qualitative", ["A", "C"], lambda: fig_qualitative(Fg, S, args, notes))]
    for key, need, fn in jobs:
        missing = [x for x in need if x not in P]
        if key in args.skip or missing:
            skipped.append(f"{key} (skipped{': protocol ' + ', '.join(missing) + ' not in this run' if missing else ''})")
            continue
        fn()
        done.append(key)
        print(f"  {key}")
    T.write(args.out)
    if rehearsal:
        notes.insert(0, "REHEARSAL: the pilot split stands in for the official sets and HAR validation (with 5 activities "
                        "labelled 'novel') stands in for BU101 and Stanford-40. These numbers are not results.")
    notes.append("embedding_size: error bars are the SD over 3 training seeds. unseen_activities: error bars are 95% "
                 "class-stratified bootstrap CIs of the paired gain over frozen DINOv2.")
    notes.append("per_class_scatter: one point per external class; AP averaged over that class's leave-one-out queries.")
    notes.append("insertion: from the W10/W11 development benchmark (index_results/, pilot queries), not the scoring run.")
    idx = [f"# Exhibits ({stamp})\n", "Tables: tables.md (all), tables/*.tex and *.csv. Figures: figures/*.pdf and *.png.\n",
           "Built: " + ", ".join(done), ""] + ([f"Not built: {', '.join(skipped)}", ""] if skipped else []) + \
          ["## Notes", *[f"- {n}" for n in notes]]
    (args.out / "index.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(done)} exhibits; skipped: {', '.join(skipped) or 'none'})")


if __name__ == "__main__":
    main()
