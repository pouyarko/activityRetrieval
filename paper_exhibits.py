"""Tables and figures of the paper (report/main.tex), from the official scoring run.

    python make_exhibits.py             # first: the full set of exhibits
    python paper_exhibits.py            # then: exhibits/paper/

Numbers come from results_final/ and exhibits/tables/scale_index.csv, photos from exhibits/figures/qualitative.png. The
paper uses plain names for the variants: fixed blend = V2, tuned blend = V3, rank fusion = V4, hidden layer = V5 and
adaptive blend = V6 in the code.
"""
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from make_exhibits import AQUA, BLUE, GRAY, INK, INK2, ORANGE, ROOT, setup_mpl

OUT = ROOT / "exhibits" / "paper"
GOOD, BAD = "#008a17", "#ec4647"  # correct and wrong results
P = json.loads((ROOT / "results_final" / "summary.json").read_text(encoding="utf-8"))["protocols"]

# label, key in protocols A-E, key in protocol F; None starts a new group
ROWS = [
    ("Frozen DINOv2", "frozen", "V0_frozen"), ("CLIP ViT-B/16", "clip_vitb16", "clip_vitb16"), None,
    ("PCA whitening", "pca_white", None), ("LDA", "lda", None), ("Linear probe", "linear_probe", None),
    ("Cross-entropy head", "ce_256", "V1_head_ce"), ("SupCon head", "supcon_256", "V1_head"),
    ("Robust head", "robust_256", None), ("Fine-tuned encoder", "finetune_256", None), None,
    ("Fixed blend", "V2_blend05", "V2_blend05"), ("Tuned blend", "V3_blendstar", "V3_blendstar"),
    ("Rank fusion", "V4_rrf", "V4_rrf"), ("Hidden layer", "V5_hidden", "V5_hidden"),
    ("Adaptive blend", "V6_adaptive", "V6_adaptive"), None,
    ("Frozen DINOv2 + re-ranking", "frozen_rerank", "V0_frozen_rerank"),
    ("Adaptive blend + re-ranking", "V6_adaptive_rerank", "V6_adaptive_rerank")]


def columns(k, f):
    """mAP of one method on every protocol (None: not run)."""
    F = lambda ds, g: P["F"][ds]["groups"][g]["mAP"].get(f) if f else None
    mean = lambda x: x.get(k) if not isinstance(x.get(k), dict) else x[k]["mAP"]
    return [P["A"]["methods"][k]["mAP"], P["B"]["methods"][k]["mAP"] if k in P["B"]["methods"] else None,
            mean(P["C"]["mAP_train_types"]), mean(P["C"]["mAP_held_out_types"]), mean(P["D"]["pooled_unseen"]),
            mean(P["E"]["exact"]["50000"]), F("bu101", "novel"), F("bu101", "all"), F("stanford40", "novel"), F("stanford40", "all")]


def overview():
    vals = [columns(r[1], r[2]) if r else None for r in ROWS]
    best = [max(v[c] for v in vals if v and v[c] is not None) for c in range(10)]
    out = [r"\begin{table*}", r"\caption{mAP (\%) of every method on every test. Trained methods are averaged over three seeds. Bold marks "
           r"the best value in a column; a dash means the method was not run.}", r"\label{tab:overview}",
           r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
           r"& \multicolumn{2}{c}{Known activities} & \multicolumn{2}{c}{Degraded queries} & Unseen & 50,000 & "
           r"\multicolumn{2}{c}{BU101} & \multicolumn{2}{c}{Stanford-40} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
           r"Method & Official & LOO & Trained & New types & activities & distractors & Novel & All & Novel & All \\", r"\midrule"]
    for r, v in zip(ROWS, vals):
        out.append(r"\addlinespace" if r is None else r[0] + " & " + " & ".join(
            "--" if x is None else (rf"\textbf{{{100 * x:.1f}}}" if x == b else f"{100 * x:.1f}") for x, b in zip(v, best)) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "overview.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def official():
    """All metrics on the official test for the main methods."""
    keep = ("Frozen DINOv2", "CLIP ViT-B/16", "Linear probe", "Cross-entropy head", "SupCon head", "Fine-tuned encoder",
            "Frozen DINOv2 + re-ranking", "Adaptive blend + re-ranking")
    M, cols = P["A"]["methods"], ("mP@5", "mP@10", "mMAP@R", "mAP")
    rows = [(r[0], M[r[1]]) for r in ROWS if r and r[0] in keep]
    best = {c: max(m[c] for _, m in rows) for c in cols}
    out = [r"\begin{table}", r"\caption{Main methods on the official test (\%). Trained methods are averaged over three seeds.}", r"\label{tab:official}",
           r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Method & P@5 & P@10 & MAP@R & mAP \\", r"\midrule"]
    out += [n + " & " + " & ".join(rf"\textbf{{{100 * m[c]:.1f}}}" if m[c] == best[c] else f"{100 * m[c]:.1f}" for c in cols) + r" \\" for n, m in rows]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "official.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def per_activity():
    """AP on the official test for each of the 15 activities (ten queries each)."""
    keep = (("frozen", "DINOv2"), ("linear_probe", "Probe"), ("supcon_256", "SupCon"), ("finetune_256", "Fine-tuned"))
    ap = defaultdict(list)
    for r in csv.DictReader((ROOT / "results_final" / "per_query" / "A.csv").open(newline="", encoding="utf-8")):
        ap[r["class"], r["method"]].append(float(r["AP"]))
    mean = {k: 100 * sum(v) / len(v) for k, v in ap.items()}
    classes = sorted({c for c, _ in ap}, key=lambda c: mean[c, "frozen"])
    out = [r"\begin{table}", r"\caption{mAP (\%) of each activity on the official test, ordered by frozen DINOv2. Each activity has ten queries.}",
           r"\label{tab:activities}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           "Activity & " + " & ".join(n for _, n in keep) + r" \\", r"\midrule"]
    names = {"using_laptop": "using a laptop", "listening_to_music": "listening to music"}
    for c in classes:
        out.append(names.get(c, c.replace("_", " ")) + " & " + " & ".join(f"{mean[c, m]:.1f}" for m, _ in keep) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "per_activity.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def hypotheses():
    A, C, F = P["A"]["tests"], P["C"]["tests"], P["F"]["bu101"]["family_B"]
    h, h4 = A["family_A_holm"], A["H4_supcon128_over_512"]
    num = lambda x: f"${x:+.1f}$"
    ci = lambda t: f"$[{t['ci95_pp'][0]:.1f}, {t['ci95_pp'][1]:.1f}]$"
    holds = lambda ok: "yes" if ok else r"\textbf{no}"
    h1, h2, h3 = h["H1_supcon256_vs_frozen"], h["H2_supcon256_vs_ce256"], h["H3_supcon256_vs_linear_probe"]
    h5a, h5b = C["H5a_robust_vs_supcon_train_types"], C["H5b_noninferiority_clean"]
    h6, h7, h8 = F["H6_V2_vs_V1_novel"], F["H7_V2_vs_V0_all"], A["H8_V2_vs_V1_noninferiority"]
    rows = [("H1", "SupCon beats DINOv2", num(h1["delta_pp"]), ci(h1), holds(h1["p_holm"] < .05 and h1["delta_pp"] > 0)),
            ("H2", "SupCon and CE differ", num(h2["delta_pp"]), ci(h2), holds(h2["p_holm"] < .05)),
            ("H3", "SupCon beats the probe", num(h3["delta_pp"]), ci(h3), holds(h3["p_holm"] < .05 and h3["delta_pp"] > 0)),
            ("H4", r"128-d keeps 95\% of 512", rf"{100 * h4['ratio']:.1f}\%", f"$[{100 * h4['ci95'][0]:.1f}, {100 * h4['ci95'][1]:.1f}]$", holds(h4["passes"])),
            ("H5a", "Degraded: Robust wins", num(h5a["delta_pp"]), ci(h5a), holds(h5a["p"] < .05 and h5a["delta_pp"] > 0)),
            ("H5b", r"Clean: Robust loses $<1$", num(h5b["delta_pp"]), ci(h5b), holds(h5b["passes"])),
            ("H6", "Novel: Blend beats head", num(h6["delta_pp"]), ci(h6), holds(h6["passes"])),
            ("H7", "All: Blend beats DINOv2", num(h7["delta_pp"]), ci(h7), holds(h7["passes"])),
            ("H8", r"Official: Blend loses $<1$", num(h8["delta_pp"]), ci(h8), holds(h8["passes"]))]
    out = [r"\begin{table}", r"\caption{Hypotheses fixed before scoring. $\Delta$ is the mAP difference in points (a ratio for H4). SupCon, CE and "
           r"Robust are heads; Blend is the fixed blend. H6 and H7 use BU101, the others the HAR test.}", r"\label{tab:hypotheses}", r"\begin{tabular}{@{}llrrl@{}}", r"\toprule",
           r"& Hypothesis & $\Delta$ & 95\% CI & Holds \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "hypotheses.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


def paper_font():
    """Linux Biolinum, the sans serif that belongs to the paper's Libertine typeface, if TeX has it; else matplotlib's default."""
    from matplotlib import font_manager
    try:
        q = subprocess.run(["kpsewhich", "LinBiolinum_R.otf"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        q = ""
    miktex = Path.home() / "AppData/Local/Programs/MiKTeX/fonts/opentype/public/libertine/LinBiolinum_R.otf"
    regular = Path(q) if q else miktex
    if not regular.exists():
        print("Linux Biolinum not found: using matplotlib's default font")
        return "DejaVu Sans"
    for f in (regular, regular.with_name("LinBiolinum_RB.otf")):
        font_manager.fontManager.addfont(f)
    return font_manager.FontProperties(fname=regular).get_name()


def fixed_size_mpl():
    """The shared plot style in the paper's typeface, with figures saved at exactly the size they are printed."""
    plt = setup_mpl()
    plt.rcParams.update({"savefig.bbox": None, "font.family": [paper_font(), "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
                         "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "pdf.fonttype": 3,
                         "lines.linewidth": 1.4, "lines.markersize": 3.4, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    return plt


def save(fig, plt, key):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{key}.{ext}", dpi=300)
    plt.close(fig)


def examples(im):
    """Two queries chosen by fixed rules, with the first five results of frozen DINOv2 and the adaptive blend (photos from qualitative.png)."""
    plt = fixed_size_mpl()
    side, w, h = 105, 0.50, 1.62
    fig = plt.figure(figsize=(7.0, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 7.0), ax.set_ylim(0, h), ax.axis("off")
    xs = [837, 1075, 1314, 1553, 1792]

    def put(cx, cy, x, y, color, lab):
        ax.imshow(np.asarray(im.crop((cx - side, cy - side, cx + side, cy + side))), extent=(x, x + w, y, y + w), aspect="auto", zorder=3)
        ax.add_patch(plt.Rectangle((x, y), w, w, fill=False, ec=color, lw=1.3, zorder=4))
        ax.text(x + w / 2, y + w + 0.075, lab, ha="center", va="center", fontsize=7)
    panels = ((0.03, "(a) Blurred query", "texting", (1078, 1422), (("dancing", "texting", "texting", "music", "drinking"), ("music",) + ("texting",) * 4)),
              (3.60, "(b) Failure", "eating", (2746, 3089), (("hugging", "fighting", "texting", "hugging", "texting"), ("hugging",) * 5)))
    for x0, title, query, cys, labels in panels:
        ax.text(x0, h - 0.07, title, va="center", fontsize=8.5, fontweight="bold")
        put(601, cys[0], x0, 0.42, INK, query)
        ax.text(x0 + w / 2, 0.34, "(query)", ha="center", va="center", fontsize=7)
        for y, cy, method, labs in zip((0.80, 0.04), cys, ("DINOv2", "Adaptive"), labels):
            ax.text(x0 + 0.66, y + w / 2, method, ha="center", va="center", fontsize=7.5, rotation=90)
            for i, x in enumerate(xs):
                put(x, cy, x0 + 0.76 + i * 0.525, y, GOOD if labs[i] == query else BAD, labs[i])
    save(fig, plt, "examples")


def robustness():
    import degrade
    plt = fixed_size_mpl()
    by = P["C"]["mAP_by_condition"]
    names = {"gaussian_blur": "Gaussian blur", "jpeg": "JPEG", "low_light": "Low light", "motion_blur": "Motion blur",
             "gaussian_noise": "Gaussian noise", "low_resolution": "Low resolution"}
    fig, axes = plt.subplots(1, 6, figsize=(7.0, 2.2), sharey=True)
    for ax, t in zip(axes, degrade.TRAIN_TYPES + degrade.HELD_OUT_TYPES):
        for m, col, mk, lab in (("frozen", GRAY, "o", "Frozen DINOv2"), ("supcon_256", BLUE, "^", "SupCon head"), ("robust_256", ORANGE, "s", "Robust head")):
            ax.plot(range(4), [100 * by[c][m] for c in ["clean"] + [degrade.condition_name(t, i) for i in (1, 2, 3)]], color=col, marker=mk, label=lab)
        ax.set_title(names[t] + ("\n(used in training)" if t in degrade.TRAIN_TYPES else "\n(new)"))
        ax.set_xticks(range(4), ["0", "1", "2", "3"]), ax.set_xlabel("Severity")
    axes[0].set_ylabel("mAP (%)"), axes[0].set_ylim(20, 85), axes[0].set_yticks([20, 40, 60, 80])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.6)
    save(fig, plt, "robustness")


def unseen():
    plt = fixed_size_mpl()
    D = P["D"]["folds"]
    show = (("supcon_256", "SupCon head"), ("V3_blendstar", "Tuned blend"), ("V6_adaptive", "Adaptive blend"),
            ("V6_adaptive_rerank", "Adaptive + re-ranking"), ("frozen_rerank", "DINOv2 + re-ranking"))
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.15), sharey=True)
    for ax, (m, lab) in zip(axes, show):
        for j, (sub, col) in enumerate((("seen", BLUE), ("unseen", ORANGE))):
            t = [D[f][sub][m]["vs_frozen"] for f in sorted(D)]
            y = np.array([v["delta_pp"] for v in t])
            err = np.array([[v["delta_pp"] - v["ci95_pp"][0], v["ci95_pp"][1] - v["delta_pp"]] for v in t]).T
            ax.bar(np.arange(3) + (j - 0.5) * 0.38, y, 0.36, color=col, yerr=err, capsize=1.5, error_kw={"lw": 0.7, "ecolor": INK2}, label=f"{sub} activities")
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_xticks(range(3), ["fold 1", "fold 2", "fold 3"]), ax.set_title(lab), ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Gain over DINOv2")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.6)
    save(fig, plt, "unseen")


def external():
    """Blend-weight curves, and per-class AP of the head against frozen DINOv2."""
    plt = fixed_size_mpl()
    F, cache = P["F"], OUT / "per_class_ap.csv"
    src = ROOT / "results_final" / "per_query" / "F.csv"
    if src.exists():  # 64 MB, not in the submitted archive: keep the class means
        sums = defaultdict(lambda: [0.0, 0])
        with src.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["method"] in ("V0_frozen", "V1_head"):
                    e = sums[r["dataset"], r["class"], r["method"]]
                    e[0] += float(r["AP"])
                    e[1] += 1
        with cache.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "class", "method", "AP"])
            w.writerows([*k, f"{v[0] / v[1]:.6f}"] for k, v in sorted(sums.items()))
    ap = {(r["dataset"], r["class"], r["method"]): 100 * float(r["AP"]) for r in csv.DictReader(cache.open(newline="", encoding="utf-8"))}
    title = {"bu101": "BU101", "stanford40": "Stanford-40"}
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4))
    for ax, ds in zip(axes[:2], title):
        for g, col, mk in (("novel", ORANGE, "o"), ("overlapping", BLUE, "^"), ("ambiguous", INK2, "s")):
            cls = [c for c, gg in F[ds]["class_group"].items() if gg == g]
            x, y = ([ap[ds, c, m] for c in cls] for m in ("V0_frozen", "V1_head"))
            ax.scatter(x, y, s=12, color=col, marker=mk, edgecolors="white", linewidths=0.3, zorder=3, label=f"{g} classes")
            print(ds, g, len(cls), "above diagonal:", sum(b > a for a, b in zip(x, y)))
        ax.plot([0, 100], [0, 100], color=INK2, lw=0.7, ls="--", zorder=1)
        ax.set_xlim(0, 100), ax.set_ylim(0, 100), ax.set_title(f"(a) {title[ds]}, AP per class" if ds == "bu101" else f"(b) {title[ds]}, AP per class")
        ax.set_xticks([0, 50, 100]), ax.set_yticks([0, 50, 100]), ax.set_xlabel("Frozen DINOv2 (%)"), ax.set_ylabel("SupCon head (%)")
    for ax, ds in zip(axes[2:], title):
        cur = F[ds]["alpha_curve_supcon_seed0"]
        for g, col, mk in (("novel", ORANGE, "o"), ("overlapping", BLUE, "^"), ("all", GRAY, None)):
            a = sorted(cur[g], key=float)
            ax.plot([float(k) for k in a], [100 * cur[g][k] for k in a], color=col, marker=mk, ls="-" if mk else "--", label=f"{g} classes")
        ax.set_title(f"(c) {title[ds]}, blending" if ds == "bu101" else f"(d) {title[ds]}, blending")
        ax.set_xlabel("Weight of the head, α"), ax.set_ylabel("mAP (%)"), ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_ylim(0, 100), ax.set_yticks([0, 50, 100])
    (h1, l1), (h2, l2) = axes[0].get_legend_handles_labels(), axes[2].get_legend_handles_labels()
    fig.legend(h1 + h2[2:], l1 + l2[2:], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    save(fig, plt, "external")


def graphical_abstract(im):
    plt = fixed_size_mpl()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    # photo centers in qualitative.png (clapping example): query, and the frozen / V6 result columns
    side = 105
    photo = lambda x, y: np.asarray(im.crop((x - side, y - side, x + side, y + side)))
    xs = [837, 1075, 1314, 1553, 1792]
    fig = plt.figure(figsize=(7.1, 2.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 7.1), ax.set_ylim(0, 2.75), ax.axis("off")

    def put(img, x, y, w, color):
        ax.imshow(img, extent=(x, x + w, y, y + w), aspect="auto", zorder=3)
        ax.add_patch(plt.Rectangle((x, y), w, w, fill=False, ec=color, lw=1.6, zorder=4))

    def box(x, y, w, h, title, sub, ec, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=7.6, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center", fontsize=6.2, color=INK2)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=1.1, color=INK2, shrinkA=0, shrinkB=0))

    head = lambda x, y, s: ax.text(x, y, s, fontsize=8.4, fontweight="bold", va="center")
    head(0.06, 2.62, "Search by photo: find the same activity")
    ax.text(0.41, 2.36, "query: clapping", ha="center", fontsize=6.4, color=INK2)
    put(photo(601, 246), 0.06, 1.60, 0.70, INK)
    arrow((0.80, 1.95), (0.96, 1.95))
    box(0.98, 1.68, 0.92, 0.54, "DINOv2", "frozen, general", GRAY)
    arrow((1.92, 1.95), (2.08, 1.95))
    box(2.10, 1.68, 1.02, 0.54, "SupCon head", "trained: 15 activities", BLUE)
    arrow((3.14, 1.95), (3.30, 1.95))
    box(3.32, 1.68, 0.86, 0.54, "Search", "blend, re-rank", ORANGE)
    good, bad = GOOD, BAD
    ok0 = [False, False, False, True, False]
    for y, lab, ok, cy in ((0.80, "DINOv2\nalone", ok0, 246), (0.10, "adaptive\nblend", [True] * 5, 589)):
        ax.text(0.72, y + 0.30, lab, ha="right", va="center", fontsize=6.6)
        for i, x in enumerate(xs):
            put(photo(x, cy), 0.80 + i * 0.68, y, 0.60, good if ok[i] else bad)
    ax.plot([4.36, 4.36], [0.12, 2.62], color="#d9d9d9", lw=0.8)

    # right: what training buys and costs
    A, D = P["A"]["methods"], P["D"]["pooled_unseen"]
    F = P["F"]["bu101"]["groups"]["all"]["mAP"]
    head(4.48, 2.62, "What training gains, and what it costs")
    groups = [("15 known\nactivities", [A[k]["mAP"] for k in ("frozen", "supcon_256", "frozen_rerank")]),
              ("5 of 15 left out\nof training", [D[k]["mAP"] for k in ("frozen", "supcon_256", "frozen_rerank")]),
              ("BU101:\n101 classes", [F[k] for k in ("V0_frozen", "V1_head", "V0_frozen_rerank")])]
    bx = fig.add_axes([4.50 / 7.1, 0.44 / 2.75, 2.52 / 7.1, 1.62 / 2.75])
    names, cols = ("DINOv2", "SupCon head", "DINOv2 + re-ranking"), (GRAY, BLUE, ORANGE)
    for j in range(3):
        v = [100 * g[1][j] for g in groups]
        b = bx.bar(np.arange(3) + (j - 1) * 0.28, v, 0.26, color=cols[j], label=names[j])
        for r, x in zip(b, v):
            bx.text(r.get_x() + r.get_width() / 2, x + 1.2, f"{x:.1f}", ha="center", fontsize=6.2)
    bx.set_xticks(range(3), [g[0] for g in groups], fontsize=6.6)
    bx.set_yticks([]), bx.grid(False), bx.set_ylim(0, 86)
    bx.spines["left"].set_visible(False), bx.tick_params(axis="x", length=0)
    fig.legend(*bx.get_legend_handles_labels(), loc="center left", bbox_to_anchor=(4.44 / 7.1, 2.33 / 2.75), ncol=3, fontsize=6.4,
               handlelength=0.9, columnspacing=1.0, handletextpad=0.4)
    ax.text(5.76, 0.06, "mAP (%), official scoring run", ha="center", fontsize=6.2, color=INK2)
    save(fig, plt, "graphical_abstract")


def scale_curve():
    """Protocol E: mAP against the number of distractors, exact search."""
    plt = fixed_size_mpl()
    A, E = P["A"]["methods"], P["E"]["exact"]
    fig, ax = plt.subplots(figsize=(3.33, 1.95))
    for k, col, mk, lab, dy in (("V6_adaptive_rerank", ORANGE, "o", "Adaptive + re-ranking", 0), ("V6_adaptive", AQUA, "s", "Adaptive blend", 1.5),
                                ("frozen_rerank", GRAY, "D", "DINOv2 + re-ranking", 1.5), ("supcon_256", BLUE, "^", "SupCon head", -2),
                                ("frozen", GRAY, "o", "Frozen DINOv2", 0)):
        y = [100 * A[k]["mAP"]] + [100 * (v["mAP"] if isinstance(v := E[n][k], dict) else v) for n in ("10000", "50000")]
        ax.plot(range(3), y, marker=mk, color=col, ls="--" if k == "frozen_rerank" else "-", markersize=3.5)
        ax.text(2.08, y[-1] + dy, f"{y[-1]:.1f}  {lab}", va="center", fontsize=6.8, color=INK)
    ax.set_xticks(range(3), ["none", "10,000", "50,000"]), ax.set_xlim(-0.1, 3.75), ax.set_ylim(28, 84)
    ax.set_xlabel("Distractors added to the gallery", x=0.29), ax.set_ylabel("mAP (%)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, plt, "scale_curve")


def search_speed():
    """FAISS indexes with 50,000 distractors, from the scale table that make_exhibits.py writes."""
    rows = [r for r in csv.DictReader((ROOT / "exhibits" / "tables" / "scale_index.csv").open(encoding="utf-8")) if r["Distractors"] == "+50k"]
    out = [r"\begin{table}", r"\caption{Search speed with 50,000 distractors on one CPU thread. Recall@10 is measured against exact search.}", r"\label{tab:faiss}", r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
           r"Vectors & Index & Recall@10 & ms/query & MB \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i and r["Embedding"] != rows[i - 1]["Embedding"]:
            out.append(r"\addlinespace")
        first = i == 0 or r["Embedding"] != rows[i - 1]["Embedding"]
        index = {"f": "Exact", "I": "IVF", "H": "HNSW"}[r["Index"][0]]
        out.append(f"{r['Embedding'].replace('SupCon-256', 'SupCon head') if first else ''} & {index} & {r['Recall@10']} & {r['Latency (ms/query)']} & {r['Memory (MB)']} " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "search_speed.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    overview()
    official()
    per_activity()
    hypotheses()
    search_speed()
    scale_curve()
    robustness()
    unseen()
    external()
    full = Image.open(ROOT / "exhibits" / "figures" / "qualitative.png").convert("RGB")
    assert full.size == (1929, 3255), "qualitative.png changed: update the photo positions"
    examples(full)
    graphical_abstract(full)
    print("wrote", OUT)
