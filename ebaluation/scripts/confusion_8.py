import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.gridspec as gridspec
from sklearn.metrics import f1_score, confusion_matrix, precision_score, recall_score
import os

os.makedirs("outputs", exist_ok=True)

# ── Japanese font setup ──────────────────────────────────────────────────────
plt.rcParams['font.family'] = 'Hiragino Sans'

# ── Constants ────────────────────────────────────────────────────────────────
CATEGORIES = ["C01", "C02", "C03", "C04", "C05", "C06", "C07"]
PROMPTS    = ["Zero-shot", "Few-shot", "CoT Few-shot"]
MODELS     = ["GPT-4o", "GPT-5"]

STORY_MODELS = ["GPT-4o mini", "GPT-4o", "GPT-5"]   # output order: 4omini → 4o → 5

# ── File map ─────────────────────────────────────────────────────────────────
GOLD_FILES = {
    "GPT-4o mini": "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/人手jsonファイル/人手データ4omini.json",
    "GPT-4o":      "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/人手jsonファイル/人手データ4o.json",
    "GPT-5":       "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/人手jsonファイル/人手データ5.json",
}

PRED_FILES = {
    "GPT-4o mini": {
        ("Zero-shot",    "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/zero-shot/zero-result_4o_on_4omini.json",
        ("Zero-shot",    "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/zero-shot/zero-result_5_on_4omini.json",
        ("Few-shot",     "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot/result_4o_on_4omini.json",
        ("Few-shot",     "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot/result_5_on_4omini.json",
        ("CoT Few-shot", "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot-CoT/result_cot_4o_on_4omini.json",
        ("CoT Few-shot", "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot-CoT/result_cot_5_on_4omini.json",
    },
    "GPT-4o": {
        ("Zero-shot",    "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/zero-shot/zero-result_4o_on_4o.json",
        ("Zero-shot",    "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/zero-shot/zero-result_5_on_4o.json",
        ("Few-shot",     "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot/result_4o_on_4o.json",
        ("Few-shot",     "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot/result_5_on_4o.json",
        ("CoT Few-shot", "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot-CoT/result_cot_4o_on_4o.json",
        ("CoT Few-shot", "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot-CoT/result_cot_5_on_4o.json",
    },
    "GPT-5": {
        ("Zero-shot",    "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/zero-shot/zero-result_4o_on_5.json",
        ("Zero-shot",    "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/zero-shot/zero-result_5_on_5.json",
        ("Few-shot",     "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot/result_4o_on_5.json",
        ("Few-shot",     "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot/result_5_on_5.json",
        ("CoT Few-shot", "GPT-4o"):  "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot-CoT/result_cot_4o_on_5.json",
        ("CoT Few-shot", "GPT-5"):   "/Users/yoshimurakenjin/かんじぃPT/類型化の自動化/jsonファイル/AI自動の結果/few-shot-CoT/result_cot_5_on_5.json",
    },
}

# ── Data loading ─────────────────────────────────────────────────────────────
def load_json(path):
    with open(path) as f:
        data = json.load(f)
    return {item["id"]: item["labels"] for item in data}

def binarize(label_dict, ids):
    mat = np.zeros((len(ids), len(CATEGORIES)), dtype=int)
    for i, kanji in enumerate(ids):
        for j, cat in enumerate(CATEGORIES):
            if cat in label_dict.get(kanji, []):
                mat[i, j] = 1
    return mat

def compute_f1(gold_bin, pred_bin):
    per_cat = {}
    for j, cat in enumerate(CATEGORIES):
        f = f1_score(gold_bin[:, j], pred_bin[:, j], zero_division=0)
        per_cat[cat] = round(f, 3)
    macro = round(float(np.mean(list(per_cat.values()))), 3)
    return per_cat, macro

def cooccurrence_matrix(gold_bin, pred_bin):
    n = len(CATEGORIES)
    mat = np.zeros((n, n), dtype=int)
    for gi in range(n):
        for pj in range(n):
            mat[gi, pj] = int(((gold_bin[:, gi] == 1) & (pred_bin[:, pj] == 1)).sum())
    return mat

def binary_confusion(gold_bin, pred_bin):
    result = {}
    for j, cat in enumerate(CATEGORIES):
        g, p = gold_bin[:, j], pred_bin[:, j]
        TP = int(((g == 1) & (p == 1)).sum())
        FP = int(((g == 0) & (p == 1)).sum())
        FN = int(((g == 1) & (p == 0)).sum())
        TN = int(((g == 0) & (p == 0)).sum())
        result[cat] = (TP, FP, FN, TN)
    return result

# ── Precompute all results ────────────────────────────────────────────────────
all_data = {}
for story_model in STORY_MODELS:
    gold_raw = load_json(GOLD_FILES[story_model])
    ids = sorted(gold_raw.keys())
    gold_bin = binarize(gold_raw, ids)

    f1_res, cooc, binconf = {}, {}, {}
    for cond_key, path in PRED_FILES[story_model].items():
        pb = binarize(load_json(path), ids)
        f1_res[cond_key]  = compute_f1(gold_bin, pb)
        cooc[cond_key]    = cooccurrence_matrix(gold_bin, pb)
        binconf[cond_key] = binary_confusion(gold_bin, pb)

    all_data[story_model] = dict(ids=ids, gold_bin=gold_bin,
                                  f1=f1_res, cooc=cooc, binconf=binconf)

COND_ORDER = [
    ("Zero-shot",    "GPT-4o"),
    ("Zero-shot",    "GPT-5"),
    ("Few-shot",     "GPT-4o"),
    ("Few-shot",     "GPT-5"),
    ("CoT Few-shot", "GPT-4o"),
    ("CoT Few-shot", "GPT-5"),
]

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 1 – Table 1: F1 scores  (one table per story model, 3 figures)
# ════════════════════════════════════════════════════════════════════════════
def plot_table1(story_model, save_path):
    f1_res = all_data[story_model]["f1"]

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.axis('off')

    col_labels = ["Prompt style", "Model"] + CATEGORIES + ["Macro F1"]
    rows = []
    macros_by_prompt = {p: {} for p in PROMPTS}

    for prompt in PROMPTS:
        for model in MODELS:
            per_cat, macro = f1_res[(prompt, model)]
            row = [prompt, model]
            for cat in CATEGORIES:
                v = per_cat[cat]
                row.append(f"{v:.3f}" if v > 0 else "—")
            row.append(f"{macro:.3f}")
            rows.append(row)
            macros_by_prompt[prompt][model] = macro

    table = ax.table(cellText=rows, colLabels=col_labels,
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)

    # Header
    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Alternate row shading
    for ri in range(1, len(rows) + 1):
        color = '#f0f4f8' if ri % 2 == 1 else 'white'
        for cj in range(len(col_labels)):
            table[ri, cj].set_facecolor(color)

    # Best macro per prompt in bold blue
    macro_col = len(col_labels) - 1
    for pi, prompt in enumerate(PROMPTS):
        best_model = max(macros_by_prompt[prompt], key=macros_by_prompt[prompt].get)
        row_idx = pi * 2 + (1 if best_model == "GPT-4o" else 2)
        table[row_idx, macro_col].set_text_props(color='#2980b9', fontweight='bold')
        table[row_idx, 1].set_text_props(color='#2980b9', fontweight='bold')

    story_label = story_model.replace("GPT-", "GPT-")
    ax.set_title(
        f"Table 1. Classification F1 scores by prompt style and model\n"
        f"Evaluated on {story_label}–generated stories (N = 160). "
        f"Best macro F1 per prompt style in bold blue. '—' = 0.000.",
        fontsize=10, loc='left', pad=12
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 2 – Co-occurrence heatmaps (2×3 grid per story model)
# ════════════════════════════════════════════════════════════════════════════
def plot_confusion_matrices(story_model, save_path):
    cooc = all_data[story_model]["cooc"]
    vmax = max(m.max() for m in cooc.values())

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(
        f"Confusion Matrices by Condition  (True label × Predicted label)\n"
        f"{story_model}–generated stories",
        fontsize=14, fontweight='bold', y=1.01
    )

    grid = [
        ("Zero-shot",    "GPT-4o", axes[0, 0]),
        ("Zero-shot",    "GPT-5",  axes[0, 1]),
        ("Few-shot",     "GPT-4o", axes[0, 2]),
        ("Few-shot",     "GPT-5",  axes[1, 0]),
        ("CoT Few-shot", "GPT-4o", axes[1, 1]),
        ("CoT Few-shot", "GPT-5",  axes[1, 2]),
    ]

    for prompt, model, ax in grid:
        mat = cooc[(prompt, model)]
        im = ax.imshow(mat, cmap='Blues', vmin=0, vmax=vmax, aspect='auto')
        ax.set_xticks(range(len(CATEGORIES)))
        ax.set_yticks(range(len(CATEGORIES)))
        ax.set_xticklabels(CATEGORIES, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(CATEGORIES, fontsize=8)
        ax.set_xlabel("Predicted label", fontsize=8)
        ax.set_ylabel("True label", fontsize=8)
        ax.set_title(f"{prompt}\n{model}", fontsize=10, fontweight='bold')

        for i in range(len(CATEGORIES)):
            for j in range(len(CATEGORIES)):
                val = mat[i, j]
                color = 'white' if val > vmax * 0.6 else 'black'
                weight = 'bold' if i == j else 'normal'
                ax.text(j, i, str(val), ha='center', va='center',
                        fontsize=9, color=color, fontweight=weight)

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.text(0.5, -0.01,
             "Diagonal cells = correct predictions (TP).  Color scale shared across conditions.",
             ha='center', fontsize=9, style='italic')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 3 – Per-category 2×2 confusion matrices (7 cats × 6 conds)
# ════════════════════════════════════════════════════════════════════════════
def plot_per_category_binary(story_model, save_path):
    binconf = all_data[story_model]["binconf"]
    cell_labels = [["TN", "FP"], ["FN", "TP"]]

    fig, axes = plt.subplots(len(CATEGORIES), 6,
                             figsize=(6 * 3.2, len(CATEGORIES) * 3.0),
                             squeeze=False)
    fig.suptitle(
        f"Per-category 2×2 Confusion Matrices\n"
        f"{story_model}–generated stories  |  rows = category, cols = condition",
        fontsize=13, fontweight='bold', y=1.005
    )

    for ci, (prompt, model) in enumerate(COND_ORDER):
        axes[0, ci].set_title(f"{prompt}\n{model}", fontsize=9, fontweight='bold')

    for ri, cat in enumerate(CATEGORIES):
        axes[ri, 0].set_ylabel(cat, fontsize=11, fontweight='bold', labelpad=8)
        for ci, key in enumerate(COND_ORDER):
            ax = axes[ri, ci]
            TP, FP, FN, TN = binconf[key][cat]
            mat2x2 = np.array([[TN, FP], [FN, TP]])
            vmax2 = max(mat2x2.max(), 1)

            ax.imshow(mat2x2, cmap=plt.cm.Blues, vmin=0, vmax=vmax2, aspect='auto')
            for ii in range(2):
                for jj in range(2):
                    val = mat2x2[ii, jj]
                    tc = 'white' if val > vmax2 * 0.6 else 'black'
                    bold = 'bold' if (ii == 1 and jj == 1) else 'normal'
                    ax.text(jj, ii, f"{cell_labels[ii][jj]}\n{val}",
                            ha='center', va='center', fontsize=8.5,
                            color=tc, fontweight=bold)

            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=7)
            ax.set_yticklabels(["Gold 0", "Gold 1"], fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 4 – Cross-story-model F1 summary heatmap (overview across all 3)
# ════════════════════════════════════════════════════════════════════════════
def plot_summary_heatmap(save_path):
    """
    Rows = 6 conditions, Cols = 3 story models.
    Cell = Macro F1. Side-by-side per-category breakdown also shown.
    """
    fig, axes = plt.subplots(1, len(CATEGORIES) + 1,
                             figsize=(18, 5), gridspec_kw={'wspace': 0.05})

    macro_mat = np.zeros((6, 3))
    cat_mats  = {cat: np.zeros((6, 3)) for cat in CATEGORIES}

    for ci, key in enumerate(COND_ORDER):
        for si, sm in enumerate(STORY_MODELS):
            per_cat, macro = all_data[sm]["f1"][key]
            macro_mat[ci, si] = macro
            for cat in CATEGORIES:
                cat_mats[cat][ci, si] = per_cat[cat]

    row_labels = [f"{p}\n{m}" for p, m in COND_ORDER]
    col_labels = [sm.replace("GPT-", "GPT-") for sm in STORY_MODELS]

    vmax = 0.6
    cmap = plt.cm.YlOrRd

    # Macro F1 panel
    ax = axes[0]
    im = ax.imshow(macro_mat, cmap=cmap, vmin=0, vmax=vmax, aspect='auto')
    ax.set_xticks(range(3))
    ax.set_yticks(range(6))
    ax.set_xticklabels(col_labels, fontsize=8, rotation=30, ha='right')
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_title("Macro F1", fontsize=9, fontweight='bold')
    for i in range(6):
        for j in range(3):
            val = macro_mat[i, j]
            tc = 'white' if val > vmax * 0.65 else 'black'
            ax.text(j, i, f"{val:.3f}", ha='center', va='center', fontsize=7.5, color=tc)

    # Per-category panels
    for ki, cat in enumerate(CATEGORIES):
        ax = axes[ki + 1]
        im2 = ax.imshow(cat_mats[cat], cmap=cmap, vmin=0, vmax=vmax, aspect='auto')
        ax.set_xticks(range(3))
        ax.set_yticks(range(6))
        ax.set_xticklabels(col_labels, fontsize=7, rotation=30, ha='right')
        ax.set_yticklabels([], fontsize=7)
        ax.set_title(cat, fontsize=9, fontweight='bold')
        for i in range(6):
            for j in range(3):
                val = cat_mats[cat][i, j]
                tc = 'white' if val > vmax * 0.65 else 'black'
                ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=7, color=tc)

    plt.colorbar(im2, ax=axes[-1], fraction=0.08, pad=0.04, label="F1")
    fig.suptitle(
        "Summary F1 Heatmap  (rows = condition, cols = story model)\n"
        "Left panel: Macro F1  |  Right panels: per-category F1",
        fontsize=12, fontweight='bold', y=1.03
    )
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")

# ════════════════════════════════════════════════════════════════════════════
# BINARY (NONE=0 / C-label=1) HELPERS
# ════════════════════════════════════════════════════════════════════════════
VALID_LABELS = set(CATEGORIES)

def to_binary_B(pred_labels, gt_labels):
    """
    Interpretation B (partial-match):
      true=1  if gold contains any C-label
      pred=1  if pred & gold share at least one C-label  (TP)
              OR gold is NONE and pred has any C-label    (FP)
      otherwise pred=0
    """
    gt_set   = set(gt_labels)   & VALID_LABELS
    pred_set = set(pred_labels) & VALID_LABELS
    true_val = 1 if gt_set else 0
    if gt_set and pred_set:
        pred_val = 1 if (gt_set & pred_set) else 0
    elif not gt_set and pred_set:
        pred_val = 1
    else:
        pred_val = 0
    return true_val, pred_val

def compute_binary_metrics(gold_raw, pred_raw, ids):
    y_true, y_pred = [], []
    for i in ids:
        t, p = to_binary_B(pred_raw.get(i, []), gold_raw.get(i, []))
        y_true.append(t)
        y_pred.append(p)
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1])
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    return cm, prec, rec, f1

# Precompute binary metrics for all conditions × story models
binary_data = {}   # binary_data[story_model][cond_key] = (cm, P, R, F1)
for story_model in STORY_MODELS:
    gold_raw = load_json(GOLD_FILES[story_model])
    ids = sorted(gold_raw.keys())
    binary_data[story_model] = {}
    for cond_key, path in PRED_FILES[story_model].items():
        pred_raw = load_json(path)
        binary_data[story_model][cond_key] = compute_binary_metrics(gold_raw, pred_raw, ids)

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 5 – Binary 2×2 CM per story model  (A: 3 figures × 6 conditions)
# ════════════════════════════════════════════════════════════════════════════
def plot_binary_cm_per_story(story_model, save_path):
    """2×3 grid of 2×2 binary confusion matrices for one story model."""
    fig = plt.figure(figsize=(16, 11))
    gs  = gridspec.GridSpec(3, 3, figure=fig,
                            height_ratios=[0.08, 1, 1],
                            hspace=0.55, wspace=0.38,
                            top=0.93, bottom=0.06,
                            left=0.07, right=0.97)

    ax_header = fig.add_subplot(gs[0, :])
    ax_header.axis('off')
    ax_header.text(0.5, 0.5,
                   f'Binary CM (NONE=0 / C-label=1)  —  {story_model}–generated stories',
                   ha='center', va='center', fontsize=12, fontweight='bold',
                   transform=ax_header.transAxes,
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8EEF7',
                             edgecolor='#5577AA', linewidth=1.2))

    cell_labels = [["TN", "FP"], ["FN", "TP"]]
    CMAP = 'Blues'

    for idx, (prompt, model) in enumerate(COND_ORDER):
        row = 1 + idx // 3
        col = idx % 3
        ax  = fig.add_subplot(gs[row, col])

        cm_data, prec, rec, f1v = binary_data[story_model][(prompt, model)]
        n_rows  = cm_data.sum(axis=1, keepdims=True)
        cm_norm = np.where(n_rows > 0, cm_data / n_rows, 0).astype(float)

        im = ax.imshow(cm_norm, cmap=CMAP, vmin=0.0, vmax=1.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.04)
        cbar.ax.tick_params(labelsize=8)
        cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        cbar.set_ticklabels(['0%', '25%', '50%', '75%', '100%'])

        for i in range(2):
            for j in range(2):
                count = cm_data[i, j]
                pct   = 100 * cm_norm[i, j]
                tc    = 'white' if cm_norm[i, j] >= 0.55 else 'black'
                ax.text(j, i, f'{cell_labels[i][j]}\n{count}\n({pct:.1f}%)',
                        ha='center', va='center', fontsize=10, fontweight='bold', color=tc)

        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['0 (NONE)', '1 (C-label)'], fontsize=8)
        ax.set_yticklabels(['0 (NONE)', '1 (C-label)'], fontsize=8)
        ax.set_xlabel('Predicted Label', fontsize=9)
        ax.set_ylabel('True Label',      fontsize=9)

        ax.text(0.5, 1.13, f'{prompt}  /  Judge: {model}',
                ha='center', va='bottom', fontsize=8.5,
                transform=ax.transAxes, color='#222222',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#F0F4FA', edgecolor='none'))
        ax.text(0.5, 1.03, f'P={prec:.2f}   R={rec:.2f}   F1={f1v:.2f}',
                ha='center', va='bottom', fontsize=8.5, fontstyle='italic',
                transform=ax.transAxes, color='#444444')

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")

# ════════════════════════════════════════════════════════════════════════════
# FIGURE 6 – Binary 2×2 CM: all 18 conditions in one figure  (C)
# ════════════════════════════════════════════════════════════════════════════
def plot_binary_cm_all(save_path):
    """
    3 rows (story models: 4omini / 4o / 5)
    × 6 cols (conditions: Zero/Few/CoT × GPT-4o/GPT-5)
    Each cell: 2×2 binary confusion matrix (row-normalised, counts+%).
    """
    n_rows = len(STORY_MODELS)   # 3
    n_cols = len(COND_ORDER)     # 6
    cell_labels = [["TN", "FP"], ["FN", "TP"]]
    CMAP = 'Blues'

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 3.6, n_rows * 3.8),
                             squeeze=False)
    fig.suptitle(
        'Binary Confusion Matrices — All Conditions\n'
        '(NONE=0 / any C-label=1,  rows = story model, cols = prompt × judge model)',
        fontsize=13, fontweight='bold', y=1.01
    )

    # Column headers
    for ci, (prompt, model) in enumerate(COND_ORDER):
        axes[0, ci].set_title(f'{prompt}\nJudge: {model}',
                              fontsize=9, fontweight='bold', pad=6)

    # Row labels (story model)
    for ri, sm in enumerate(STORY_MODELS):
        axes[ri, 0].set_ylabel(f'Story: {sm}', fontsize=9,
                               fontweight='bold', labelpad=10)

    for ri, sm in enumerate(STORY_MODELS):
        for ci, cond_key in enumerate(COND_ORDER):
            ax = axes[ri, ci]
            cm_data, prec, rec, f1v = binary_data[sm][cond_key]
            n_r     = cm_data.sum(axis=1, keepdims=True)
            cm_norm = np.where(n_r > 0, cm_data / n_r, 0).astype(float)

            ax.imshow(cm_norm, cmap=CMAP, vmin=0.0, vmax=1.0, aspect='auto')

            for i in range(2):
                for j in range(2):
                    count = cm_data[i, j]
                    pct   = 100 * cm_norm[i, j]
                    tc    = 'white' if cm_norm[i, j] >= 0.55 else 'black'
                    lbl   = cell_labels[i][j]
                    bold  = 'bold' if (i == 1 and j == 1) else 'normal'
                    ax.text(j, i, f'{lbl}\n{count}\n({pct:.0f}%)',
                            ha='center', va='center', fontsize=8,
                            fontweight=bold, color=tc)

            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(['0', '1'], fontsize=7)
            ax.set_yticklabels(['0', '1'], fontsize=7)
            ax.set_xlabel('Pred', fontsize=7)
            ax.set_ylabel('True', fontsize=7)

            # Metrics below each cell
            ax.text(0.5, -0.18, f'P={prec:.2f}  R={rec:.2f}  F1={f1v:.2f}',
                    ha='center', va='top', fontsize=7, fontstyle='italic',
                    transform=ax.transAxes, color='#444444')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")

# ── Run all ──────────────────────────────────────────────────────────────────
slug = {"GPT-4o mini": "4omini", "GPT-4o": "4o", "GPT-5": "5"}

# Order: 4omini → 4o → 5
for sm in STORY_MODELS:
    s = slug[sm]
    print(f"\n── {sm} ──")
    plot_table1(sm,                f"./outputs/table1_{s}.png")
    plot_confusion_matrices(sm,    f"./outputs/table2_cooc_{s}.png")
    plot_per_category_binary(sm,   f"./outputs/table3_binary_{s}.png")
    plot_binary_cm_per_story(sm,   f"./outputs/table5_binary_{s}.png")

print("\n── Summary (multi-label F1) ──")
plot_summary_heatmap("./outputs/table4_summary.png")

print("\n── Binary CM: all 18 conditions ──")
plot_binary_cm_all("./outputs/table6_binary_all.png")

print("\nAll done.")