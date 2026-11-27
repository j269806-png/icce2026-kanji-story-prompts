"""
make_tables.py — results/ の CSV から、スライドに貼る表と図を PNG で描く

先に eval_all.py と kappa41.py を実行しておくこと（このスクリプトは計算をしない）。

出力（figures/ フォルダ）
  T1_binary_baselines.png    2値: ベースラインと LLM の F1                 → Appendix A
  T2_7label_baselines.png    7値: ベースラインと LLM の Macro-F1            → Appendix A
  T3_binary_kappa.png        2値: κ（2値専用プロンプト / 7値→2値）           → Appendix B
  T4_7label_kappa.png        7値: macro κ（18セル、並べ替え検定の星つき）     → Appendix C
  T5_kappa41.png             41件: 2人目の人手 vs LLM                       → Appendix C
  T6_kappa41_prompts.png     41件: プロンプト別（zero / few / CoT）          → Appendix C（質疑用）
  F1_kappa41_bar.png         スライド20の棒グラフ（参考。スライドでは PowerPoint のグラフを使用）

使い方:  python scripts/make_tables.py     （リポジトリ直下で実行）
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
DPI = 300

STORIES = ["GPT-4o mini", "GPT-4o", "GPT-5"]
JUDGES = ["GPT-4o", "GPT-5"]
PROMPTS = ["Zero-shot", "Few-shot", "CoT Few-shot"]
SHORT = {"Zero-shot": "Zero", "Few-shot": "Few", "CoT Few-shot": "CoT"}

# 色（必要ならスライドに合わせて変える）
HEAD_BG, HEAD_FG = "#1F3A5F", "white"
BAND_BG = "#EEF2F7"
LINE = "#B8C2CF"
TEXT = "#222222"
NOTE = "#555555"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


# ── CSV ──────────────────────────────────────────────────────────────
def read(name):
    with open(RES / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pick(rows, **kw):
    hit = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    assert len(hit) == 1, f"{kw} に当たる行が {len(hit)} 件"
    return hit[0]


def f3(x):
    return f"{float(x):.3f}"


def f2(x):
    return f"{float(x):.2f}"


def stars(p):
    p = float(p)
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def with_ci(v, lo, hi, d=2):
    f = f2 if d == 2 else f3
    return f"{f(v)} [{f(lo)}, {f(hi)}]"


# ── 表を描く ─────────────────────────────────────────────────────────
def draw_table(fname, title, header, rows, note="", col_w=None, bold_col0=True, groups=None):
    """
    header : 列見出しのリスト
    rows   : 行（文字列のリスト）のリスト
    groups : 見出しの上に載せるまとまり [(見出し, 開始列, 終了列), ...]（任意）
    """
    ncol = len(header)
    if col_w is None:
        col_w = [max(len(str(r[c])) for r in rows + [header]) * 0.105 + 0.35 for c in range(ncol)]
    # まとまりの見出しが列幅に収まらなければ、その範囲の列を均等に広げる
    for label, a, b in groups or []:
        need = len(label) * 0.115 + 0.4 - sum(col_w[a:b + 1])
        if need > 0:
            for c in range(a, b + 1):
                col_w[c] += need / (b - a + 1)
    # 注記・タイトルが収まらなければ最後の列を広げる
    need = max(len(note) * 0.072, len(title) * 0.12) + 0.2 - sum(col_w)
    if need > 0:
        col_w = [w + need / ncol for w in col_w]
    W = sum(col_w)
    row_h = 0.36
    n_head = 2 if groups else 1
    H = row_h * (len(rows) + n_head) + (0.55 if title else 0.1) + (0.45 if note else 0.1)

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    y = 0.1
    if title:
        ax.text(0.05, y + 0.22, title, fontsize=13, fontweight="bold", color=TEXT, va="center")
        y += 0.55
    xs = [sum(col_w[:i]) for i in range(ncol + 1)]

    if groups:
        ax.add_patch(plt.Rectangle((0, y), W, row_h, color=HEAD_BG, lw=0))
        for label, a, b in groups:
            ax.text((xs[a] + xs[b + 1]) / 2, y + row_h / 2, label, ha="center", va="center",
                    color=HEAD_FG, fontweight="bold")
            if label:
                ax.plot([xs[a] + 0.08, xs[b + 1] - 0.08], [y + row_h - 0.03] * 2, color=HEAD_FG, lw=0.8)
        y += row_h
    ax.add_patch(plt.Rectangle((0, y), W, row_h, color=HEAD_BG, lw=0))
    for c, h in enumerate(header):
        ax.text((xs[c] + xs[c + 1]) / 2, y + row_h / 2, h, ha="center", va="center",
                color=HEAD_FG, fontweight="bold")
    y += row_h

    for i, r in enumerate(rows):
        if i % 2 == 1:
            ax.add_patch(plt.Rectangle((0, y), W, row_h, color=BAND_BG, lw=0))
        for c, v in enumerate(r):
            ax.text((xs[c] + xs[c + 1]) / 2, y + row_h / 2, v, ha="center", va="center", color=TEXT,
                    fontweight="bold" if (c == 0 and bold_col0) else "normal")
        y += row_h
    ax.plot([0, W], [y, y], color=LINE, lw=1)
    if note:
        ax.text(0.05, y + 0.25, note, fontsize=9, color=NOTE, va="center")
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / fname, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("saved", FIG / fname)


# ── 各表 ─────────────────────────────────────────────────────────────
def t1(base, binr):
    rows = []
    for s in STORIES:
        ap = pick(base, task="binary", story=s, baseline="all_positive")
        st = pick(base, task="binary", story=s, baseline="stratified_random")
        un = pick(base, task="binary", story=s, baseline="uniform_random")
        p = pick(binr, task="binary_prompt", judge="GPT-4o", story=s)
        rows.append([s, p["n"], f"{float(p['p_gold']) * 100:.0f}%", f3(ap["value"]),
                     f"{f3(st['value'])} ± {f3(st['sd'])}", f"{f3(un['value'])} ± {f3(un['sd'])}"]
                    + [f3(pick(binr, task="binary_prompt", judge=j, story=s)["F1"]) for j in JUDGES])
    draw_table("T1_binary_baselines.png", "Odd or not: F1 vs. baselines",
               ["Stories", "n", "Odd", "Always odd", "Stratified random", "Uniform random",
                "GPT-4o", "GPT-5"], rows,
               groups=[("Baselines", 3, 5), ("LLM judge (binary CoT prompt)", 6, 7)],
               note="Random baselines: mean ± SD of 10,000 runs. "
                    "Stratified = random labels at the gold rate of odd stories.")


def t2(base, multi):
    rows = []
    for s in STORIES:
        al = pick(base, task="7label", story=s, baseline="all_labels")
        st = pick(base, task="7label", story=s, baseline="stratified_random")
        un = pick(base, task="7label", story=s, baseline="uniform_random")
        row = [s, f3(al["value"]), f"{f3(st['value'])} ± {f3(st['sd'])}", f"{f3(un['value'])} ± {f3(un['sd'])}"]
        for j in JUDGES:
            row += [f3(pick(multi, prompt=p, judge=j, story=s)["macro_F1"]) for p in PROMPTS]
        rows.append(row)
    draw_table("T2_7label_baselines.png", "Oddness type: Macro-F1 (C01–C07) vs. baselines",
               ["Stories", "All labels", "Stratified random", "Uniform random",
                "Zero", "Few", "CoT", "Zero", "Few", "CoT"], rows,
               groups=[("Baselines", 1, 3), ("GPT-4o judge", 4, 6), ("GPT-5 judge", 7, 9)],
               note="Macro-F1 over the 7 oddness labels C01–C07 (Natural is an answer option but not scored). "
                    "Baselines do not depend on the prompt.")


def t3(binr):
    rows = []
    for j in JUDGES:
        for s in STORIES:
            b = pick(binr, task="binary_prompt", judge=j, story=s)
            row = [j, s, with_ci(b["kappa"], b["kappa_CI_low"], b["kappa_CI_high"]) + stars(b["perm_p_kappa"])]
            for p in PROMPTS:
                c = pick(binr, task="collapsed_from_7", prompt=p, judge=j, story=s)
                row.append(f2(c["kappa"]) + stars(c["perm_p_kappa"]))
            rows.append(row)
    draw_table("T3_binary_kappa.png", "Odd or not: Cohen's κ by route",
               ["Judge", "Stories", "Binary CoT prompt", "Zero", "Few", "CoT"], rows,
               groups=[("", 0, 1), ("Asked directly", 2, 2), ("Collapsed from 7-label", 3, 5)],
               note="[95% bootstrap CI, 2,000 resamples]. Permutation test (10,000 shuffles, one-sided): "
                    "* p<.05, ** p<.01, *** p<.001.")


def t4(multi):
    rows = []
    for p in PROMPTS:
        for j in JUDGES:
            row = [p, j]
            for s in STORIES:
                r = pick(multi, prompt=p, judge=j, story=s)
                row.append(f2(r["macro_kappa"]) + stars(r["perm_p_kappa"]))
            rows.append(row)
    draw_table("T4_7label_kappa.png", "Oddness type: macro κ (C01–C07)",
               ["Prompt", "Judge"] + STORIES, rows,
               groups=[("", 0, 1), ("Stories generated by", 2, 4)],
               note="Mean of label-wise κ over labels present in the gold. "
                    "Permutation test: * p<.05, ** p<.01, *** p<.001.")


def t5(k41):
    def g(rater, prompt):
        return pick(k41, rater=rater, prompt=prompt)
    rows = []
    h = g("Human M", "Human")
    rows.append(["Second human (M)", "—",
                 with_ci(h["natural_kappa"], h["natural_CI_low"], h["natural_CI_high"]),
                 with_ci(h["macro_kappa"], h["macro_CI_low"], h["macro_CI_high"])])
    for j in JUDGES:
        b, z = g(j, "Binary CoT"), g(j, "Zero-shot")
        rows.append([j, "Binary CoT / Zero-shot",
                     with_ci(b["natural_kappa"], b["natural_CI_low"], b["natural_CI_high"]),
                     with_ci(z["macro_kappa"], z["macro_CI_low"], z["macro_CI_high"])])
    draw_table("T5_kappa41.png", "Same 41 stories: agreement with the main annotator (κ)",
               ["Rater", "Prompt (odd / type)", "Odd or not", "Type (macro κ)"], rows,
               note="Reference = main annotator. [95% bootstrap CI]. n = 41, so intervals are wide.")


def t6(k41):
    h = pick(k41, rater="Human M", prompt="Human")
    rows = [["Second human (M)", "—", f2(h["natural_kappa"]),
             with_ci(h["macro_kappa"], h["macro_CI_low"], h["macro_CI_high"])]]
    for j in JUDGES:
        for p in PROMPTS:
            r = pick(k41, rater=j, prompt=p)
            rows.append([j, p, f2(r["natural_kappa"]),
                         with_ci(r["macro_kappa"], r["macro_CI_low"], r["macro_CI_high"])])
    draw_table("T6_kappa41_prompts.png", "Same 41 stories: κ by prompt",
               ["Rater", "Prompt", "Odd or not (from 7-label)", "Type (macro κ)"], rows,
               note="Odd or not here = 'no C label' from the 7-label output. "
                    "Few-shot = labelled examples in the prompt; CoT Few-shot = examples + reasoning.")


def f1(k41):
    import numpy as np
    raters = [("Second human (M)", "Human M", "Human", "Human"),
              ("GPT-4o", "GPT-4o", "Binary CoT", "Zero-shot"),
              ("GPT-5", "GPT-5", "Binary CoT", "Zero-shot")]
    colors = ["#7A869A", "#4C78A8", "#F58518"]
    x = np.arange(2); w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, (lab, r, pb, pt) in enumerate(raters):
        v = [float(pick(k41, rater=r, prompt=pb)["natural_kappa"]),
             float(pick(k41, rater=r, prompt=pt)["macro_kappa"])]
        bars = ax.bar(x + (i - 1) * w, v, w, label=lab, color=colors[i])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.set_xticks(x, ["Odd or not", "Type"]); ax.set_ylabel("κ vs. main annotator")
    ax.set_ylim(0, 0.75); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9); ax.set_title("Same 41 stories", fontsize=12, fontweight="bold")
    fig.tight_layout(); FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "F1_kappa41_bar.png", dpi=DPI, facecolor="white"); plt.close(fig)
    print("saved", FIG / "F1_kappa41_bar.png")


def main():
    base, binr, multi, k41 = (read("baselines.csv"), read("binary_eval.csv"),
                              read("multilabel_eval.csv"), read("kappa41.csv"))
    t1(base, binr); t2(base, multi); t3(binr); t4(multi); t5(k41); t6(k41); f1(k41)


if __name__ == "__main__":
    main()
