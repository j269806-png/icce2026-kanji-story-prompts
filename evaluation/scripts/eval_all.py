"""
eval_all.py — 違和感検出の評価（2値・7値）を1本で計算するスクリプト

出力（results/ フォルダ）
  binary_eval.csv      2値の評価
                         task=binary_prompt   : 2値専用プロンプト（binary_CoT_*、final_label）
                         task=collapsed_from_7: 7値分類の出力を「C ラベルが1つでもあれば 1」に変換
  multilabel_eval.csv  7値（C01〜C07）の評価（18条件）
  baselines.csv        物語セットごとのベースライン（2値・7値）
  table3_macroF1.csv   論文 Table 3 と同じ並びの Macro-F1（18セル）

指標
  2値 : P, R, F1 [95%CI], Accuracy, Cohen's κ [95%CI], MCC, 並べ替え検定 p（κ）
  7値 : Macro-F1 [95%CI], macro κ [95%CI], ラベルごとの F1・κ, 並べ替え検定 p（Macro-F1・κ）
        Macro-F1 は confusion_8.py と同じ方法（C01〜C07, zero_division=0,
        ラベルごとの F1 を小数第3位で丸めてから平均）
        macro κ はゴールドに1件以上あるラベルだけで平均
  ベースライン : 全部「あり」/全ラベル付与, 層化ランダム, 一様ランダム（0.5）
        ランダムは N_SIM 回のシミュレーションの平均・標準偏差・上位5%値

  95%CI はブートストラップ（物語単位の復元抽出, N_BOOT 回, パーセンタイル法）
  並べ替え検定は予測を物語間で入れ替える（N_PERM 回, 片側）

使い方:  python scripts/eval_all.py        （リポジトリ直下で実行）
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

# ── 設定 ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results"
SEED, N_BOOT, N_PERM, N_SIM = 0, 2000, 10000, 10000

CATS = [f"C0{i}" for i in range(1, 8)]
STORIES = {"GPT-4o mini": "4omini", "GPT-4o": "4o", "GPT-5": "5"}
JUDGES = {"GPT-4o": "4o", "GPT-5": "5"}
PROMPTS = {"Zero-shot": ("zero-shot", "zero-result_{j}_on_{s}.json"),
           "Few-shot": ("few-shot", "result_{j}_on_{s}.json"),
           "CoT Few-shot": ("cot", "result_cot_{j}_on_{s}.json")}
GOLD_MULTI = "gold/人手データ{s}.json"
GOLD_BIN = "gold/人手{s}_binary_labels.json"
PRED_BIN = "predictions/binary/binary_CoT_{j}_on_{s}.json"

rng = np.random.default_rng(SEED)
notes = []


# ── 読み込み ─────────────────────────────────────────────────────────
def load(rel):
    with open(DATA / rel, encoding="utf-8") as f:
        return json.load(f)


def multi_matrix(records, ids, name):
    d = {r["id"]: r.get("labels", []) for r in records}
    missing = [i for i in ids if i not in d]
    bad = [i for i in ids if any(l not in CATS + ["NONE"] for l in d.get(i, []))]
    if missing:
        notes.append(f"{name}: 予測なし {missing}（ラベルなし扱い）")
    if bad:
        notes.append(f"{name}: 不正なラベル {[(i, d[i]) for i in bad]}（C ラベル以外は無視）")
    return np.array([[int(c in d.get(i, [])) for c in CATS] for i in ids])


def binary_vector(records, ids, name, key="final_label"):
    d = {r["id"]: r for r in records}
    out, bad = [], []
    for i in ids:
        v = d.get(i, {}).get(key)
        if v not in (0, 1):
            bad.append(i)
            v = 0
        out.append(v)
    if bad:
        notes.append(f"{name}: {key} が 0/1 でない {bad}（0 扱い）")
    return np.array(out)


# ── 指標 ─────────────────────────────────────────────────────────────
def confusion(y, p):
    tp = int((y & p).sum()); fp = int(((1 - y) & p).sum())
    fn = int((y & (1 - p)).sum()); tn = int(((1 - y) & (1 - p)).sum())
    return tp, fp, fn, tn


def bin_metrics(y, p):
    tp, fp, fn, tn = confusion(y, p)
    n = tp + fp + fn + tn
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    acc = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    k = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, P=P, R=R, F1=F, Acc=acc, kappa=k, MCC=mcc)


def label_f1(G, P):
    tp = (G & P).sum(0); fp = ((1 - G) & P).sum(0); fn = (G & (1 - P)).sum(0)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def label_kappa(G, P):
    g, p = G.mean(0), P.mean(0)
    po = (G == P).mean(0)
    pe = g * p + (1 - g) * (1 - p)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pe < 1, (po - pe) / (1 - pe), np.nan)


def macro_f1_paper(G, P):  # confusion_8.py と同じ丸め方
    per = [round(f1_score(G[:, j], P[:, j], zero_division=0), 3) for j in range(G.shape[1])]
    return round(float(np.mean(per)), 3)


def macro_kappa(G, P, valid):
    return float(np.nanmean(label_kappa(G, P)[valid]))


def ci(vals):
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def perm_p(obs, null):
    return (1 + int((np.asarray(null) >= obs - 1e-12).sum())) / (len(null) + 1)


def r3(x):
    return round(float(x), 3) if x is not None and not (isinstance(x, float) and math.isnan(x)) else ""


# ── 2値の評価 ────────────────────────────────────────────────────────
def eval_binary(y, p, meta):
    m = bin_metrics(y, p)
    n = len(y)
    bF, bK = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        mb = bin_metrics(y[idx], p[idx]); bF.append(mb["F1"]); bK.append(mb["kappa"])
    nk = [bin_metrics(y, p[rng.permutation(n)])["kappa"] for _ in range(N_PERM)]
    return dict(**meta, n=n, gold_pos=int(y.sum()), p_gold=r3(y.mean()), pred_pos=int(p.sum()),
                TP=m["TP"], FP=m["FP"], FN=m["FN"], TN=m["TN"],
                P=r3(m["P"]), R=r3(m["R"]), F1=r3(m["F1"]), F1_CI_low=ci(bF)[0], F1_CI_high=ci(bF)[1],
                Acc=r3(m["Acc"]), kappa=r3(m["kappa"]), kappa_CI_low=ci(bK)[0], kappa_CI_high=ci(bK)[1],
                MCC=r3(m["MCC"]), perm_p_kappa=round(perm_p(m["kappa"], nk), 4))


# ── 7値の評価 ────────────────────────────────────────────────────────
def eval_multi(G, P, meta):
    n = len(G)
    valid = G.sum(0) > 0
    mf, mk = macro_f1_paper(G, P), macro_kappa(G, P, valid)
    bF, bK = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        Gb, Pb = G[idx], P[idx]
        bF.append(label_f1(Gb, Pb).mean()); bK.append(macro_kappa(Gb, Pb, valid & (Gb.sum(0) > 0)))
    nF, nK = [], []
    for _ in range(N_PERM):
        Pp = P[rng.permutation(n)]
        nF.append(label_f1(G, Pp).mean()); nK.append(macro_kappa(G, Pp, valid))
    per_f, per_k = label_f1(G, P), label_kappa(G, P)
    row = dict(**meta, n=n, macro_F1=mf, F1_CI_low=ci(bF)[0], F1_CI_high=ci(bF)[1],
               perm_p_F1=round(perm_p(label_f1(G, P).mean(), nF), 4),
               macro_kappa=r3(mk), kappa_CI_low=ci(bK)[0], kappa_CI_high=ci(bK)[1],
               perm_p_kappa=round(perm_p(mk, nK), 4))
    for j, c in enumerate(CATS):
        row[f"n_gold_{c}"] = int(G[:, j].sum())
        row[f"F1_{c}"] = r3(per_f[j])
        row[f"kappa_{c}"] = r3(per_k[j])
    return row


# ── ベースライン ──────────────────────────────────────────────────────
def sim_stats(vals):
    v = np.asarray(vals)
    return r3(v.mean()), r3(v.std()), r3(np.percentile(v, 95))


def baselines_binary(y, story):
    n, p = len(y), y.mean()
    rows = [dict(task="binary", story=story, baseline="all_positive", metric="F1",
                 value=r3(2 * p / (1 + p)), sd="", p95="", note="κ=0")]
    for name, q in [("stratified_random", p), ("uniform_random", 0.5)]:
        f = [bin_metrics(y, (rng.random(n) < q).astype(int))["F1"] for _ in range(N_SIM)]
        m, s, h = sim_stats(f)
        rows.append(dict(task="binary", story=story, baseline=name, metric="F1",
                         value=m, sd=s, p95=h, note="κ≈0"))
    return rows


def baselines_multi(G, story):
    n = len(G); prev = G.mean(0)
    rows = [dict(task="7label", story=story, baseline="all_labels", metric="macro_F1",
                 value=macro_f1_paper(G, np.ones_like(G)), sd="", p95="", note="κ=0")]
    for name, q in [("stratified_random", prev), ("uniform_random", np.full(7, 0.5))]:
        f = [label_f1(G, (rng.random(G.shape) < q).astype(int)).mean() for _ in range(N_SIM)]
        m, s, h = sim_stats(f)
        rows.append(dict(task="7label", story=story, baseline=name, metric="macro_F1",
                         value=m, sd=s, p95=h, note="κ≈0"))
    zero = [c for c, k in zip(CATS, G.sum(0)) if k == 0]
    if zero:
        rows.append(dict(task="7label", story=story, baseline="upper_bound", metric="macro_F1",
                         value=r3((7 - len(zero)) / 7), sd="", p95="",
                         note=f"ゴールド0件のラベル {zero} があるため完全一致でもこの値が上限"))
    return rows


# ── 実行 ─────────────────────────────────────────────────────────────
def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    bin_rows, multi_rows, base_rows = [], [], []
    for story, s in STORIES.items():
        gm = load(GOLD_MULTI.format(s=s))
        ids = sorted(r["id"] for r in gm)
        G = multi_matrix(gm, ids, f"gold {story}")
        y = binary_vector(load(GOLD_BIN.format(s=s)), ids, f"binary gold {story}", key="ground_truth")
        y_from_multi = (G.sum(1) > 0).astype(int)
        diff = [i for i, a, b in zip(ids, y, y_from_multi) if a != b]
        if diff:
            notes.append(f"{story}: 2値ゴールドと7値ゴールド（C ラベルの有無）が不一致 {diff}")
        base_rows += baselines_binary(y, story) + baselines_multi(G, story)

        for judge, j in JUDGES.items():
            p = binary_vector(load(PRED_BIN.format(j=j, s=s)), ids, f"binary {judge} on {story}")
            bin_rows.append(eval_binary(y, p, dict(task="binary_prompt", prompt="Binary CoT",
                                                   judge=judge, story=story)))
            for prompt, (folder, pat) in PROMPTS.items():
                P = multi_matrix(load(f"predictions/{folder}/" + pat.format(j=j, s=s)), ids,
                                 f"{prompt} {judge} on {story}")
                meta = dict(prompt=prompt, judge=judge, story=story)
                multi_rows.append(eval_multi(G, P, meta))
                bin_rows.append(eval_binary(y, (P.sum(1) > 0).astype(int),
                                            dict(task="collapsed_from_7", **meta)))
            print(f"done: {judge} on {story}")

    write_csv(OUT / "binary_eval.csv", bin_rows)
    write_csv(OUT / "multilabel_eval.csv", multi_rows)
    write_csv(OUT / "baselines.csv", base_rows)
    # 論文 Table 3 と同じ並び（行=プロンプト×判定モデル、列=物語セット）の Macro-F1
    t3 = []
    for prompt in PROMPTS:
        for judge in JUDGES:
            row = dict(prompt=prompt, judge=judge)
            for r in multi_rows:
                if r["prompt"] == prompt and r["judge"] == judge:
                    row[r["story"]] = r["macro_F1"]
            t3.append(row)
    write_csv(OUT / "table3_macroF1.csv", t3)

    print("\n[2値・2値専用プロンプト]")
    for r in bin_rows:
        if r["task"] == "binary_prompt":
            print(f"  {r['judge']:6s} {r['story']:11s} P={r['P']:.3f} R={r['R']:.3f} "
                  f"F1={r['F1']:.3f} [{r['F1_CI_low']:.3f},{r['F1_CI_high']:.3f}] "
                  f"κ={r['kappa']:.3f} [{r['kappa_CI_low']:.3f},{r['kappa_CI_high']:.3f}] p={r['perm_p_kappa']}")
    print("\n[7値]")
    for r in multi_rows:
        print(f"  {r['prompt']:12s} {r['judge']:6s} {r['story']:11s} "
              f"F1={r['macro_F1']:.3f} [{r['F1_CI_low']:.3f},{r['F1_CI_high']:.3f}] "
              f"κ={r['macro_kappa']:.3f} [{r['kappa_CI_low']:.3f},{r['kappa_CI_high']:.3f}] p={r['perm_p_kappa']}")
    print("\n[ベースライン]")
    for r in base_rows:
        print(f"  {r['task']:6s} {r['story']:11s} {r['baseline']:17s} {r['value']} "
              f"{'±' + str(r['sd']) if r['sd'] != '' else ''} {('p95=' + str(r['p95'])) if r['p95'] != '' else ''}")
    if notes:
        print("\n[注意]"); [print("  -", x) for x in notes]


if __name__ == "__main__":
    main()
