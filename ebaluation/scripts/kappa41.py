"""
kappa41.py — 41件の物語で「2人目の人手」と「LLM」の一致度を、同じ基準（主アノテーター Y）で比べる

入力
  data/annotators/annotator_Y.xlsx   主アノテーター（基準）
  data/annotators/annotator_M.xlsx   2人目のアノテーター
  data/predictions/...               LLM の判定結果（41件に当たる行だけを使う）

出力
  results/kappa41.csv
    rater       Human M / GPT-4o / GPT-5
    prompt      Human / Binary CoT / Zero-shot / Few-shot / CoT Few-shot
    natural_*   「違和感なし（Natural）か」の2値 κ と 95%CI
    macro_*     種類（C01〜C07）の macro κ と 95%CI（2値専用プロンプトは種類を出さないので空欄）
    kappa_C0x   ラベルごとの κ
  results/kappa41_notes.txt  データの確認結果（xlsx とゴールド JSON の差など）

スライドの値を再現するための設定
  - 41件すべてを使う
  - (今, gpt-4o, C01) のセルが日付型になっているため 0 として扱う
  - 人手の Natural は NONE 列から取る（親・理はどのラベルも空なので Natural ではない扱い）
  - LLM の Natural: 2値専用プロンプトは final_label=0、7値プロンプトは C ラベルが1つもないこと

使い方:  python scripts/kappa41.py        （リポジトリ直下で実行）
"""
import csv
import datetime
import json
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results"
SEED, N_BOOT = 0, 2000

CATS = [f"C0{i}" for i in range(1, 8)]
GEN = {"gpt-4o-mini": "4omini", "gpt-4o": "4o", "gpt-5": "5"}
JUDGES = {"GPT-4o": "4o", "GPT-5": "5"}
PROMPTS = {"Zero-shot": ("zero-shot", "zero-result_{j}_on_{s}.json"),
           "Few-shot": ("few-shot", "result_{j}_on_{s}.json"),
           "CoT Few-shot": ("cot", "result_cot_{j}_on_{s}.json")}

rng = np.random.default_rng(SEED)


# ── 読み込み ─────────────────────────────────────────────────────────
def read_xlsx(path):
    """(漢字 id, 生成モデル) → {C01..C07, NONE: セルの値}"""
    ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    out = {}
    for r in ws.iter_rows(values_only=True):
        r = tuple(r) + (None,) * 12
        if r[0] and r[1] in GEN:
            out[(r[0], r[1])] = dict(zip(CATS + ["NONE"], r[3:11]))
    return out


def val(v):
    """空欄=0、日付型（入力ミス）=0、数値は 0 以外なら 1"""
    if v is None or v == "" or isinstance(v, (datetime.date, datetime.datetime)):
        return 0
    return int(float(v) != 0)


def load_json(rel):
    with open(DATA / rel, encoding="utf-8") as f:
        return {x["id"]: x for x in json.load(f)}


# ── 指標 ─────────────────────────────────────────────────────────────
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def macro(A, B):
    return np.nanmean([kappa(A[:, j], B[:, j]) for j in range(A.shape[1])])


def boot(f, *arrs):
    n = len(arrs[0]); v = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        v.append(f(*[a[i] for a in arrs]))
    return np.nanpercentile(v, [2.5, 97.5])


def r3(x):
    return "" if x is None or np.isnan(x) else round(float(x), 3)


# ── 実行 ─────────────────────────────────────────────────────────────
def main():
    OUT.mkdir(exist_ok=True)
    Y = read_xlsx(DATA / "annotators/annotator_Y.xlsx")
    M = read_xlsx(DATA / "annotators/annotator_M.xlsx")
    keys = sorted(Y)
    assert set(keys) == set(M), "Y と M で物語の組み合わせが一致しません"
    notes = [f"物語数: {len(keys)}"]

    # データの確認（日付セル、NONE 列と C ラベルの食い違い、ゴールド JSON との差）
    for name, A in [("Y", Y), ("M", M)]:
        for k in keys:
            for c, v in A[k].items():
                if isinstance(v, (datetime.date, datetime.datetime)):
                    notes.append(f"{name}: {k} の {c} が日付型 ({v}) → 0 として扱った")
        none_vs_c = [k for k in keys
                     if val(A[k]["NONE"]) != int(sum(val(A[k][c]) for c in CATS) == 0)]
        notes.append(f"{name}: NONE 列と『C ラベルなし』が食い違う物語 {none_vs_c}")
    for kid, g in keys:
        gold = load_json(f"gold/人手データ{GEN[g]}.json")
        ylab = {c for c in CATS if val(Y[(kid, g)][c])} or {"NONE"}
        glab = (set(gold[kid]["labels"]) & set(CATS)) or {"NONE"}
        if ylab != glab:
            notes.append(f"Y の xlsx とゴールド JSON が違う: {(kid, g)} xlsx={sorted(ylab)} json={sorted(glab)}")

    ynat = np.array([val(Y[k]["NONE"]) for k in keys])
    yC = np.array([[val(Y[k][c]) for c in CATS] for k in keys])

    rows = []

    def add(rater, prompt, nat, C):
        lo, hi = boot(kappa, ynat, nat)
        row = dict(rater=rater, prompt=prompt, n=len(keys),
                   natural_kappa=r3(kappa(ynat, nat)), natural_CI_low=r3(lo), natural_CI_high=r3(hi))
        if C is not None:
            lo2, hi2 = boot(macro, yC, C)
            row.update(macro_kappa=r3(macro(yC, C)), macro_CI_low=r3(lo2), macro_CI_high=r3(hi2))
            row.update({f"kappa_{c}": r3(kappa(yC[:, j], C[:, j])) for j, c in enumerate(CATS)})
        rows.append(row)

    # 2人目の人手
    add("Human M", "Human",
        np.array([val(M[k]["NONE"]) for k in keys]),
        np.array([[val(M[k][c]) for c in CATS] for k in keys]))

    # LLM（同じ41件の行だけを取り出す）
    for jn, j in JUDGES.items():
        b = {g: load_json(f"predictions/binary/binary_CoT_{j}_on_{s}.json") for g, s in GEN.items()}
        add(jn, "Binary CoT", np.array([1 - int(b[g][kid]["final_label"]) for kid, g in keys]), None)
        for pn, (folder, pat) in PROMPTS.items():
            p = {g: load_json(f"predictions/{folder}/" + pat.format(j=j, s=s)) for g, s in GEN.items()}
            C = np.array([[int(c in p[g][kid]["labels"]) for c in CATS] for kid, g in keys])
            add(jn, pn, (C.sum(1) == 0).astype(int), C)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "kappa41.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    (OUT / "kappa41_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")

    print("κ vs 主アノテーター Y（n=41）")
    for r in rows:
        s = f"  {r['rater']:8s} {r['prompt']:12s} Natural κ={r['natural_kappa']:+.3f} " \
            f"[{r['natural_CI_low']:+.2f}, {r['natural_CI_high']:+.2f}]"
        if "macro_kappa" in r and r.get("macro_kappa") != "":
            s += f" | type macro κ={r['macro_kappa']:+.3f} [{r['macro_CI_low']:+.2f}, {r['macro_CI_high']:+.2f}]"
        print(s)
    print("\n[確認]"); [print("  -", x) for x in notes]


if __name__ == "__main__":
    main()
