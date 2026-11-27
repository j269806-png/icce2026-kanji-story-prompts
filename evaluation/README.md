# Investigating Oddness Annotation Ambiguity in LLM-Generated Stories for Elementary School Kanji Learning — 評価コード

ICCE 2026 の論文・発表で示した数値を再現するためのデータとコードです。
論文の数値（F1, Macro-F1）に加えて、発表で追加したベースラインと Cohen's κ を計算します。

## 実行方法

```bash
python -m venv .venv && source .venv/bin/activate   # 任意
pip install -r requirements.txt
bash run_all.sh            # 分析 → 描画（約20秒）
```

個別に実行する場合（リポジトリ直下で）:

| 順 | コマンド | 内容 | 出力 |
|---|---|---|---|
| 1 | `python scripts/eval_all.py` | 160件 × 3物語セットの評価（2値・7値、ベースライン、κ、95%CI、検定） | `results/binary_eval.csv`, `multilabel_eval.csv`, `baselines.csv`, `table3_macroF1.csv` |
| 2 | `python scripts/kappa41.py` | 2人でアノテーションした41件での κ（2人目の人手 vs LLM） | `results/kappa41.csv`, `kappa41_notes.txt` |
| 3 | `python scripts/make_tables.py` | 1・2 の CSV から表と図を描く（計算はしない） | `figures/*.png` |

分析（1・2）と描画（3）を分けているので、表の見た目だけ直したいときは 3 だけを実行すれば済みます。
乱数は `SEED=0` で固定しているため、何度実行しても同じ値になります。

## フォルダ構成

```
data/
  gold/                 人手ゴールド
    人手データ{4omini,4o,5}.json          7値（C01〜C07 / NONE、マルチラベル）
    人手{4omini,4o,5}_binary_labels.json  2値（ground_truth: 1=違和感あり）
  predictions/          LLM の判定結果（{j}=判定モデル 4o/5, {s}=物語の生成モデル 4omini/4o/5）
    binary/             2値専用プロンプト     binary_CoT_{j}_on_{s}.json（final_label）
    zero-shot/          7値 Zero-shot          zero-result_{j}_on_{s}.json
    few-shot/           7値 Few-shot           result_{j}_on_{s}.json
    cot/                7値 CoT Few-shot       result_cot_{j}_on_{s}.json
  annotators/           41件の2人分のアノテーション（Y=主アノテーター, M=2人目）
scripts/
  confusion_8.py        論文の Table 3 を計算した元のスクリプト（参照用。パスは作成者の環境のまま）
  eval_all.py           分析（160件）
  kappa41.py            分析（41件）
  make_tables.py        描画
results/                分析の出力 CSV
figures/                表・図の PNG
```

## 論文・スライドの数値との対応

| 場所 | 数値 | 出どころ |
|---|---|---|
| 論文 Table 3 / スライド18 | Macro-F1 18セル（最大 0.237 = GPT-5, Zero-shot, GPT-4o の物語） | `results/table3_macroF1.csv` |
| スライド19 | 2値 F1 0.671（GPT-5 判定, GPT-4o の物語） | `binary_eval.csv`（task=binary_prompt） |
| スライド18・19 の chance | 7値 0.080 / 0.084 / 0.109、2値 0.524 / 0.542 / 0.662 | `baselines.csv`（stratified_random） |
| スライド19 の ‘always odd’ | 0.689 / 0.704 / 0.797 | `baselines.csv`（all_positive） |
| スライド20 | κ: 人手 M 0.61 / 0.085、GPT-4o 0.31 / 0.069、GPT-5 0.22 / 0.268 | `kappa41.csv` |
| Appendix A | ベースライン一覧 | `figures/T1_*.png`, `T2_*.png` |
| Appendix B | 2値 κ（2つのルート） | `figures/T3_*.png` |
| Appendix C | 7値 macro κ（18セル）、41件の比較 | `figures/T4_*.png`, `T5_*.png`, `T6_*.png` |

VS Code などで実行したら、上の表の値と CSV の値が同じかを確かめてください。

## 指標の定義

- **Macro-F1（7値）**: C01〜C07 の7ラベルそれぞれの F1 の単純平均。`confusion_8.py` と同じく
  `zero_division=0`、ラベルごとの F1 を小数第3位で丸めてから平均。
  Natural（NONE）は回答の選択肢には含まれるが採点しない（論文の “eight-label” は選択肢の数）。
- **F1（2値）**: 「違和感あり」を陽性とした F1。
- **Cohen's κ**: (一致率 − 偶然の一致率) / (1 − 偶然の一致率)。0 = 偶然と同じ、1 = 完全一致。
  7値はラベルごとの κ を、ゴールドに1件以上あるラベルだけで平均（macro κ）。
- **ベースライン**（ゴールドだけで決まり、プロンプトにはよらない）
  - stratified random: ゴールドと同じ頻度でランダムにラベルを付ける（10,000回の平均 ± SD）
  - uniform random: 各ラベルを 50% でランダムに付ける
  - always odd（2値）/ all labels（7値）: すべての物語に「あり」/全ラベルを付ける
- **95%CI**: 物語単位のブートストラップ（2,000回、パーセンタイル法）
- **p 値**: 予測を物語間で入れ替える並べ替え検定（10,000回、片側）
- **2値の2つのルート**
  - binary_prompt: 2値専用プロンプトで直接たずねた結果
  - collapsed_from_7: 7値の出力で C ラベルが1つでもあれば「違和感あり」とみなした結果

## データについての注意

- 2値ゴールドは7値ゴールドの「C ラベルの有無」と全件一致することを `eval_all.py` で確認済み。
- `result_cot_5_on_4o.json` の「半」は出力が `ERROR` のため、ラベルなしとして扱う。
- 41件（`kappa41.py`）でスライドの値を再現するための扱い:
  - annotator_M の (今, gpt-4o) の C01 が日付型になっているため 0 とする
  - Natural は NONE 列から取る（M の 親・理 はどのラベルも空のため Natural ではない扱い）
- annotator_Y.xlsx とゴールド JSON は3件で値が異なる（41件の κ は xlsx を基準に計算）:
  午（gpt-4o）、明（gpt-4o-mini）、親（gpt-5）。詳細は `results/kappa41_notes.txt`。

## ライセンス

TODO（コードとデータでライセンスを分ける場合はここに記載）
