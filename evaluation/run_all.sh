#!/usr/bin/env bash
# 分析 → 描画を順に実行する（リポジトリ直下で: bash run_all.sh）
set -e
cd "$(dirname "$0")"
python scripts/eval_all.py
python scripts/kappa41.py
python scripts/make_tables.py
