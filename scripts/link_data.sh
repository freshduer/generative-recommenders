#!/bin/bash
# 将 ~/data 中已下载/预处理好的数据链接到仓库 tmp/ 目录，避免重复下载。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$HOME/data}"

cd "$REPO_ROOT"
mkdir -p tmp

link_dir() {
    local name="$1"
    local src="${DATA_ROOT}/${name}"
    local dst="tmp/${name}"
    if [[ ! -d "$src" ]]; then
        echo "[skip] ${src} 不存在"
        return 0
    fi
    rm -rf "$dst"
    ln -sfn "$src" "$dst"
    echo "[ok] ${dst} -> ${src}"
}

link_file() {
    local name="$1"
    local src="${DATA_ROOT}/${name}"
    local dst="tmp/${name}"
    if [[ ! -f "$src" ]]; then
        echo "[skip] ${src} 不存在"
        return 0
    fi
    rm -f "$dst"
    ln -sfn "$src" "$dst"
    echo "[ok] ${dst} -> ${src}"
}

# MovieLens 原始 + sasrec 格式数据
link_dir ml-1m
link_dir ml-20m

# 训练读取的 movies.csv 等
link_dir processed

# Amazon Books 原始评分（需 preprocess_public_data.py 生成 amzn_books/）
link_file ratings_Books.csv

echo ""
echo "数据链接完成。训练 ml-1m 需要:"
echo "  tmp/ml-1m/sasrec_format.csv"
echo "  tmp/processed/ml-1m/movies.csv"
for f in tmp/ml-1m/sasrec_format.csv tmp/processed/ml-1m/movies.csv; do
    if [[ -e "$f" ]]; then
        echo "  [ok] $f"
    else
        echo "  [MISSING] $f"
    fi
done
