#!/usr/bin/env bash
# 啟動 Jupyter Lab 來互動式學習本教程
#
# 用法：
#   ./launch_jupyter.sh

set -e

PYTHON=/usr/bin/python3.10

# 確保 ~/.local/bin 在 PATH，這樣 jupyter command 能找到
export PATH="$HOME/.local/bin:$PATH"

cd "$(dirname "$0")"

echo "啟動 Jupyter Lab ..."
echo "  Python: $PYTHON"
echo "  工作目錄: $(pwd)"
echo "  瀏覽器打開 notebooks/ 即可開始"
echo ""

exec "$PYTHON" -m jupyter lab \
    --no-browser \
    --ip=0.0.0.0 \
    --notebook-dir="$(pwd)"
