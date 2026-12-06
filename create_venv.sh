#!/bin/sh
set -e

# スクリプトがあるディレクトリをプロジェクトルートとする
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
PROJECT_DIR="$(pwd)"
PROJECT_NAME="$(basename "$PROJECT_DIR")"

VENV_DIR="$PROJECT_DIR/.venv"
PYTHON_BIN="$VENV_DIR/bin/python"
VSCODE_DIR="$PROJECT_DIR/.vscode"
SETTINGS_FILE="$VSCODE_DIR/settings.json"

if [ ! -f "pyproject.toml" ]; then
    echo "エラー: pyproject.toml が見つかりません。プロジェクトルートで実行してください。"
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "エラー: uv が見つかりません。https://docs.astral.sh/uv/ を参照してインストールしてください。"
    exit 1
fi

echo "==============================================="
echo ">>> プロジェクト名: $PROJECT_NAME"
echo ">>> 仮想環境: $VENV_DIR"
echo ">>> Python: 3.13（pyproject.toml の requires-python）"
echo "==============================================="

echo ">>> [1/4] uv python install 3.13 ..."
uv python install 3.13

echo ">>> [2/4] uv lock ..."
uv lock

echo ">>> [3/4] uv sync ..."
uv sync

echo ">>> [4/4] VS Code / Cursor 設定を書き込み..."
mkdir -p "$VSCODE_DIR"
cat > "$SETTINGS_FILE" <<EOF
{
  "python.defaultInterpreterPath": "$PYTHON_BIN",
  "python.terminal.activateEnvironment": true
}
EOF

echo "完了: $PYTHON_BIN"
"$PYTHON_BIN" -c "import sys; print(sys.version)"
