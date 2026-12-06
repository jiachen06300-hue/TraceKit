#!/bin/zsh
# 始终进入真实项目目录，避免从 Finder 或其他目录启动时找错配置。
PROJECT_DIR="$(cd -P -- "$(dirname -- "$0")" && pwd)"
cd -- "$PROJECT_DIR" || exit 1
if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  echo "尚未准备 Python 环境，请阅读《学习入口.md》。"
  exit 1
fi
exec "$PROJECT_DIR/.venv/bin/python" -m agents.main "$@"
