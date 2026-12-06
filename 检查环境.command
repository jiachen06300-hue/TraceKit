#!/bin/zsh
PROJECT_DIR="$(cd -P -- "$(dirname -- "$0")" && pwd)"
cd -- "$PROJECT_DIR" || exit 1
"$PROJECT_DIR/.venv/bin/python" - <<'PYTHON'
import sys, platform, pathlib, importlib
print("项目目录：", pathlib.Path.cwd())
print("Python：", sys.version.split()[0], platform.machine())
print("解释器：", sys.executable)
for name in ("anthropic", "openai", "dotenv", "rich", "tqdm", "agents.main"):
    importlib.import_module(name)
    print("导入成功：", name)
print("环境检查通过；此检查不调用模型接口。")
PYTHON
result=$?
if [[ -t 0 ]]; then read "reply?按回车关闭窗口…"; fi
exit $result
