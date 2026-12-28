#!/usr/bin/env bash
# 一键提交并推送本地更改到 GitHub
# 用法:
#   ./scripts/publish.sh                 # 使用默认时间戳提交说明
#   ./scripts/publish.sh "补充新模型实测"  # 自定义提交说明
set -euo pipefail

cd /home/felix/radiance

if [[ -z "$(git status --porcelain)" ]]; then
  echo "没有检测到任何文件变更，无需推送。"
  exit 0
fi

MSG="${1:-Update benchmarks and config ($(date '+%Y-%m-%d %H:%M'))}"

echo "=== 本次将推送的变更 ==="
git status -s
echo "========================"

git add .
git commit -m "$MSG"
git push

echo "推送完成: https://github.com/Felix-fighting/radiance-local-ai"
