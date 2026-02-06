#!/bin/bash

# 1. 核心防御：按下 Ctrl+C 时连根拔起，不留残留
trap '[ "$?" -eq 0 ] || echo "正在清理后台任务并退出..."; kill 0' SIGINT SIGTERM EXIT

export CUDA_VISIBLE_DEVICES=3,5

# 2. 环境检查与激活 (你之前的逻辑)
ENV_NAME="largest"
ENV_FILE="environment.yml"

source $(conda info --base)/etc/profile.d/conda.sh
if conda env list | grep -q "^${ENV_NAME} "; then
    conda activate $ENV_NAME
else
    conda env create -f $ENV_FILE
    conda activate $ENV_NAME
fi

# 3. 同步 pip 依赖 (修正后的逻辑)
echo "正在同步 pip 依赖..."
sed -n '/- pip:/,$p' "$ENV_FILE" | grep '^[[:space:]]*- ' | sed 's/^[[:space:]]*- //' | grep -v "pip:" | pip install -r /dev/stdin

# 4. 启动调度
echo "正在启动调度器，使用显卡: $CUDA_VISIBLE_DEVICES"
python scripts/gpu_scheduler.py