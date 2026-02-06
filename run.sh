#!/bin/bash

# ==================== 用户配置区域 ====================
# 1. 指定使用的显卡 ID (用逗号分隔)
export CUDA_VISIBLE_DEVICES=3,5

# 2. Google Drive 数据包配置
FILE_ID="1Txs91MsKttRpysJdsGgY6ZDyspO7Cd9_"
DATA_DIR="data"
SUB_DIRS=("sd" "gba" "gla" "ca")
ZIP_NAME="data.zip"
ZIP_PATH="$DATA_DIR/$ZIP_NAME"

# 3. Conda 环境配置
ENV_NAME="largest"
ENV_FILE="environment.yml"

# 4. 训练脚本配置（请根据实际情况修改）
TRAIN_SCRIPT="scripts/gpu_scheduler.py"  # 替换成你的训练脚本名称
TRAIN_ARGS=""            # 如果有额外参数,在这里添加

# 5. 核心防御：按下 Ctrl+C 时静默清理整个进程组，防止残留
trap "kill 0" SIGINT SIGTERM EXIT
# ====================================================

echo "------------------------------------------------"
echo "🌟 自动训练系统启动"
echo "显卡配置: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "------------------------------------------------"

# --- 第一阶段：数据校验、本地 ZIP 检查、下载与去层级解压 ---
MISSING=false
for d in "${SUB_DIRS[@]}"; do
    if [ ! -d "$DATA_DIR/$d" ]; then
        MISSING=true
        break
    fi
done

if [ "$MISSING" = true ]; then
    echo "📋 检测到子目录缺失，开始准备数据..."
    mkdir -p "$DATA_DIR"

    # 检查本地是否有压缩包
    if [ -f "$ZIP_PATH" ]; then
        echo "📦 发现本地已存在 $ZIP_NAME，跳过下载..."
    else
        echo "🌐 正在从 Google Drive 下载数据包..."
        wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id='$FILE_ID -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=$FILE_ID" -O "$ZIP_PATH" && rm -rf /tmp/cookies.txt
    fi

    # 执行解压逻辑
    if [ -f "$ZIP_PATH" ]; then
        echo "📂 正在执行去层级解压 (剥离外层目录)..."
        TEMP_EXTRACT_DIR="temp_data_$(date +%s)"
        mkdir -p "$TEMP_EXTRACT_DIR"
        
        unzip -q "$ZIP_PATH" -d "$TEMP_EXTRACT_DIR"
        
        # 寻找包含核心子文件夹的那一层目录
        REAL_CONTENT_DIR=$(find "$TEMP_EXTRACT_DIR" -type d -name "sd" | head -n 1 | xargs dirname)
        
        if [ -n "$REAL_CONTENT_DIR" ]; then
            mv "$REAL_CONTENT_DIR"/* "$DATA_DIR/"
            echo "✅ 数据解压成功，已直接提取至 $DATA_DIR/ 目录下。"
        else
            echo "❌ 错误: 压缩包内未找到预期的 sd 文件夹结构。"
            exit 1
        fi
        rm -rf "$TEMP_EXTRACT_DIR"
    else
        echo "❌ 错误: 未能获取到 $ZIP_NAME"
        exit 1
    fi
else
    echo "✅ 数据目录完整，无需处理。"
fi

# --- 第二阶段：环境激活与增量更新 ---
echo "------------------------------------------------"
echo "🔧 配置 Conda 环境"
echo "------------------------------------------------"

source $(conda info --base)/etc/profile.d/conda.sh

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "🔄 激活已有环境: $ENV_NAME"
    conda activate $ENV_NAME
    
    # 可选：更新环境依赖
    if [ -f "$ENV_FILE" ]; then
        echo "📦 检查环境依赖更新..."
        conda env update -f $ENV_FILE --prune
    fi
else
    echo "🛠️ 正在创建新环境: $ENV_NAME (这可能需要几分钟)..."
    if [ -f "$ENV_FILE" ]; then
        conda env create -f $ENV_FILE
    else
        echo "❌ 错误: 未找到环境配置文件 $ENV_FILE"
        exit 1
    fi
    conda activate $ENV_NAME
fi

echo "✅ 环境激活成功: $(which python)"

# --- 第三阶段：执行训练任务 ---
echo "------------------------------------------------"
echo "🚀 开始训练"
echo "------------------------------------------------"

if [ -f "$TRAIN_SCRIPT" ]; then
    python $TRAIN_SCRIPT $TRAIN_ARGS
else
    echo "❌ 错误: 未找到训练脚本 $TRAIN_SCRIPT"
    echo "请修改脚本顶部的 TRAIN_SCRIPT 变量指向正确的训练文件"
    exit 1
fi

echo "------------------------------------------------"
echo "✅ 训练完成"
echo "------------------------------------------------"