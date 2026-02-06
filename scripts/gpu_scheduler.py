import subprocess
import os
import time
from queue import Queue
from threading import Thread

# ==================== 核心修改区域 ====================
# 1. 尝试从环境变量获取 GPU 列表
cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")

if cuda_env:
    # 如果环境变量存在 (例如 "1,2,5")，将其转换为列表 [1, 2, 5]
    # strip() 去除可能存在的空格
    AVAILABLE_GPUS = [int(x.strip()) for x in cuda_env.split(',')]
else:
    # 如果没设置，默认使用 GPU 0 (兜底策略)
    print("⚠️ 警告: 未检测到 CUDA_VISIBLE_DEVICES，默认使用 GPU 0")
    AVAILABLE_GPUS = [0]

print(f"✅ 检测到可用 GPU 列表: {AVAILABLE_GPUS}")
# ====================================================

# 2. 定义要运行的脚本列表 (保持不变)
SCRIPTS = [f"scripts/train{i}.sh" for i in range(1, 7)] 

# ... (以下代码完全不用动，直接复制之前的即可) ...
# 初始化队列
gpu_queue = Queue()
for gpu in AVAILABLE_GPUS:
    gpu_queue.put(gpu)

def run_task(script_name):
    gpu_id = gpu_queue.get()
    print(f"🟢 [启动] {script_name} ---> 分配 GPU {gpu_id}")
    start_time = time.time()
    try:
        # 这里最关键：我们需要覆盖当前的环境变量，指定唯一的 GPU
        current_env = os.environ.copy()
        current_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        
        subprocess.run(["bash", script_name], env=current_env, check=True)
    except Exception as e:
        print(f"❌ [错误] {script_name}: {e}")
    finally:
        duration = time.time() - start_time
        print(f"✅ [完成] {script_name} (耗时 {duration:.1f}s) ---> 释放 GPU {gpu_id}")
        gpu_queue.put(gpu_id)
        gpu_queue.task_done()

def main():
    threads = []
    for script in SCRIPTS:
        t = Thread(target=run_task, args=(script,))
        t.start()
        threads.append(t)
        time.sleep(0.5)
    for t in threads:
        t.join()
    print("🏁 所有任务完成！")

if __name__ == "__main__":
    main()