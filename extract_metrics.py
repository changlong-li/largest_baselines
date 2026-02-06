import re
import argparse
import os
import math
import numpy as np

STEPS = ['3', '6', '12', 'avg']
METRICS = ['mae', 'rmse', 'mape']


def analyze_adj_matrix(file_path):
    """
    分析邻接矩阵文件的数值范围和稀疏性
    
    Args:
        file_path: .npy 文件路径
    
    Returns:
        dict: 包含分析结果
    """
    data = np.load(file_path)
    
    total_elements = data.size
    nonzero = np.count_nonzero(data)
    zero_count = total_elements - nonzero
    
    # 统计不同范围的元素数量
    small_positive = np.sum((data > 0) & (data < 0.01))
    medium = np.sum((data >= 0.01) & (data < 0.1))
    large = np.sum(data >= 0.1)
    
    results = {
        'shape': data.shape,
        'dtype': str(data.dtype),
        'min': float(data.min()),
        'max': float(data.max()),
        'mean': float(data.mean()),
        'std': float(data.std()),
        'total_elements': total_elements,
        'nonzero_count': nonzero,
        'zero_count': zero_count,
        'sparsity': (1 - nonzero / total_elements) * 100,
        'density': (nonzero / total_elements) * 100,
        'value_distribution': {
            '(0, 0.01)': int(small_positive),
            '[0.01, 0.1)': int(medium),
            '[0.1, 1.0]': int(large)
        }
    }
    
    print("=" * 70)
    print(f"📊 邻接矩阵分析: {file_path}")
    print("=" * 70)
    print(f"Shape: {results['shape']}")
    print(f"Dtype: {results['dtype']}")
    print(f"数值范围: [{results['min']:.4f}, {results['max']:.4f}]")
    print(f"均值: {results['mean']:.4f}")
    print(f"标准差: {results['std']:.4f}")
    print(f"总元素数: {results['total_elements']:,}")
    print(f"非零元素数: {results['nonzero_count']:,}")
    print(f"零元素数: {results['zero_count']:,}")
    print(f"稀疏度: {results['sparsity']:.2f}%")
    print(f"密度: {results['density']:.2f}%")
    print("-" * 70)
    print("数值分布:")
    print(f"  (0, 0.01): {results['value_distribution']['(0, 0.01)']:,} ({results['value_distribution']['(0, 0.01)']/total_elements*100:.2f}%)")
    print(f"  [0.01, 0.1): {results['value_distribution']['[0.01, 0.1)']:,} ({results['value_distribution']['[0.01, 0.1)']/total_elements*100:.2f}%)")
    print(f"  [0.1, 1.0]: {results['value_distribution']['[0.1, 1.0]']:,} ({results['value_distribution']['[0.1, 1.0]']/total_elements*100:.2f}%)")
    print("=" * 70)
    
    return results


def analyze_all_adj_matrices(base_dir='data', output_file=None):
    """
    分析 base_dir 下所有 .npy 邻接矩阵文件
    
    Args:
        base_dir: 包含邻接矩阵的目录
        output_file: 输出文件路径（可选）
    """
    import glob
    
    npy_files = glob.glob(os.path.join(base_dir, '**', '*.npy'), recursive=True)
    
    if not npy_files:
        print(f"❌ 未找到 .npy 文件: {base_dir}")
        return
    
    print(f"\n✅ 找到 {len(npy_files)} 个 .npy 文件\n")
    
    all_results = {}
    for file_path in sorted(npy_files):
        rel_path = os.path.relpath(file_path, base_dir)
        print(f"\n{'='*70}")
        results = analyze_adj_matrix(file_path)
        all_results[rel_path] = results
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("邻接矩阵分析报告\n")
            f.write("=" * 70 + "\n\n")
            for rel_path, results in all_results.items():
                f.write(f"文件: {rel_path}\n")
                f.write("-" * 40 + "\n")
                f.write(f"Shape: {results['shape']}\n")
                f.write(f"数值范围: [{results['min']:.4f}, {results['max']:.4f}]\n")
                f.write(f"稀疏度: {results['sparsity']:.2f}%\n")
                f.write(f"非零元素: {results['nonzero_count']:,}\n")
                f.write("\n")
        print(f"\n✅ 分析结果已保存到: {output_file}")


def analyze_symmetry(file_path):
    """
    分析邻接矩阵的对称性
    
    Args:
        file_path: .npy 文件路径
    
    Returns:
        dict: 包含对称性分析结果
    """
    data = np.load(file_path)
    
    is_square = data.ndim == 2 and data.shape[0] == data.shape[1]
    
    results = {
        'is_square': is_square,
        'shape': data.shape
    }
    
    if not is_square:
        print("=" * 70)
        print(f"📊 对称性分析: {file_path}")
        print("=" * 70)
        print(f"矩阵不是方阵，无法判断对称性")
        print(f"Shape: {data.shape}")
        print("=" * 70)
        return results
    
    diff = data - data.T
    nonzero_diff = np.count_nonzero(diff)
    total_elements = data.size
    
    results['is_symmetric'] = nonzero_diff == 0
    results['asymmetric_count'] = nonzero_diff
    results['asymmetric_ratio'] = nonzero_diff / total_elements * 100
    results['max_diff'] = float(np.max(np.abs(diff)))
    results['mean_diff'] = float(np.mean(np.abs(diff)))
    
    symmetric_pairs = np.sum((data != 0) & (data.T != 0))
    results['symmetric_pairs'] = int(symmetric_pairs)
    
    print("=" * 70)
    print(f"📊 对称性分析: {file_path}")
    print("=" * 70)
    print(f"Shape: {results['shape']}")
    print(f"是否对称: {'是' if results['is_symmetric'] else '否'}")
    print(f"非对称元素数: {results['asymmetric_count']:,}")
    print(f"非对称比例: {results['asymmetric_ratio']:.4f}%")
    print(f"最大差异: {results['max_diff']:.6f}")
    print(f"平均差异: {results['mean_diff']:.6f}")
    print(f"对称元素对数: {results['symmetric_pairs']:,}")
    print("=" * 70)
    
    return results


def extract_metrics_from_log(log_file):
    """
    从日志文件中提取 Horizon 3, 6, 12 和 Average 的 MAE, RMSE, MAPE
    
    Args:
        log_file: 日志文件路径
    
    Returns:
        dict: 包含提取的 metrics
    """
    target_horizons = ['3', '6', '12']
    results = {
        'Horizon 3': {},
        'Horizon 6': {},
        'Horizon 12': {},
        'Average': {}
    }
    
    with open(log_file, 'r') as f:
        lines = f.readlines()
    
    # 查找 Horizon 3, 6, 12
    for line in lines:
        for horizon in target_horizons:
            pattern = f'Horizon {horizon}, Test MAE: ([\d.]+), Test RMSE: ([\d.]+), Test MAPE: ([\d.]+)'
            match = re.search(pattern, line)
            if match:
                results[f'Horizon {horizon}'] = {
                    'MAE': float(match.group(1)),
                    'RMSE': float(match.group(2)),
                    'MAPE': float(match.group(3))
                }
    
    # 查找 Average
    for line in lines:
        pattern = r'Average Test MAE: ([\d.]+), Test RMSE: ([\d.]+), Test MAPE: ([\d.]+)'
        match = re.search(pattern, line)
        if match:
            results['Average'] = {
                'MAE': float(match.group(1)),
                'RMSE': float(match.group(2)),
                'MAPE': float(match.group(3))
            }
    
    return results


def find_log_files_by_conditions(model_name, dataset_name, seed, base_dir='experiments'):
    """
    根据模型名称、数据集名称和 seed 查找所有匹配的日志文件
    
    Args:
        model_name: 模型名称 (如 'agcrn')
        dataset_name: 数据集名称 (如 'SD', 'GBA', 'GLA', 'CA')
        seed: seed 值 (如 '1', '42', '4096', 或 'all')
        base_dir: 基础目录
    
    Returns:
        list: 匹配的日志文件路径列表
    """
    import glob
    
    log_files = []
    
    if seed == 'all':
        pattern = os.path.join(base_dir, model_name, dataset_name, 'record_s*.log')
        log_files = sorted(glob.glob(pattern))
    else:
        pattern = os.path.join(base_dir, model_name, dataset_name, f'record_s{seed}.log')
        log_files = sorted(glob.glob(pattern))
    
    return log_files


def calculate_mean_metrics(all_results):
    """
    计算所有日志文件 metrics 的均值和标准差
    
    Args:
        all_results: dict，key 为日志文件路径，value 为提取的 metrics
    
    Returns:
        dict: 包含均值和标准差的 metrics
    """
    horizons_map = {
        'Horizon 3': '3',
        'Horizon 6': '6',
        'Horizon 12': '12',
        'Average': 'avg'
    }
    reverse_map = {v: k for k, v in horizons_map.items()}
    
    stats = {step: {metric: {'mean': 0.0, 'std': 0.0} for metric in METRICS} for step in STEPS}
    
    horizon_stats = {h: {m: [] for m in METRICS} for h in ['Horizon 3', 'Horizon 6', 'Horizon 12', 'Average']}
    
    for log_file, metrics in all_results.items():
        for horizon in ['Horizon 3', 'Horizon 6', 'Horizon 12', 'Average']:
            if metrics.get(horizon):
                horizon_stats[horizon]['mae'].append(metrics[horizon]['MAE'])
                horizon_stats[horizon]['rmse'].append(metrics[horizon]['RMSE'])
                horizon_stats[horizon]['mape'].append(metrics[horizon]['MAPE'])
    
    for horizon, values in horizon_stats.items():
        step = horizons_map[horizon]
        for metric in METRICS:
            if values[metric]:
                data = np.array(values[metric])
                stats[step][metric]['mean'] = float(np.mean(data))
                stats[step][metric]['std'] = float(np.std(data, ddof=0))
    
    return stats


def generate_latex_row(stats, model_name=None):
    """
    生成 LaTeX 格式表格行
    
    Args:
        stats: 包含均值和标准差的 metrics
        model_name: 模型名称（可选）
    
    Returns:
        str: LaTeX 格式的表格行
    """
    row = ""
    if model_name:
        row = "& " + model_name.upper()
    
    for step in STEPS:
        for metric in METRICS:
            mean = stats[step][metric]['mean']
            std = stats[step][metric]['std']
            if metric == 'mape':
                mean *= 100
                std *= 100
            row += f" & \\ms{{{mean:.2f}}}{{{std:.2f}}}"
    
    return row + " \\\\"


def generate_latex_table(all_model_stats, output_file=None):
    """
    生成完整的 LaTeX 表格
    
    Args:
        all_model_stats: dict，key 为模型名称，value 为该模型的 stats
        output_file: 输出文件路径（可选）
    
    Returns:
        str: LaTeX 表格代码
    """
    latex_lines = []
    
    latex_lines.append("\\begin{table*}[htbp]")
    latex_lines.append("\\centering")
    latex_lines.append("\\small")
    latex_lines.append("\\caption{Performance comparison on traffic speed prediction}")
    latex_lines.append("\\label{tab:performance_comparison}")
    latex_lines.append("\\begin{tabular}{l" + "c" * (len(STEPS) * len(METRICS)) + "}")
    latex_lines.append("\\hline")
    
    header1 = "\\multicolumn{1}{c}{Model}"
    header2 = "Model"
    for step in STEPS:
        for metric in METRICS:
            metric_upper = metric.upper()
            header1 += f" & \\multicolumn{{2}}{{c}}{{Horizon={step}}}"
            header2 += f" & \\multicolumn{{2}}{{c}}{{{metric_upper}}}"
    
    latex_lines.append(header1 + " \\\\")
    latex_lines.append(header2 + " \\\\")
    latex_lines.append("\\hline")
    
    for model_name, stats in all_model_stats.items():
        latex_lines.append(generate_latex_row(stats, model_name))
        latex_lines.append("\\hline")
    
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\end{table*}")
    
    latex_code = "\n".join(latex_lines)
    
    print("\n" + "=" * 80)
    print("📝 LaTeX 表格代码")
    print("=" * 80)
    print(latex_code)
    print("=" * 80)
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(latex_code)
        print(f"\n✅ LaTeX 代码已保存到: {output_file}")
    
    return latex_code


def extract_metrics_by_conditions(model_name, dataset_name, seed, base_dir='experiments'):
    """
    根据条件提取 metrics 并计算均值
    
    Args:
        model_name: 模型名称 (如 'agcrn')
        dataset_name: 数据集名称 (如 'SD', 'GBA', 'GLA', 'CA')
        seed: seed 值 (如 '1', '42', '4096', 或 'all')
        base_dir: 基础目录
    
    Returns:
        tuple: (stats, all_results)
    """
    log_files = find_log_files_by_conditions(model_name, dataset_name, seed, base_dir)
    
    if not log_files:
        print(f"❌ 未找到匹配的日志文件:")
        print(f"   模型: {model_name}")
        print(f"   数据集: {dataset_name}")
        print(f"   Seed: {seed}")
        print(f"   搜索路径: {os.path.join(base_dir, model_name, dataset_name, 'record_s*.log')}")
        return None, {}
    
    print(f"✅ 找到 {len(log_files)} 个匹配的日志文件:")
    for f in log_files:
        print(f"   📄 {f}")
    print()
    
    all_results = {}
    for log_file in log_files:
        all_results[log_file] = extract_metrics_from_log(log_file)
    
    stats = calculate_mean_metrics(all_results)
    
    print("=" * 70)
    print(f"📊 {model_name} + {dataset_name} + seed={seed} 的平均 metrics")
    print("=" * 70)
    print(f"{'Horizon':12s} {'MAE':>12s} {'RMSE':>12s} {'MAPE':>12s}")
    print("-" * 70)
    
    for step in STEPS:
        horizon_name = {'3': 'Horizon 3', '6': 'Horizon 6', '12': 'Horizon 12', 'avg': 'Average'}[step]
        print(f"{horizon_name:12s} {stats[step]['mae']['mean']:>12.4f} {stats[step]['rmse']['mean']:>12.4f} {stats[step]['mape']['mean']:>12.4f}")
    
    print("=" * 70)
    
    print("\n📝 LaTeX 表格行:")
    print(generate_latex_row(stats, model_name))
    
    return stats, all_results


def extract_all_logs_from_directory(directory, output_file=None):
    """
    从目录中的所有日志文件提取 metrics
    
    Args:
        directory: 包含日志文件的目录路径
        output_file: 输出文件路径（可选）
    """
    all_results = {}
    
    # 遍历目录中的所有 .log 文件
    for root, dirs, files in os.walk(directory):
        for file in sorted(files):
            if file.endswith('.log'):
                log_path = os.path.join(root, file)
                # 获取相对路径作为 key
                rel_path = os.path.relpath(log_path, directory)
                all_results[rel_path] = extract_metrics_from_log(log_path)
    
    # 打印结果
    print("=" * 80)
    print("提取的 Metrics 结果")
    print("=" * 80)
    
    for log_file, metrics in all_results.items():
        print(f"\n📁 {log_file}")
        print("-" * 40)
        
        for horizon, values in metrics.items():
            if values:  # 只打印有值的
                print(f"  {horizon:10s}: MAE={values['MAE']:.4f}, RMSE={values['RMSE']:.4f}, MAPE={values['MAPE']:.4f}")
            else:
                print(f"  {horizon:10s}: 未找到")
    
    # 如果指定了输出文件，保存到文件
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("提取的 Metrics 结果\n")
            f.write("=" * 80 + "\n")
            
            for log_file, metrics in all_results.items():
                f.write(f"\n📁 {log_file}\n")
                f.write("-" * 40 + "\n")
                
                for horizon, values in metrics.items():
                    if values:
                        f.write(f"  {horizon:10s}: MAE={values['MAE']:.4f}, RMSE={values['RMSE']:.4f}, MAPE={values['MAPE']:.4f}\n")
                    else:
                        f.write(f"  {horizon:10s}: 未找到\n")
        
        print(f"\n✅ 结果已保存到: {output_file}")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description='从日志文件中提取 Horizon 3, 6, 12 和 Average 的 metrics')
    parser.add_argument('--log_file', type=str, help='单个日志文件路径')
    parser.add_argument('--dir', type=str, help='包含日志文件的目录路径')
    parser.add_argument('--output', type=str, help='输出文件路径（可选）')
    parser.add_argument('--model', type=str, help='模型名称 (如 agcrn, dcrnn)')
    parser.add_argument('--dataset', type=str, help='数据集名称 (如 SD, GBA, GLA, CA)')
    parser.add_argument('--seed', type=str, default='all', help='seed 值 (如 1, 42, 4096, 或 all)')
    parser.add_argument('--latex', action='store_true', help='输出 LaTeX 表格格式')
    parser.add_argument('--latex_models', type=str, help='逗号分隔的模型名称列表 (如 agcrn,dcrnn,histgcn)，用于生成完整 LaTeX 表格')
    parser.add_argument('--latex_dataset', type=str, help='数据集名称，用于 --latex_models 生成完整表格')
    
    args = parser.parse_args()
    
    if args.latex_models and args.latex_dataset:
        all_model_stats = {}
        model_names = [m.strip() for m in args.latex_models.split(',')]
        for model_name in model_names:
            stats, _ = extract_metrics_by_conditions(model_name, args.latex_dataset, 'all')
            if stats:
                all_model_stats[model_name] = stats
        generate_latex_table(all_model_stats, args.output)
    
    elif args.model and args.dataset:
        stats, _ = extract_metrics_by_conditions(args.model, args.dataset, args.seed)
        if args.latex and stats:
            print("\n📝 LaTeX 表格行:")
            print(generate_latex_row(stats, args.model))
    
    elif args.log_file:
        results = extract_metrics_from_log(args.log_file)
        
        print("=" * 50)
        print(f"📁 {args.log_file}")
        print("=" * 50)
        
        for horizon, values in results.items():
            if values:
                print(f"{horizon:10s}: MAE={values['MAE']:.4f}, RMSE={values['RMSE']:.4f}, MAPE={values['MAPE']:.4f}")
            else:
                print(f"{horizon:10s}: 未找到")
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(f"📁 {args.log_file}\n")
                f.write("=" * 50 + "\n")
                for horizon, values in results.items():
                    if values:
                        f.write(f"{horizon:10s}: MAE={values['MAE']:.4f}, RMSE={values['RMSE']:.4f}, MAPE={values['MAPE']:.4f}\n")
            print(f"\n✅ 结果已保存到: {args.output}")
    
    elif args.dir:
        extract_all_logs_from_directory(args.dir, args.output)
    
    else:
        print("❌ 请指定 --log_file, --dir 或 (--model + --dataset) 参数")
        print("\n示例:")
        print("  # 提取单个文件")
        print("  python extract_metrics.py --log_file experiments/agcrn/SD/record_s1.log")
        print("  ")
        print("  # 提取目录中所有文件")
        print("  python extract_metrics.py --dir experiments/agcrn/SD/ --output metrics.txt")
        print("  ")
        print("  # 按条件提取并计算均值")
        print("  python extract_metrics.py --model agcrn --dataset SD --seed 1")
        print("  python extract_metrics.py --model agcrn --dataset SD --seed all")
        print("  python extract_metrics.py --model agcrn --dataset GLA --seed 42")
        print("  ")
        print("  # 输出 LaTeX 表格行")
        print("  python extract_metrics.py --model agcrn --dataset SD --latex")
        print("  ")
        print("  # 生成完整 LaTeX 表格（多模型）")
        print("  python extract_metrics.py --latex_models agcrn,dcrnn,histgcn --latex_dataset SD --output table.tex")


if __name__ == '__main__':
    main()
