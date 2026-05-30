"""
一个简单的示例脚本，展示如何快速使用Hessian混合精度分配
适合快速实验和理解工作流程
"""

import torch
from torch import nn
import timm

# 假设已经有了这些模块
from utils.hessian_trace import HessianTraceCalculator
import utils.datasets as mydatasets


def simple_hessian_example():
    """简单示例：只计算Hessian并分配精度，不进行实际量化"""
    
    print("="*80)
    print("Hessian混合精度分配 - 简单示例")
    print("="*80)
    
    # 1. 加载模型
    print("\n步骤1: 加载模型...")
    model = timm.create_model('deit_small_patch16_224', pretrained=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    print("✓ 模型加载完成")
    
    # 2. 准备数据
    print("\n步骤2: 准备数据...")
    data_path = "C:\\Users\\ChenZixuan\\Desktop\\timmvit"  # 修改为你的数据路径
    g = mydatasets.ViTImageNetLoaderGenerator(
        data_path, batch_size=32, num_workers=4, 
        kwargs={"model": model}
    )
    calib_loader = g.calib_loader(num=32, batch_size=16, seed=42)
    print("✓ 数据准备完成")
    
    # 3. 计算Hessian敏感度
    print("\n步骤3: 计算模块敏感度...")
    criterion = nn.CrossEntropyLoss()
    hessian_calc = HessianTraceCalculator(
        model=model,
        dataloader=calib_loader,
        criterion=criterion,
        device=device
    )
    
    # 使用Fisher信息矩阵方法（更快）
    print("使用Fisher信息矩阵方法...")
    sensitivity_scores = hessian_calc.compute_sensitivity_score()
    print(f"✓ 完成计算，共 {len(sensitivity_scores)} 个模块")
    
    # 4. 查看敏感度排序
    print("\n步骤4: 模块敏感度排序...")
    ranked = hessian_calc.rank_modules_by_sensitivity(sensitivity_scores)
    
    print("\n最敏感的前10个模块（应该分配高精度）:")
    for idx, (name, score) in enumerate(ranked[:10], 1):
        print(f"  {idx:2d}. {name:45s} 分数: {score:.6f}")
    
    print("\n最不敏感的后10个模块（可以使用低精度）:")
    for idx, (name, score) in enumerate(ranked[-10:], 1):
        print(f"  {idx:2d}. {name:45s} 分数: {score:.6f}")
    
    # 5. 自动分配混合精度
    print("\n步骤5: 自动分配混合精度...")
    bit_allocation = hessian_calc.allocate_mixed_precision(
        available_bits=[3, 4, 5, 6, 8],
        target_avg_bits=4.5,
        scores=sensitivity_scores
    )
    
    # 6. 查看分配结果示例
    print("\n步骤6: 查看部分分配结果...")
    print("\n示例分配（前15个模块）:")
    for idx, (name, bits) in enumerate(list(bit_allocation.items())[:15], 1):
        print(f"  {idx:2d}. {name:45s} -> W:{bits['w_bit']}-bit, A:{bits['a_bit']}-bit")
    
    # 7. 统计信息
    print("\n步骤7: 统计信息...")
    from collections import Counter
    w_bits = [bits['w_bit'] for bits in bit_allocation.values()]
    bit_counts = Counter(w_bits)
    
    print("\n位宽分布:")
    for bit in sorted(bit_counts.keys(), reverse=True):
        count = bit_counts[bit]
        percentage = count / len(w_bits) * 100
        print(f"  {bit}-bit: {count:3d} 个模块 ({percentage:.1f}%)")
    
    avg_bits = sum(w_bits) / len(w_bits)
    print(f"\n实际平均位宽: {avg_bits:.2f} bits")
    print(f"目标平均位宽: 4.50 bits")
    
    print("\n" + "="*80)
    print("示例完成！")
    print("="*80)
    
    return bit_allocation


def compare_methods():
    """比较不同Hessian计算方法"""
    
    print("="*80)
    print("比较Fisher vs Hutchinson方法")
    print("="*80)
    
    # 加载模型和数据（简化版）
    model = timm.create_model('deit_tiny_patch16_224', pretrained=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    data_path = "C:\\Users\\ChenZixuan\\Desktop\\timmvit"
    g = mydatasets.ViTImageNetLoaderGenerator(
        data_path, batch_size=32, num_workers=4, 
        kwargs={"model": model}
    )
    calib_loader = g.calib_loader(num=16, batch_size=8, seed=42)
    criterion = nn.CrossEntropyLoss()
    
    hessian_calc = HessianTraceCalculator(model, calib_loader, criterion, device)
    
    # 方法1: Fisher
    import time
    print("\n方法1: Fisher信息矩阵")
    start = time.time()
    fisher_scores = hessian_calc.compute_sensitivity_score()
    fisher_time = time.time() - start
    print(f"计算时间: {fisher_time:.2f} 秒")
    
    # 方法2: Hutchinson
    print("\n方法2: Hutchinson迹估计")
    start = time.time()
    hutch_scores = hessian_calc.compute_hessian_trace(num_samples=16)
    hutch_time = time.time() - start
    print(f"计算时间: {hutch_time:.2f} 秒")
    
    print(f"\n速度对比: Fisher比Hutchinson快 {hutch_time/fisher_time:.1f}x")
    
    # 比较排序结果
    fisher_ranked = sorted(fisher_scores.items(), key=lambda x: x[1], reverse=True)
    hutch_ranked = sorted(hutch_scores.items(), key=lambda x: x[1], reverse=True)
    
    print("\n排序一致性检查（前10个模块）:")
    fisher_top10 = [name for name, _ in fisher_ranked[:10]]
    hutch_top10 = [name for name, _ in hutch_ranked[:10]]
    
    overlap = len(set(fisher_top10) & set(hutch_top10))
    print(f"Top-10重叠数: {overlap}/10")
    
    print("\n结论: Fisher方法速度更快，在大多数情况下足够准确")


if __name__ == "__main__":
    # 运行简单示例
    print("运行简单示例...")
    bit_allocation = simple_hessian_example()
    
    print("\n\n")
    
    # 可选：比较不同方法（如果时间充足）
    # compare_methods()
    
    print("\n提示:")
    print("- 要进行完整的量化训练，请使用 test_hessian_mixed_precision.py")
    print("- 要集成到现有流程，请参考 HESSIAN_README.md")
