# 基于Hessian迹的混合精度量化

本项目实现了基于Hessian矩阵迹（trace）的自适应混合精度量化方法。通过计算每个模块的Hessian迹来评估其对量化误差的敏感度，并据此自动分配合适的量化位宽。

## 核心思想

- **Hessian迹表示敏感度**：Hessian矩阵的迹（对角元素之和）反映了损失函数对参数变化的敏感程度
- **敏感层用高精度**：Hessian迹大的层对量化误差敏感，分配更高的位宽
- **不敏感层用低精度**：Hessian迹小的层对量化误差不敏感，可以使用更低的位宽
- **自动优化分配**：在满足目标平均位宽的约束下，自动找到最优的精度分配方案

## 新增文件

### 1. `utils/hessian_trace.py`
Hessian迹计算工具类，包含：
- `HessianTraceCalculator`: 主计算类
- `compute_hessian_trace()`: 使用Hutchinson估计器计算Hessian迹
- `compute_sensitivity_score()`: 使用Fisher信息矩阵计算敏感度（更高效）
- `rank_modules_by_sensitivity()`: 按敏感度对模块排序
- `allocate_mixed_precision()`: 基于敏感度自动分配混合精度

### 2. `configs/hessian_mixed_precision.py`
基于Hessian的混合精度配置文件，包含：
- 标准量化配置参数
- Hessian计算相关参数
- 混合精度分配参数
- 层类型约束和固定精度层配置

### 3. `test_hessian_mixed_precision.py`
完整的测试脚本，演示如何使用Hessian方法进行混合精度量化

## 使用方法

### 基础使用

```bash
# 使用Fisher信息矩阵方法（推荐，速度快）
python test_hessian_mixed_precision.py \
    --model deit_small \
    --config ./configs/hessian_mixed_precision.py \
    --hessian-method fisher \
    --target-avg-bits 4.5 \
    --available-bits 3 4 5 6 8

# 使用Hutchinson迹估计方法（更精确但较慢）
python test_hessian_mixed_precision.py \
    --model deit_small \
    --config ./configs/hessian_mixed_precision.py \
    --hessian-method hutchinson \
    --target-avg-bits 4.5 \
    --hessian-samples 64
```

### 参数说明

- `--model`: 模型名称（deit_small, vit_base等）
- `--hessian-method`: 计算方法
  - `fisher`: Fisher信息矩阵方法，速度快，推荐用于快速实验
  - `hutchinson`: Hutchinson迹估计，更精确但计算量大
- `--target-avg-bits`: 目标平均位宽（如4.5表示平均4.5bit）
- `--available-bits`: 可用的位宽选项（如3 4 5 6 8）
- `--hessian-samples`: 用于计算Hessian的样本数量
- `--skip-hessian`: 跳过Hessian计算，使用配置文件中的预定义精度

### 集成到现有流程

如果要将Hessian分配集成到现有的量化流程（如`ttt.py`），可以：

```python
from utils.hessian_trace import HessianTraceCalculator

# 在校准之前计算Hessian并分配精度
if cfg.use_hessian_allocation:
    calib_loader = g.calib_loader(num=cfg.hessian_calib_samples, 
                                   batch_size=cfg.calib_batch_size, 
                                   seed=args.seed)
    
    hessian_calc = HessianTraceCalculator(model, calib_loader, criterion, device)
    sensitivity_scores = hessian_calc.compute_sensitivity_score()
    hessian_config = hessian_calc.allocate_mixed_precision(
        available_bits=cfg.available_bits,
        target_avg_bits=cfg.target_avg_bits,
        scores=sensitivity_scores
    )
    cfg.apply_hessian_allocation(hessian_config)

# 然后继续正常的量化流程
model = wrap_modules_in_net(model, cfg, reparam=True)
# ... 后续的校准和优化步骤
```

## 输出结果

运行后会在 `checkpoints/mixed_precision/` 目录下生成：

1. **bit_allocation.txt**: 详细的位宽分配方案
   - 列出每个模块的权重和激活位宽
   - 按模块名称排序，便于查看

2. **summary.txt**: 量化结果摘要
   - 模型信息和配置参数
   - 实际平均位宽统计
   - 量化后的性能指标（准确率、损失等）

3. **hessian_allocation.log**: 完整的运行日志
   - Hessian计算过程
   - 模块敏感度排序
   - 精度分配过程
   - 性能评估结果

## 算法原理

### Fisher信息矩阵方法（推荐）

Fisher信息矩阵是Hessian矩阵的一个近似：

$$F = \mathbb{E}[\\nabla_\\theta \log p(y|x, \\theta) \\nabla_\\theta \log p(y|x, \\theta)^T]$$

敏感度分数计算为：
$$s_i = \\mathbb{E}[\\|\\nabla_\\theta L(x_i, y_i)\\|_2]$$

优点：
- 只需要一阶梯度，计算效率高
- 与Hessian迹高度相关
- 适合大规模模型

### Hutchinson迹估计方法

使用随机投影估计Hessian的迹：

$$\\text{tr}(H) \\approx \\frac{1}{m} \\sum_{i=1}^m v_i^T H v_i$$

其中 $v_i$ 是随机Rademacher向量（元素为±1）。

优点：
- 理论上更精确
- 可以直接估计二阶信息

缺点：
- 需要计算Hessian-向量乘积
- 计算成本较高

## 配置选项

在 `configs/hessian_mixed_precision.py` 中可以配置：

```python
# Hessian计算设置
self.hessian_calib_samples = 32      # 用于计算的样本数
self.hessian_method = 'fisher'       # 计算方法

# 混合精度分配设置
self.available_bits = [3, 4, 5, 6, 8]  # 可用位宽
self.target_avg_bits = 4.5              # 目标平均位宽

# 特殊层固定精度（不参与自动分配）
self.fixed_precision_layers = {
    'patch_embed.proj': {'w_bit': 8, 'a_bit': 8},
    'head': {'w_bit': 8, 'a_bit': 8},
}

# 层类型约束
self.layer_constraints = {
    'qkv': {'min_bit': 4, 'max_bit': 8},
    'fc1': {'min_bit': 3, 'max_bit': 6},
    # ...
}
```

## 实验建议

1. **快速测试**：先用Fisher方法和少量样本（32）快速测试
2. **精细调优**：如需更精确的分配，使用更多样本（64-128）
3. **目标位宽**：根据硬件约束和精度需求调整target_avg_bits
4. **位宽选项**：可以自定义available_bits来适应特定硬件

## 相关工作

- HAWQ: Hessian Aware Quantization
- Optimal Brain Damage/Surgeon
- Fisher Information based pruning and quantization
