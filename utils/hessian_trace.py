"""
Hessian Trace Calculation for Mixed Precision Allocation
Based on the paper: Optimal Brain Damage and related work on Hessian-aware quantization
"""

import torch
import torch.nn as nn
from tqdm import tqdm
import logging
from collections import defaultdict
import numpy as np


class HessianTraceCalculator:
    """
    计算每个模块的Hessian矩阵的平均迹（average trace）
    用于指导混合精度量化中的位宽分配
    
    基本原理：
    - Hessian矩阵的迹表示损失函数对参数变化的敏感度
    - 迹越大，说明该层对量化误差越敏感，应该分配更高的精度
    - 迹越小，说明该层对量化误差越不敏感，可以使用更低的精度
    """
    
    def __init__(self, model, dataloader, criterion, device='cuda'):
        """
        Args:
            model: 需要分析的模型
            dataloader: 用于计算Hessian的数据加载器（通常使用校准集）
            criterion: 损失函数
            device: 计算设备
        """
        self.model = model
        self.dataloader = dataloader
        self.criterion = criterion
        self.device = device
        self.module_traces = {}

    def _collect_target_weights(
        self,
        include_layernorm: bool = False,
        include_batchnorm: bool = False,
        include_embedding: bool = False,
        include_bias: bool = False,
    ):
        """收集需要计算二阶迹估计的参数。

        默认尽量贴合量化常见做法：只收集各模块的 weight（可选 bias），并且默认跳过
        LayerNorm/BatchNorm/Embedding 这类通常不做权重量化或对二阶估计性价比较低的参数。

        Returns:
            list[tuple[str, torch.nn.Parameter]]: [(module_name, param), ...]
        """

        skip_types = []
        if not include_layernorm:
            skip_types.append(nn.LayerNorm)
            skip_types.append(nn.GroupNorm)
        if not include_batchnorm:
            skip_types.append(nn.BatchNorm1d)
            skip_types.append(nn.BatchNorm2d)
            skip_types.append(nn.BatchNorm3d)
        if not include_embedding:
            skip_types.append(nn.Embedding)

        skip_types = tuple(skip_types) if len(skip_types) > 0 else tuple()

        targets = []
        for name, module in self.model.named_modules():
            if len(skip_types) > 0 and isinstance(module, skip_types):
                continue

            if hasattr(module, 'weight') and isinstance(getattr(module, 'weight'), torch.nn.Parameter):
                param = getattr(module, 'weight')
                if param is not None and param.requires_grad:
                    targets.append((name, param))

            if include_bias and hasattr(module, 'bias') and isinstance(getattr(module, 'bias'), torch.nn.Parameter):
                param = getattr(module, 'bias')
                if param is not None and param.requires_grad:
                    targets.append((f"{name}.bias", param))

        return targets
        
    def compute_hessian_trace(
        self,
        num_samples=None,
        hutchinson_samples: int = 1,
        distribution: str = 'rademacher',
        use_abs: bool = True,
        chunk_size: int = 32,
        include_layernorm: bool = False,
        include_batchnorm: bool = False,
        include_embedding: bool = False,
        include_bias: bool = False,
    ):
        """
        计算每个模块的Hessian迹

        使用 Hutchinson's trace estimator + 二阶 Hessian-Vector Product (HVP)：
        对每个参数张量 w，估计 trace(∂²L/∂w²) ≈ E_z[z^T H z]。
        注意：这里是真二阶（需要 create_graph=True + autograd.grad 的二阶调用）。
        
        Args:
            num_samples: 使用的样本数量，None表示使用所有数据
            
        Returns:
            dict: {module_name: average_trace}
        """
        self.model.eval()
        module_traces = defaultdict(list)
        
        logging.info("开始计算Hessian迹...")
        
        targets = self._collect_target_weights(
            include_layernorm=include_layernorm,
            include_batchnorm=include_batchnorm,
            include_embedding=include_embedding,
            include_bias=include_bias,
        )
        if len(targets) == 0:
            logging.warning("未找到任何可用于二阶迹估计的参数（weight/bias）")
            return {}

        logging.info(
            f"找到 {len(targets)} 个参数张量需要计算Hessian迹（hutchinson_samples={hutchinson_samples}, "
            f"distribution={distribution}, chunk_size={chunk_size}）"
        )
        
        sample_count = 0
        total_samples = num_samples if num_samples is not None else len(self.dataloader)
        
        with tqdm(total=total_samples, desc="计算Hessian迹") as pbar:
            for batch_idx, (inputs, targets) in enumerate(self.dataloader):
                if num_samples is not None and batch_idx >= num_samples:
                    break
                    
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # 前向传播
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                # 分块做二阶估计，避免一次性对所有参数 create_graph=True 导致显存压力过大
                param_items = list(self._collect_target_weights(
                    include_layernorm=include_layernorm,
                    include_batchnorm=include_batchnorm,
                    include_embedding=include_embedding,
                    include_bias=include_bias,
                ))

                if chunk_size is None or chunk_size <= 0:
                    chunks = [param_items]
                else:
                    chunks = [param_items[i:i + chunk_size] for i in range(0, len(param_items), chunk_size)]

                for chunk in chunks:
                    chunk_names = [n for n, _ in chunk]
                    chunk_params = [p for _, p in chunk]

                    grads = torch.autograd.grad(
                        loss,
                        chunk_params,
                        create_graph=True,
                        retain_graph=True,
                        allow_unused=True,
                    )

                    for _ in range(int(hutchinson_samples)):
                        vs = []
                        for g, p in zip(grads, chunk_params):
                            if g is None:
                                vs.append(None)
                                continue

                            if distribution.lower() == 'rademacher':
                                v = torch.randint_like(g, high=2, dtype=g.dtype) * 2.0 - 1.0
                            elif distribution.lower() in ('gaussian', 'normal'):
                                v = torch.randn_like(g)
                            else:
                                raise ValueError(
                                    f"Unknown distribution: {distribution}. Use 'rademacher' or 'gaussian'."
                                )
                            vs.append(v)

                        dot = None
                        for g, v in zip(grads, vs):
                            if g is None or v is None:
                                continue
                            term = (g * v).sum()
                            dot = term if dot is None else (dot + term)

                        if dot is None:
                            continue

                        hvps = torch.autograd.grad(
                            dot,
                            chunk_params,
                            retain_graph=True,
                            allow_unused=True,
                        )

                        for name, v, hvp in zip(chunk_names, vs, hvps):
                            if v is None or hvp is None:
                                continue
                            val = (hvp * v).sum().detach().float().item()
                            module_traces[name].append(abs(val) if use_abs else val)
                
                sample_count += 1
                pbar.update(1)
        
        # 计算每个模块的平均迹
        self.module_traces = {}
        for name, traces in module_traces.items():
            if len(traces) > 0:
                avg_trace = np.mean(traces)
                self.module_traces[name] = avg_trace
        
        logging.info(f"完成Hessian迹计算，共处理 {sample_count} 个批次")
        return self.module_traces
    
    def compute_sensitivity_score(self):
        """
        基于Fisher信息矩阵计算敏感度分数（更高效的替代方法）
        
        Returns:
            dict: {module_name: sensitivity_score}
        """
        self.model.eval()
        module_scores = defaultdict(list)
        
        logging.info("使用Fisher信息矩阵计算敏感度...")
        
        with tqdm(total=len(self.dataloader), desc="计算敏感度分数") as pbar:
            for inputs, targets in self.dataloader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # 前向传播
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                # 反向传播
                self.model.zero_grad()
                loss.backward()
                
                # 收集每个模块的梯度信息
                for name, module in self.model.named_modules():
                    if hasattr(module, 'weight') and module.weight.grad is not None:
                        # Fisher信息 ≈ E[g^2]
                        grad_norm = torch.norm(module.weight.grad).item()
                        module_scores[name].append(grad_norm)
                
                pbar.update(1)
        
        # 计算平均敏感度
        sensitivity_scores = {}
        for name, scores in module_scores.items():
            if len(scores) > 0:
                sensitivity_scores[name] = np.mean(scores)
        
        return sensitivity_scores
    
    def rank_modules_by_sensitivity(self, scores=None):
        """
        根据敏感度对模块进行排序
        
        Args:
            scores: 敏感度分数字典，如果为None则使用module_traces
            
        Returns:
            list: [(module_name, score), ...] 按分数降序排列
        """
        if scores is None:
            scores = self.module_traces
        
        if not scores:
            logging.warning("没有可用的敏感度分数")
            return []
        
        # 按分数降序排序
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        # 打印排序结果
        logging.info("\n" + "="*80)
        logging.info("模块敏感度排序（从高到低）:")
        logging.info("="*80)
        for idx, (name, score) in enumerate(ranked[:20]):  # 只显示前20个
            logging.info(f"{idx+1:3d}. {name:50s} | 分数: {score:.6f}")
        logging.info("="*80 + "\n")
        
        return ranked
    
    def allocate_mixed_precision(self, available_bits=[3, 4, 5, 6, 8], 
                                  target_avg_bits=4.5,
                                  scores=None):
        """
        基于敏感度分数自动分配混合精度
        
        Args:
            available_bits: 可用的位宽列表
            target_avg_bits: 目标平均位宽
            scores: 敏感度分数，如果为None则使用module_traces
            
        Returns:
            dict: {module_name: {'w_bit': X, 'a_bit': X}}
        """
        if scores is None:
            scores = self.module_traces
        
        if not scores:
            logging.error("没有可用的敏感度分数，无法分配精度")
            return {}
        
        # 对模块按敏感度排序
        ranked_modules = self.rank_modules_by_sensitivity(scores)
        
        # 初始化所有模块为最低位宽
        bit_allocation = {}
        for name, _ in ranked_modules:
            bit_allocation[name] = available_bits[0]
        
        # 计算需要多少个模块使用高位宽
        total_modules = len(ranked_modules)
        
        # 使用贪心算法：优先给敏感度高的模块分配高位宽
        # 目标是使平均位宽接近target_avg_bits
        
        current_avg = available_bits[0]
        
        for bit in sorted(available_bits, reverse=True):
            if current_avg >= target_avg_bits:
                break
            
            # 计算需要多少模块升级到这个位宽
            needed_increase = target_avg_bits - current_avg
            
            for name, score in ranked_modules:
                if bit_allocation[name] < bit:
                    bit_allocation[name] = bit
                    # 重新计算平均位宽
                    current_avg = sum(bit_allocation.values()) / len(bit_allocation)
                    
                    if current_avg >= target_avg_bits:
                        break
        
        # 转换为配置格式
        config = {}
        for name, w_bit in bit_allocation.items():
            # 简化：权重和激活使用相同位宽
            config[name] = {'w_bit': w_bit, 'a_bit': w_bit}
        
        # 打印分配结果统计
        logging.info("\n" + "="*80)
        logging.info("混合精度分配统计:")
        logging.info("="*80)
        bit_counts = defaultdict(int)
        for bits in bit_allocation.values():
            bit_counts[bits] += 1
        
        for bit in sorted(bit_counts.keys(), reverse=True):
            count = bit_counts[bit]
            percentage = count / total_modules * 100
            logging.info(f"{bit}-bit: {count:3d} 个模块 ({percentage:.1f}%)")
        
        actual_avg = sum(bit_allocation.values()) / len(bit_allocation)
        logging.info(f"\n实际平均位宽: {actual_avg:.2f} bits")
        logging.info(f"目标平均位宽: {target_avg_bits:.2f} bits")
        logging.info("="*80 + "\n")
        
        return config
