"""
多目标混合精度搜索优化器

基于 NSGA-II (Non-dominated Sorting Genetic Algorithm II) 实现
对模型各层的 bit-width 分配进行多目标优化。

两个优化目标:
  1. 最大化精度 (最小化 calibration loss)
  2. 最小化模型大小 (最小化总 bit 数)

搜索空间:
  每层的两个量化矩阵可从 {2, 4, 6, 8} 中独立选择
  
使用方法:
  optimizer = MixedPrecisionOptimizer(
      model_template, cfg, calib_loader, val_loader,
      population_size=40, generations=20
  )
  pareto_front = optimizer.optimize()
"""

import copy
import math
import random
import logging
from typing import List, Tuple, Dict, Optional, Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import numpy as np

from configs.mixed_precision import PrecisionConfig, VALID_BITS
from utils.wrap_net import wrap_modules_in_net, wrap_reparamed_modules_in_net
from utils.calibrator import QuantCalibrator


# 可选的 bit-width 列表
BIT_CHOICES = [2, 4, 6, 8]


@dataclass
class Individual:
    """种群中的一个个体 = 一种精度分配方案 + 其评估结果"""
    config: PrecisionConfig
    objectives: List[float] = field(default_factory=list)  # [neg_accuracy, model_size_bits]
    rank: int = 0
    crowding_distance: float = 0.0
    
    def __hash__(self):
        return id(self)


class MixedPrecisionOptimizer:
    """
    基于 NSGA-II 的混合精度搜索优化器
    
    对 ViT 模型的每一层独立搜索最优 bit-width 组合。
    
    Args:
        model_template: 原始 FP32 模型（用于复制权重）
        cfg: 全局配置对象
        calib_loader: 校准集 dataloader
        val_loader: 验证集 dataloader（可选，用于精确评估）
        population_size: 种群大小
        generations: 进化代数
        crossover_prob: 交叉概率
        mutation_prob: 每层变异概率
        device: 计算设备
    """
    
    def __init__(self,
                 model_template: nn.Module,
                 cfg,
                 calib_loader,
                 val_loader=None,
                 population_size: int = 40,
                 generations: int = 20,
                 crossover_prob: float = 0.9,
                 mutation_prob: float = 0.1,
                 device: str = 'cuda'):
        
        self.model_template = model_template
        self.cfg = cfg
        self.calib_loader = calib_loader
        self.val_loader = val_loader
        self.population_size = population_size
        self.generations = generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.device = device
        
        # 收集所有量化层的信息
        self.quant_layers: List[Tuple[str, str]] = []  # [(name, type), ...]
        self._collect_quant_layers()
        
        # 统计信息
        self.eval_count = 0
        self.pareto_front: List[Individual] = []
        
        logging.info(f"MixedPrecisionOptimizer: found {len(self.quant_layers)} quantizable layers")
        
    def _collect_quant_layers(self):
        """扫描模型，收集所有将被量化的层"""
        # 第一遍: 插入 MatMul 占位符（与 wrap_modules_in_net 一致）
        from timm.models.vision_transformer import Attention
        from timm.models.swin_transformer import WindowAttention
        
        for name, module in self.model_template.named_modules():
            if isinstance(module, Attention) or isinstance(module, WindowAttention):
                # matmul1 和 matmul2 在 wrap 时创建
                self.quant_layers.append((f"{name}.matmul1", "matmul1"))
                self.quant_layers.append((f"{name}.matmul2", "matmul2"))
            elif isinstance(module, nn.Conv2d):
                self.quant_layers.append((name, "conv"))
            elif isinstance(module, nn.Linear):
                self.quant_layers.append((name, "linear"))
    
    def _random_config(self) -> PrecisionConfig:
        """生成一个随机的精度配置"""
        config = PrecisionConfig.from_uniform(
            w_bit=self.cfg.w_bit,
            a_bit=self.cfg.a_bit,
            s_bit=self.cfg.s_bit,
        )
        
        for name, layer_type in self.quant_layers:
            first_bit = random.choice(BIT_CHOICES)
            second_bit = random.choice(BIT_CHOICES)
            config.set_layer_bits(name, layer_type, first_bit, second_bit)
        
        return config
    
    def _evaluate_config(self, config: PrecisionConfig, 
                         quick: bool = True) -> Tuple[float, float]:
        """
        评估一个精度配置
        
        Args:
            config: 精度配置
            quick: 如果 True，仅做快速校准评估；否则做完整评估
            
        Returns:
            (neg_loss, model_size_bits): 负的损失值（越大越好）和模型大小
        """
        self.eval_count += 1
        
        # 复制原始模型
        model = copy.deepcopy(self.model_template)
        model.to(self.device)
        model.eval()
        
        # 包装量化模块
        model = wrap_modules_in_net(model, self.cfg, reparam=True, precision_config=config)
        model.to(self.device)
        model.eval()
        
        # 校准
        try:
            quant_calibrator = QuantCalibrator(model, self.calib_loader)
            quant_calibrator.batching_quant_calib()
            model = wrap_reparamed_modules_in_net(model)
            model.to(self.device)
            model.eval()
        except Exception as e:
            logging.warning(f"Calibration failed for config: {e}")
            return float('-inf'), float('inf')
        
        # 计算模型大小（权重总 bit 数）
        model_size = config.compute_weight_bits(model)
        
        # 在 calibration set 上评估 loss（作为精度的代理指标）
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        total_count = 0
        
        with torch.no_grad():
            for inp, target in self.calib_loader:
                inp = inp.to(self.device)
                target = target.to(self.device)
                output = model(inp)
                loss = criterion(output, target)
                total_loss += loss.item() * inp.size(0)
                total_count += inp.size(0)
        
        avg_loss = total_loss / total_count if total_count > 0 else float('inf')
        
        # 清理 GPU 内存
        del model
        torch.cuda.empty_cache()
        
        # 返回 (负的 loss, 模型大小)
        # NSGA-II 默认最小化，所以用 -loss 表示最大化精度
        return -avg_loss, model_size
    
    def _initialize_population(self) -> List[Individual]:
        """初始化种群"""
        population = []
        
        # 添加均匀精度 baseline
        for bits in [8, 6, 4]:
            config = PrecisionConfig.from_uniform(
                w_bit=bits, a_bit=bits, s_bit=bits
            )
            individual = Individual(config=config)
            population.append(individual)
        
        # 随机生成其余个体
        while len(population) < self.population_size:
            config = self._random_config()
            individual = Individual(config=config)
            population.append(individual)
        
        return population
    
    # ---- NSGA-II 核心算法 ----
    
    def _fast_non_dominated_sort(self, population: List[Individual]) -> List[List[Individual]]:
        """
        快速非支配排序
        返回: [[rank0], [rank1], ...]
        """
        fronts = [[]]
        for p in population:
            p.domination_count = 0
            p.dominated_solutions = []
        
        for i, p in enumerate(population):
            for j, q in enumerate(population):
                if i == j:
                    continue
                if self._dominates(p, q):
                    p.dominated_solutions.append(q)
                elif self._dominates(q, p):
                    p.domination_count += 1
            
            if p.domination_count == 0:
                p.rank = 0
                fronts[0].append(p)
        
        i = 0
        while fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in p.dominated_solutions:
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 1
                        next_front.append(q)
            i += 1
            if next_front:
                fronts.append(next_front)
            else:
                break
        
        return fronts
    
    def _dominates(self, a: Individual, b: Individual) -> bool:
        """
        判断 a 是否支配 b（a 在所有目标上都不差于 b，且至少在一个目标上更好）
        注意：两个目标都越小越好
        """
        a_obj = a.objectives
        b_obj = b.objectives
        better_in_any = False
        for av, bv in zip(a_obj, b_obj):
            if av > bv:  # a 在这个目标上更差
                return False
            if av < bv:  # a 在这个目标上更好
                better_in_any = True
        return better_in_any
    
    def _crowding_distance(self, front: List[Individual]):
        """计算拥挤距离"""
        if len(front) <= 2:
            for ind in front:
                ind.crowding_distance = float('inf')
            return
        
        for ind in front:
            ind.crowding_distance = 0.0
        
        num_objectives = len(front[0].objectives)
        
        for m in range(num_objectives):
            # 按第 m 个目标排序
            front.sort(key=lambda x: x.objectives[m])
            
            front[0].crowding_distance = float('inf')
            front[-1].crowding_distance = float('inf')
            
            obj_range = front[-1].objectives[m] - front[0].objectives[m]
            if obj_range == 0:
                continue
            
            for i in range(1, len(front) - 1):
                front[i].crowding_distance += (
                    (front[i + 1].objectives[m] - front[i - 1].objectives[m]) / obj_range
                )
    
    def _selection(self, population: List[Individual], num_select: int) -> List[Individual]:
        """
        锦标赛选择：基于 rank 和 crowding distance
        """
        selected = []
        for _ in range(num_select):
            i, j = random.sample(range(len(population)), 2)
            a, b = population[i], population[j]
            if a.rank < b.rank:
                selected.append(copy.deepcopy(a))
            elif a.rank > b.rank:
                selected.append(copy.deepcopy(b))
            elif a.crowding_distance > b.crowding_distance:
                selected.append(copy.deepcopy(a))
            else:
                selected.append(copy.deepcopy(b))
        return selected
    
    def _crossover(self, parent1: PrecisionConfig, parent2: PrecisionConfig) -> Tuple[PrecisionConfig, PrecisionConfig]:
        """
        均匀交叉：对每层，随机从父代之一继承 bit-width
        """
        child1 = parent1.clone()
        child2 = parent2.clone()
        
        for name, layer_type in self.quant_layers:
            if random.random() < 0.5:
                # 交换
                b1 = parent1.get_bits(name, layer_type)
                b2 = parent2.get_bits(name, layer_type)
                child1.set_layer_bits(name, layer_type, *b2)
                child2.set_layer_bits(name, layer_type, *b1)
        
        return child1, child2
    
    def _mutation(self, config: PrecisionConfig):
        """变异：随机改变某些层的 bit-width"""
        for name, layer_type in self.quant_layers:
            if random.random() < self.mutation_prob:
                first_bit, second_bit = config.get_bits(name, layer_type)
                # 随机改变其中一个或两个
                if random.random() < 0.5:
                    first_bit = random.choice([b for b in BIT_CHOICES if b != first_bit])
                if random.random() < 0.5:
                    second_bit = random.choice([b for b in BIT_CHOICES if b != second_bit])
                config.set_layer_bits(name, layer_type, first_bit, second_bit)
    
    # ---- 优化主循环 ----
    
    def optimize(self, 
                 progress_callback: Optional[Callable] = None,
                 quick_eval: bool = True) -> List[Individual]:
        """
        执行 NSGA-II 优化
        
        Args:
            progress_callback: 每代结束时的回调函数 callback(generation, population, pareto_front)
            quick_eval: 是否使用快速评估模式
            
        Returns:
            Pareto 前沿上的个体列表（已排序）
        """
        logging.info("=" * 60)
        logging.info("Starting NSGA-II Mixed Precision Search")
        logging.info(f"Population: {self.population_size}, Generations: {self.generations}")
        logging.info(f"Quant layers: {len(self.quant_layers)}")
        logging.info("=" * 60)
        
        # 初始化种群
        population = self._initialize_population()
        
        # 评估初始种群
        logging.info("Evaluating initial population...")
        for i, ind in enumerate(population):
            logging.info(f"  [{i+1}/{len(population)}] Evaluating...")
            ind.objectives = list(self._evaluate_config(ind.config, quick=quick_eval))
        
        # 进化循环
        for gen in range(self.generations):
            logging.info(f"\n--- Generation {gen + 1}/{self.generations} ---")
            
            # 非支配排序
            fronts = self._fast_non_dominated_sort(population)
            
            # 计算拥挤距离
            for front in fronts:
                self._crowding_distance(front)
            
            # 创建下一代
            offspring = []
            
            # 精英保留：保留第一前沿
            current_pareto = fronts[0]
            
            # 选择、交叉、变异
            while len(offspring) < self.population_size:
                parents = self._selection(population, 2)
                
                if random.random() < self.crossover_prob:
                    child1_config, child2_config = self._crossover(
                        parents[0].config, parents[1].config
                    )
                else:
                    child1_config = parents[0].config.clone()
                    child2_config = parents[1].config.clone()
                
                self._mutation(child1_config)
                self._mutation(child2_config)
                
                offspring.append(Individual(config=child1_config))
                if len(offspring) < self.population_size:
                    offspring.append(Individual(config=child2_config))
            
            # 评估子代
            for i, ind in enumerate(offspring):
                logging.info(f"  Gen {gen+1} [{i+1}/{len(offspring)}] Evaluating...")
                ind.objectives = list(self._evaluate_config(ind.config, quick=quick_eval))
            
            # 合并父代和子代
            combined = population + offspring
            
            # 非支配排序
            fronts = self._fast_non_dominated_sort(combined)
            
            # 选择下一代
            new_population = []
            for front in fronts:
                if len(new_population) + len(front) <= self.population_size:
                    new_population.extend(front)
                else:
                    # 按拥挤距离填充
                    self._crowding_distance(front)
                    front.sort(key=lambda x: x.crowding_distance, reverse=True)
                    new_population.extend(front[:self.population_size - len(new_population)])
                    break
            
            population = new_population
            
            # 更新 Pareto 前沿
            self.pareto_front = self._fast_non_dominated_sort(population)[0]
            
            # 日志
            self._log_generation_stats(gen, population)
            
            if progress_callback:
                progress_callback(gen, population, self.pareto_front)
        
        # 最终排序
        self.pareto_front.sort(key=lambda x: x.objectives[1])  # 按模型大小排序
        
        logging.info("\n" + "=" * 60)
        logging.info("Optimization Complete!")
        logging.info(f"Total evaluations: {self.eval_count}")
        logging.info(f"Pareto front size: {len(self.pareto_front)}")
        logging.info("=" * 60)
        
        self._log_pareto_front()
        
        return self.pareto_front
    
    def _log_generation_stats(self, gen: int, population: List[Individual]):
        """记录每代的统计信息"""
        losses = [ind.objectives[0] for ind in population if ind.objectives]
        sizes = [ind.objectives[1] for ind in population if ind.objectives]
        
        if losses and sizes:
            logging.info(f"  Population stats:")
            logging.info(f"    Loss:  min={min(losses):.4f}, max={max(losses):.4f}, "
                        f"mean={sum(losses)/len(losses):.4f}")
            logging.info(f"    Size:  min={min(sizes)/1e6:.2f}M, max={max(sizes)/1e6:.2f}M, "
                        f"mean={sum(sizes)/len(sizes)/1e6:.2f}M")
            logging.info(f"    Pareto front: {len(self.pareto_front)} individuals")
    
    def _log_pareto_front(self):
        """打印 Pareto 前沿"""
        logging.info("\nPareto Front:")
        logging.info("-" * 60)
        for i, ind in enumerate(self.pareto_front):
            loss = ind.objectives[0]
            size_mb = ind.objectives[1] / 1e6
            num_overrides = len(ind.config.layer_overrides)
            logging.info(f"  [{i}] loss={loss:.4f}, size={size_mb:.2f}M bits, "
                        f"overrides={num_overrides}")
    
    def get_best_configs(self, top_k: int = 5) -> List[PrecisionConfig]:
        """
        获取 Pareto 前沿上最好的 K 个配置（按模型大小排序后取较均衡的）
        """
        if not self.pareto_front:
            return []
        
        # 按模型大小排序
        sorted_front = sorted(self.pareto_front, key=lambda x: x.objectives[1])
        return [ind.config for ind in sorted_front[:top_k]]


def extract_layer_names_from_model(model: nn.Module) -> Dict[str, List[str]]:
    """
    提取模型中的所有量化层名称，按类型分组
    
    Returns:
        {'conv': [...], 'linear': [...], 'matmul1': [...], 'matmul2': [...]}
    """
    from timm.models.vision_transformer import Attention
    from timm.models.swin_transformer import WindowAttention
    
    layers = {'conv': [], 'linear': [], 'matmul1': [], 'matmul2': []}
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            layers['conv'].append(name)
        elif isinstance(module, nn.Linear):
            layers['linear'].append(name)
        elif isinstance(module, Attention) or isinstance(module, WindowAttention):
            layers['matmul1'].append(f"{name}.matmul1")
            layers['matmul2'].append(f"{name}.matmul2")
    
    return layers


def save_pareto_front(pareto_front: List[Individual], filepath: str):
    """保存 Pareto 前沿到文件"""
    import json
    data = []
    for i, ind in enumerate(pareto_front):
        data.append({
            'index': i,
            'objectives': ind.objectives,
            'config': ind.config.to_dict(),
        })
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    logging.info(f"Pareto front saved to {filepath}")


def load_pareto_front(filepath: str) -> List[Individual]:
    """从文件加载 Pareto 前沿"""
    import json
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    pareto_front = []
    for item in data:
        config = PrecisionConfig.from_dict(item['config'])
        ind = Individual(config=config, objectives=item['objectives'])
        pareto_front.append(ind)
    
    return pareto_front
