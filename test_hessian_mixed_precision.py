"""
基于Hessian迹的混合精度量化测试脚本
演示如何使用HessianTraceCalculator来自动分配量化精度
"""

import os
import sys
import torch
from torch import nn
import numpy as np
import argparse
import importlib
import timm
import copy
import time
from datetime import datetime
import logging

import utils.datasets as mydatasets
from utils.hessian_trace import HessianTraceCalculator
from utils.wrap_net import wrap_modules_in_net
from utils.test_utils import validate

# 设置日志
while True:
    try:
        timestamp = datetime.now()
        formatted_timestamp = timestamp.strftime("%Y%m%d_%H%M")
        root_path = './checkpoints/mixed_precision/{}'.format(formatted_timestamp)
        os.makedirs(root_path)
        break
    except FileExistsError:
        time.sleep(10)

logging.basicConfig(level=logging.INFO,
                    format='%(message)s',
                    handlers=[
                        logging.FileHandler('{}/hessian_allocation.log'.format(root_path)),
                        logging.StreamHandler()
                    ])

import builtins
original_print = builtins.print
def custom_print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    original_print(*args, **kwargs)
builtins.print = custom_print


def get_args_parser():
    parser = argparse.ArgumentParser(description='基于Hessian迹的混合精度量化')
    parser.add_argument("--model", default="deit_small",
                        choices=['vit_tiny', 'vit_small', 'vit_base', 'vit_large',
                                 'deit_tiny', 'deit_small', 'deit_base', 
                                 'swin_tiny', 'swin_small', 'swin_base'],
                        help="模型名称")
    parser.add_argument('--config', type=str, 
                        default="./configs/hessian_mixed_precision.py",
                        help="配置文件路径")
    parser.add_argument('--dataset', 
                        default="C:\\Users\\ChenZixuan\\Desktop\\timmvit",
                        help='数据集路径')
    parser.add_argument("--val-batch-size", default=200, type=int, 
                        help="验证集批大小")
    parser.add_argument("--num-workers", default=8, type=int,
                        help="数据加载线程数")
    parser.add_argument("--device", default="cuda", type=str, 
                        help="计算设备")
    parser.add_argument("--seed", default=5, type=int, 
                        help="随机种子")
    
    # Hessian计算相关参数
    parser.add_argument("--hessian-samples", default=32, type=int,
                        help="用于计算Hessian的样本数")
    parser.add_argument("--hessian-method", default="fisher",
                        choices=['fisher', 'hutchinson'],
                        help="Hessian计算方法")
    parser.add_argument("--target-avg-bits", default=4.5, type=float,
                        help="目标平均位宽")
    parser.add_argument("--available-bits", default=[3, 4, 5, 6, 8],
                        type=int, nargs='+',
                        help="可用的位宽选项")
    
    # 可选：直接测试预分配的配置
    parser.add_argument("--skip-hessian", action='store_true',
                        help="跳过Hessian计算，使用配置文件中的预定义精度")
    
    return parser


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(args):
    logging.info("="*80)
    logging.info("基于Hessian迹的混合精度量化")
    logging.info("="*80)
    logging.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"参数: {args}")
    logging.info("="*80 + "\n")
    
    # 加载配置
    dir_path = os.path.dirname(os.path.abspath(args.config))
    if dir_path not in sys.path:
        sys.path.append(dir_path)
    module_name = os.path.splitext(os.path.basename(args.config))[0]
    imported_module = importlib.import_module(module_name)
    Config = getattr(imported_module, 'Config')
    logging.info("✓ 成功导入配置类")
    
    cfg = Config()
    cfg.hessian_calib_samples = args.hessian_samples
    cfg.hessian_method = args.hessian_method
    cfg.target_avg_bits = args.target_avg_bits
    cfg.available_bits = args.available_bits
    
    # 设置设备
    if args.device.startswith('cuda:'):
        gpu_id = args.device.split(':')[1]
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
        args.device = 'cuda:0'
    device = torch.device(args.device)
    
    # 模型映射
    model_zoo = {
        'vit_tiny'  : 'vit_tiny_patch16_224',
        'vit_small' : 'vit_small_patch16_224',
        'vit_base'  : 'vit_base_patch16_224',
        'vit_large' : 'vit_large_patch16_224',
        'deit_tiny' : 'deit_tiny_patch16_224',
        'deit_small': 'deit_small_patch16_224',
        'deit_base' : 'deit_base_patch16_224',
        'swin_tiny' : 'swin_tiny_patch4_window7_224',
        'swin_small': 'swin_small_patch4_window7_224',
        'swin_base' : 'swin_base_patch4_window7_224',
    }
    
    seed_all(args.seed)
    
    # 加载模型
    logging.info('正在加载模型...')
    try:
        model = timm.create_model(
            model_zoo[args.model], 
            checkpoint_path=f'./checkpoints/vit_raw/{model_zoo[args.model]}.bin'
        )
    except:
        model = timm.create_model(model_zoo[args.model], pretrained=True)
    
    model.to(device)
    model.eval()
    logging.info(f"✓ 成功加载模型: {args.model}")
    
    # 准备数据
    logging.info('准备数据加载器...')
    data_path = args.dataset
    g = mydatasets.ViTImageNetLoaderGenerator(
        data_path, args.val_batch_size, args.num_workers, 
        kwargs={"model": model}
    )
    
    val_loader = g.val_loader()
    criterion = nn.CrossEntropyLoss().to(device)
    logging.info("✓ 数据加载器准备完成\n")
    
    # ========== 步骤1: 计算Hessian迹并分配精度 ==========
    if not args.skip_hessian:
        logging.info("步骤 1/3: 计算Hessian迹并分配混合精度")
        logging.info("-" * 80)
        
        # 准备用于Hessian计算的数据
        calib_loader = g.calib_loader(
            num=cfg.hessian_calib_samples, 
            batch_size=cfg.calib_batch_size, 
            seed=args.seed
        )
        
        # 创建Hessian计算器
        hessian_calc = HessianTraceCalculator(
            model=model,
            dataloader=calib_loader,
            criterion=criterion,
            device=device
        )
        
        # 计算敏感度分数
        if cfg.hessian_method == 'fisher':
            logging.info("使用Fisher信息矩阵方法...")
            sensitivity_scores = hessian_calc.compute_sensitivity_score()
        else:
            logging.info("使用Hutchinson迹估计方法...")
            sensitivity_scores = hessian_calc.compute_hessian_trace(
                num_samples=cfg.hessian_calib_samples
            )
        
        logging.info(f"✓ 完成敏感度计算，共 {len(sensitivity_scores)} 个模块\n")
        
        # 根据敏感度分配精度
        logging.info("根据敏感度分配混合精度...")
        hessian_config = hessian_calc.allocate_mixed_precision(
            available_bits=cfg.available_bits,
            target_avg_bits=cfg.target_avg_bits,
            scores=sensitivity_scores
        )
        
        # 应用到配置
        cfg.apply_hessian_allocation(hessian_config)
        
        # 保存分配结果
        allocation_path = os.path.join(root_path, 'bit_allocation.txt')
        with open(allocation_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("Hessian-based Mixed Precision Bit Allocation\n")
            f.write("="*80 + "\n\n")
            f.write(f"模型: {args.model}\n")
            f.write(f"目标平均位宽: {cfg.target_avg_bits}\n")
            f.write(f"可用位宽: {cfg.available_bits}\n")
            f.write(f"Hessian方法: {cfg.hessian_method}\n\n")
            f.write("模块精度分配:\n")
            f.write("-"*80 + "\n")
            
            for name, bits in sorted(cfg.per_module_bits.items()):
                f.write(f"{name:50s} | W:{bits['w_bit']}-bit  A:{bits['a_bit']}-bit\n")
        
        logging.info(f"✓ 精度分配结果已保存到: {allocation_path}\n")
        
        # 打印统计信息
        stats = cfg.get_allocation_summary()
        logging.info("分配统计:")
        logging.info(f"  总模块数: {stats['total_modules']}")
        logging.info(f"  平均权重位宽: {stats['avg_w_bit']:.2f} bits")
        logging.info(f"  平均激活位宽: {stats['avg_a_bit']:.2f} bits")
        logging.info(f"  位宽分布: {dict(stats['bit_distribution'])}\n")
    else:
        logging.info("跳过Hessian计算，使用预定义配置\n")
    
    # ========== 步骤2: 应用量化 ==========
    logging.info("步骤 2/3: 应用混合精度量化")
    logging.info("-" * 80)
    
    logging.info("包装量化模块...")
    model = wrap_modules_in_net(model, cfg, reparam=True)
    model.to(device)
    model.eval()
    logging.info("✓ 量化模块包装完成\n")
    
    # ========== 步骤3: 评估性能 ==========
    logging.info("步骤 3/3: 评估量化模型性能")
    logging.info("-" * 80)
    
    # 这里可以添加校准和优化步骤，现在先只评估初始性能
    logging.info("评估量化模型...")
    val_loss, val_prec1, val_prec5 = validate(
        val_loader, model, criterion, 
        print_freq=10, device=device
    )
    
    # 保存结果摘要
    summary_path = os.path.join(root_path, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("Hessian-based Mixed Precision Quantization Summary\n")
        f.write("="*80 + "\n\n")
        f.write(f"模型: {args.model}\n")
        f.write(f"目标平均位宽: {cfg.target_avg_bits}\n")
        f.write(f"Hessian方法: {cfg.hessian_method}\n\n")
        
        if not args.skip_hessian:
            stats = cfg.get_allocation_summary()
            f.write(f"实际平均位宽: {stats['avg_w_bit']:.2f} bits\n")
            f.write(f"总模块数: {stats['total_modules']}\n\n")
        
        f.write("性能指标:\n")
        f.write(f"  Top-1 准确率: {val_prec1:.2f}%\n")
        f.write(f"  Top-5 准确率: {val_prec5:.2f}%\n")
        f.write(f"  验证损失: {val_loss:.4f}\n")
    
    logging.info("\n" + "="*80)
    logging.info("完成!")
    logging.info(f"结果保存在: {root_path}")
    logging.info(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info("="*80)


if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)
