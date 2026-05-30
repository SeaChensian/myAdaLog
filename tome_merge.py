"""
Token Merging Pruning for Quantized ViT Models
===============================================
阶段 2：加载已量化的 checkpoint，注入 Token Merging（无比例注意力），评估精度。

合并位置：Attention 之后 → MLP 之前。不修改量化参数，只做推理。

用法：
    # 步骤 1：先量化（不加 --tome）
    python ttt.py --model vit_base --config ./configs/4bit.py --dataset /path/to/imagenet --calibrate
    python ttt.py --model vit_base --config ./configs/4bit.py --dataset /path/to/imagenet --load-calibrate-checkpoint <path> --optimize

    # 步骤 2：加载量化模型，注入剪枝并评估
    python tome_prune.py \
        --model vit_base \
        --config ./configs/4bit.py \
        --dataset /data1/czx/timmvit/ \
        --load-quant-checkpoint ./checkpoints/quant_result/20260507_1200/vit_base_w4_a4_s4_optimsize_1024.pth \
        --tome-schedule "0:16,4:12,8:8,10:0"
"""

import os
import sys
import argparse
import logging
import re
import copy
import importlib
import random

import numpy as np
import torch
import torch.nn as nn
import timm

from utils.token_merge import TokenMergeManager, bipartite_soft_matching
from utils.wrap_net import wrap_modules_in_net, wrap_reparamed_modules_in_net, make_tome_block_forward
from utils.datasets import ViTImageNetLoaderGenerator
from utils.test_utils import validate
from types import MethodType


def get_args():
    parser = argparse.ArgumentParser(description="Token Merging Pruning for Quantized ViT")
    parser.add_argument("--model", default="vit_base",
                        choices=['vit_tiny', 'vit_small', 'vit_base', 'vit_large',
                                 'deit_tiny', 'deit_small', 'deit_base'])
    parser.add_argument('--config', type=str, default="./configs/4bit.py")
    parser.add_argument('--dataset', default="/data1/czx/timmvit/")
    parser.add_argument('--load-quant-checkpoint', type=str, required=True,
                        help="Path to the quantized model checkpoint (output of ttt.py)")
    parser.add_argument('--tome-schedule', type=str, default=None,
                        help='Per-layer merge schedule, e.g. "0:16,4:12,8:8,10:0"')
    parser.add_argument('--tome-r', type=int, default=8,
                        help='Default tokens to merge per layer (if --tome-schedule not set)')
    parser.add_argument("--val-batch-size", default=200, type=int)
    parser.add_argument("--num-workers", default=8, type=int)
    parser.add_argument("--device", default="cuda:0", type=str)
    parser.add_argument("--seed", default=5, type=int)
    parser.add_argument("--print-freq", default=50, type=int)
    return parser.parse_args()


def seed_all(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def inject_tome_into_model(model, tome_manager):
    """
    向已量化的模型注入 Token Merging。
    替换每个 Block 的 forward，使 merge 发生在 Attention 之后、MLP 之前。
    """
    from timm.models.vision_transformer import Block

    injected = 0
    for name, module in model.named_modules():
        if isinstance(module, Block):
            # 提取层索引，检查是否启用
            match = re.search(r'blocks\.(\d+)', name)
            layer_idx = int(match.group(1)) if match else -1
            r = tome_manager.get_r(layer_idx)

            module.forward = MethodType(
                make_tome_block_forward(module.forward, tome_manager, name),
                module
            )
            injected += 1
            if r > 0:
                logging.info(f"  [ToMe] {name}: r={r}")

    logging.info(f"  Injected ToMe into {injected} blocks")


def load_quantized_model(model, ckpt_path):
    """
    加载量化 checkpoint，恢复量化器到已初始化状态。
    """
    for name, module in model.named_modules():
        if hasattr(module, 'mode'):
            module.calibrated = True
            module.mode = 'quant_forward'
        quantizer_attrs = ['a_quantizer', 'w_quantizer', 'A_quantizer', 'B_quantizer']
        for attr in quantizer_attrs:
            if hasattr(module, attr):
                getattr(module, attr).inited = True

    ckpt = torch.load(ckpt_path, map_location='cpu')
    result = model.load_state_dict(ckpt, strict=False)
    logging.info(f"  Checkpoint loaded: {result}")
    return model


def main():
    args = get_args()

    # GPU 设置
    if args.device.startswith("cuda:"):
        gpu_id = args.device.split(":")[1]
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        handlers=[logging.StreamHandler()])

    seed_all(args.seed)

    # ===== 1. 加载配置 =====
    dir_path = os.path.dirname(os.path.abspath(args.config))
    if dir_path not in sys.path:
        sys.path.append(dir_path)
    module_name = os.path.splitext(os.path.basename(args.config))[0]
    imported_module = importlib.import_module(module_name)
    Config = getattr(imported_module, 'Config')
    cfg = Config()
    logging.info(f"Loaded config: {args.config}")

    # ===== 2. 构建模型 =====
    model_zoo = {
        'vit_tiny':   'vit_tiny_patch16_224',
        'vit_small':  'vit_small_patch16_224',
        'vit_base':   'vit_base_patch16_224',
        'vit_large':  'vit_large_patch16_224',
        'deit_tiny':  'deit_tiny_patch16_224',
        'deit_small': 'deit_small_patch16_224',
        'deit_base':  'deit_base_patch16_224',
    }

    logging.info(f'Building model {args.model} ...')
    try:
        model = timm.create_model(
            model_zoo[args.model],
            checkpoint_path=f'./checkpoints/vit_raw/{model_zoo[args.model]}.pth'
        )
    except:
        model = timm.create_model(model_zoo[args.model], pretrained=True)
    model.to(device)
    model.eval()

    # ===== 3. 量化包装（和 ttt.py 一样，但不做校准） =====
    logging.info('Wrapping quantization modules ...')
    model = wrap_modules_in_net(model, cfg, reparam=False, tome_manager=None)
    model = wrap_reparamed_modules_in_net(model)
    model.to(device)

    # ===== 4. 加载量化 checkpoint =====
    logging.info(f'Loading quantized checkpoint: {args.load_quant_checkpoint}')
    model = load_quantized_model(model, args.load_quant_checkpoint)
    model.to(device)
    model.eval()

    # ===== 5. 构建验证 dataloader =====
    g = ViTImageNetLoaderGenerator(
        args.dataset, args.val_batch_size, args.num_workers,
        kwargs={"model": model}
    )
    val_loader = g.val_loader()
    criterion = nn.CrossEntropyLoss().to(device)

    # ===== 6. 测试量化 baseline（不剪枝） =====
    logging.info('\n' + '=' * 60)
    logging.info('  Quantized Baseline (No Token Merging)')
    logging.info('=' * 60)
    val_loss, val_prec1, val_prec5 = validate(
        val_loader, model, criterion, print_freq=args.print_freq, device=device
    )
    baseline_acc1 = val_prec1

    # ===== 7. 注入 Token Merging =====
    num_layers = len(model.blocks)
    tome_manager = TokenMergeManager(
        num_layers=num_layers,
        schedule=args.tome_schedule,
        default_r=args.tome_r,
        class_token=True,
    )
    logging.info(f'\n{tome_manager.summary()}\n')

    logging.info('Injecting Token Merging into model ...')
    inject_tome_into_model(model, tome_manager)
    model.to(device)
    model.eval()

    # ===== 8. 测试剪枝后精度 =====
    logging.info('\n' + '=' * 60)
    logging.info('  After Token Merging')
    logging.info('=' * 60)
    val_loss, val_prec1, val_prec5 = validate(
        val_loader, model, criterion, print_freq=args.print_freq, device=device
    )

    # ===== 9. 总结 =====
    logging.info('\n' + '=' * 60)
    logging.info('  Summary')
    logging.info('=' * 60)
    logging.info(f'  Quantized Baseline Acc@1:  {baseline_acc1:.4f}')
    logging.info(f'  After Token Merging Acc@1: {val_prec1:.4f}')
    logging.info(f'  Δ Acc@1:                   {val_prec1 - baseline_acc1:+.4f}')
    logging.info('=' * 60)


if __name__ == "__main__":
    main()