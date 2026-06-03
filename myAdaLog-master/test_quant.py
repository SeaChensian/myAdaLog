import os
import sys
import torch
from torch import nn
import numpy as np
from functools import partial
import argparse
import importlib
import timm
import copy
import time
import random
import utils.datasets as mydatasets
from utils.calibrator import QuantCalibrator
from utils.block_recon import BlockReconstructor
from utils.wrap_net import wrap_modules_in_net, wrap_reparamed_modules_in_net
from utils.test_utils import *
from datetime import datetime
from utils.wrap_net import print_quant_diagnostics
import logging

while True:
    try:
        timestamp = datetime.now()
        formatted_timestamp = timestamp.strftime("%Y%m%d_%H%M")
        root_path = './checkpoints/quant_result/{}'.format(formatted_timestamp)
        os.makedirs(root_path)
        break
    except FileExistsError:
        time.sleep(10)
logging.basicConfig(level=logging.INFO,
                    format='%(message)s',
                    handlers=[
                        logging.FileHandler('{}/output.log'.format(root_path)),
                        logging.StreamHandler()
                    ])


import builtins
original_print = builtins.print
def custom_print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    original_print(*args, **kwargs)
builtins.print = custom_print

def get_args_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", default="vit_base",
                        choices=['vit_tiny', 'vit_small', 'vit_base', 'vit_large',
                                 'deit_tiny', 'deit_small', 'deit_base', 
                                 'swin_tiny', 'swin_small', 'swin_base', 'swin_base_384'],
                        help="model")
    parser.add_argument('--config', type=str, default="./configs/4bit.py",
                        help="File path to import Config class from")
    parser.add_argument('--dataset', default="/data1/czx/timmvit/",
                        help='path to dataset')
    parser.add_argument('--use-config-bits', action='store_true',
                        help='Use cfg.w_bit/cfg.a_bit uniformly instead of random bit allocation')
    parser.add_argument("--calib-size", default=6,
                        type=int, help="size of calibration set")
    parser.add_argument("--calib-batch-size", default=32,
                        type=int, help="batchsize of calibration set")
    parser.add_argument("--val-batch-size", default=32,
                        type=int, help="batchsize of validation set")
    parser.add_argument("--num-workers", default=8, type=int,
                        help="number of data loading workers (default: 8)")
    parser.add_argument("--device", default="cuda", type=str, help="device")
    
    calibrate_mode_group = parser.add_mutually_exclusive_group()
    calibrate_mode_group.add_argument('--calibrate', action='store_true', help="Calibrate the model")
    calibrate_mode_group.add_argument('--load-calibrate-checkpoint', type=str, default=None, help="Path to the calibrated checkpoint.")
    parser.add_argument('--test-calibrate-checkpoint', action='store_true', help='validate the calibrated checkpoint.')

    optimize_mode_group = parser.add_mutually_exclusive_group()
    optimize_mode_group.add_argument('--optimize', default=False,action='store_true', help="Optimize the model")
    optimize_mode_group.add_argument('--load-optimize-checkpoint', type=str, default=None, help="Path to the optimized checkpoint.")
    parser.add_argument('--test-optimize-checkpoint', action='store_true', help='validate the optimized checkpoint.')

    parser.add_argument("--print-freq", default=10, type=int, help="print frequency")
    parser.add_argument("--seed", default=5, type=int, help="seed")
    parser.add_argument('--w_bit', type=int, default=argparse.SUPPRESS, help='bit-precision of weights')
    parser.add_argument('--a_bit', type=int, default=argparse.SUPPRESS, help='bit-precision of activation')
    parser.add_argument('--s_bit', type=int, default=argparse.SUPPRESS, help='bit-precision of post softmax activation')
    
    # 混合精度搜索参数
    parser.add_argument('--search-mixed-precision', action='store_true',
                        help='Enable NSGA-II mixed-precision search')
    parser.add_argument('--mp-population-size', type=int, default=20,
                        help='Population size for mixed-precision search (default: 20)')
    parser.add_argument('--mp-generations', type=int, default=10,
                        help='Number of generations for mixed-precision search (default: 10)')
    parser.add_argument('--mp-crossover-prob', type=float, default=0.9,
                        help='Crossover probability (default: 0.9)')
    parser.add_argument('--mp-mutation-prob', type=float, default=0.1,
                        help='Per-layer mutation probability (default: 0.1)')
    parser.add_argument('--mp-pareto-output', type=str, default='./checkpoints/pareto_front.json',
                        help='Path to save Pareto front JSON')
    return parser


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed) 


def get_cur_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_model(model, args, cfg, mode='calibrate'):
    assert mode in ['calibrate', 'optimize']
    if mode == 'calibrate':
        auto_name = '{}_w{}_a{}_s{}_calibsize_{}.pth'.format(
            args.model, cfg.w_bit, cfg.a_bit, cfg.s_bit, cfg.calib_size)
    else:
        auto_name = '{}_w{}_a{}_s{}_optimsize_{}.pth'.format(
            args.model, cfg.w_bit, cfg.a_bit, cfg.s_bit, cfg.optim_size)
    save_path = os.path.join(root_path, auto_name)

    logging.info(f"Saving checkpoint to {save_path}")
    torch.save(model.state_dict(), save_path)


def load_model(model, args, device, mode='calibrate'):
    assert mode in ['calibrate', 'optimize']
    ckpt_path = args.load_calibrate_checkpoint if mode == 'calibrate' else args.load_optimize_checkpoint
    for name, module in model.named_modules():
        if hasattr(module, 'mode'):
            module.calibrated = True
            module.mode = 'quant_forward'
        if isinstance(module, nn.Linear) and 'reduction' in name:
            module.bias = nn.Parameter(torch.zeros(module.out_features))
        quantizer_attrs = ['a_quantizer', 'w_quantizer', 'A_quantizer', 'B_quantizer']
        for attr in quantizer_attrs:
            if hasattr(module, attr):
                getattr(module, attr).inited = True
    ckpt = torch.load(ckpt_path)
    result = model.load_state_dict(ckpt, strict=False)
    logging.info(str(result))
    model.to(device)
    model.eval()
    return model


def finish_training(model):
    for name, module in model.named_modules():
        if hasattr(module, 'mode') and hasattr(module, 'reparam_bias'):
            module.reparam_bias()


def search_mixed_precision_main(args, cfg):
    """
    混合精度搜索主流程
    
    使用 NSGA-II 多目标优化算法搜索各层最优 bit-width 分配。
    两个优化目标:
      1. 最大化精度 (最小化 calibration loss)
      2. 最小化模型大小 (最小化总权重 bit 数)
    """
    from utils.multi_objective import MixedPrecisionOptimizer, save_pareto_front
    
    device = torch.device(args.device)
    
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
        'swin_base_384': 'swin_base_patch4_window12_384',
    }
    
    seed_all(args.seed)
    
    logging.info('Building model template for mixed-precision search ...')
    try:
        model_template = timm.create_model(
            model_zoo[args.model],
            checkpoint_path='./checkpoints/vit_raw/{}.pth'.format(model_zoo[args.model])
        )
    except:
        model_template = timm.create_model(model_zoo[args.model], pretrained=True)
    model_template.to(device)
    model_template.eval()
    
    data_path = args.dataset
    g = mydatasets.ViTImageNetLoaderGenerator(
        data_path, args.val_batch_size, args.num_workers,
        kwargs={"model": model_template}
    )
    
    # 使用较小的校准集加速搜索
    search_calib_size = cfg.calib_size
    calib_loader = g.calib_loader(
        num=search_calib_size,
        batch_size=cfg.calib_batch_size,
        seed=args.seed
    )
    
    logging.info('Building validation dataloader ...')
    val_loader = g.val_loader()
    
    # 创建优化器
    optimizer = MixedPrecisionOptimizer(
        model_template=model_template,
        cfg=cfg,
        calib_loader=calib_loader,
        val_loader=val_loader,
        population_size=args.mp_population_size,
        generations=args.mp_generations,
        crossover_prob=args.mp_crossover_prob,
        mutation_prob=args.mp_mutation_prob,
        device=device,
    )
    
    # 执行搜索
    pareto_front = optimizer.optimize(quick_eval=True)
    
    # 保存 Pareto 前沿
    if args.mp_pareto_output:
        save_pareto_front(pareto_front, args.mp_pareto_output)
    else:
        pareto_path = os.path.join(root_path, 'pareto_front.json')
        save_pareto_front(pareto_front, pareto_path)
    
    # 打印最佳配置建议
    logging.info("\n" + "=" * 60)
    logging.info("Recommended configurations (sorted by model size):")
    logging.info("-" * 60)
    best_configs = optimizer.get_best_configs(top_k=5)
    for i, config in enumerate(best_configs):
        logging.info(f"\n  Config {i+1}:")
        logging.info(str(config))
    
    # 可选：对 Pareto 前沿上的配置做完整 block reconstruction 评估
    logging.info("\n" + "=" * 60)
    logging.info("Mixed-precision search completed!")
    logging.info(f"Pareto front has {len(pareto_front)} non-dominated solutions.")
    logging.info("Use --mp-pareto-output to save results for later analysis.")
    
    return pareto_front



    
def main(args):
    logging.info("{} - start the process.".format(get_cur_time()))
    logging.info(str(args))
    # 相对于 test_quant.py 所在目录解析 config 路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, args.config) if not os.path.isabs(args.config) else args.config
    dir_path = os.path.dirname(os.path.abspath(config_path))
    if dir_path not in sys.path:
        sys.path.append(dir_path)
    import importlib.util
    spec = importlib.util.spec_from_file_location("quant_config", config_path)
    imported_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported_module)
    Config = getattr(imported_module, 'Config')
    logging.info("Successfully imported Config class!")
        
    cfg = Config()
    cfg.calib_size = args.calib_size if hasattr(args, 'calib_size') else cfg.calib_size
    cfg.calib_batch_size = args.calib_batch_size if hasattr(args, 'calib_batch_size') else cfg.calib_batch_size
    cfg.w_bit = args.w_bit if hasattr(args, 'w_bit') else cfg.w_bit
    cfg.a_bit = args.a_bit if hasattr(args, 'a_bit') else cfg.a_bit
    cfg.s_bit = args.s_bit if hasattr(args, 's_bit') else cfg.s_bit
    for name, value in vars(cfg).items():
        logging.info(f"{name}: {value}")
    
    # ---- 混合精度搜索模式 ----
    if args.search_mixed_precision:
        logging.info("=" * 60)
        logging.info("Running MIXED-PRECISION SEARCH mode (NSGA-II)")
        logging.info("=" * 60)
        if args.device.startswith('cuda:'):
            gpu_id = args.device.split(':')[1]
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
            args.device = 'cuda:0'
        search_mixed_precision_main(args, cfg)
        return
    # ---- 原始量化流程 ----
        
    if args.device.startswith('cuda:'):
        gpu_id = args.device.split(':')[1]
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
        args.device = 'cuda:0'
    device = torch.device(args.device)
    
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
        'swin_base_384': 'swin_base_patch4_window12_384',
    }

    seed_all(args.seed)
    
    logging.info('Building model ...')
    try:
        model = timm.create_model(model_zoo[args.model], checkpoint_path='./checkpoints/vit_raw/{}.pth'.format(model_zoo[args.model]))
    except:
        model = timm.create_model(model_zoo[args.model], pretrained=True)
    full_model = copy.deepcopy(model)
    full_model.to(device)
    full_model.eval()
    model.to(device)
    model.eval()
    data_path = args.dataset
    g = mydatasets.ViTImageNetLoaderGenerator(data_path, args.val_batch_size, args.num_workers, kwargs={"model":model})
    
    logging.info('Building validation dataloader (10 random images from val set) ...')
    # 从 val set 中随机选 10 张做推理验证
    np.random.seed(args.seed)
    val_indices = np.random.permutation(len(g.val_set))[:5000]
    val_subset = torch.utils.data.Subset(g.val_set, val_indices)
    val_loader = torch.utils.data.DataLoader(
        val_subset, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False
    )
    criterion = nn.CrossEntropyLoss().to(device)

    # ====== 验证原始 FP32 模型 ======
    #logging.info('Validating original FP32 model on the same {} images ...'.format(len(val_indices)))
    #val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
    #logging.info('Original FP32 model -> Loss: {:.4f}, Prec@1: {:.3f}%, Prec@5: {:.3f}%'.format(val_loss, val_prec1, val_prec5))
    # ===============================

    reparam = args.load_calibrate_checkpoint is None and args.load_optimize_checkpoint is None
    reparam=False
    logging.info('Wraping quantiztion modules (reparam: {}) ...'.format(reparam))
    from utils.calibrator import collect_fp32_baseline
    seed_all(args.seed) 
    calib_loader_for_baseline = g.calib_loader(num=cfg.calib_size, 
                                            batch_size=cfg.calib_batch_size, 
                                            seed=args.seed)
    fp32_baseline = collect_fp32_baseline(model, calib_loader_for_baseline, device)
    use_cfg_bits = getattr(args, 'use_config_bits', False)
    model = wrap_modules_in_net(model, cfg, reparam=reparam, use_config_bits=use_cfg_bits)
    model.to(device)
    model.eval()
    
    if not args.load_optimize_checkpoint:
        if args.load_calibrate_checkpoint:
            logging.info(f"Restoring checkpoint from '{args.load_calibrate_checkpoint}'")
            model = load_model(model, args, device, mode='calibrate')
            if args.test_calibrate_checkpoint:
               
                val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
        else:
            logging.info("{} - start calibration".format(get_cur_time()))
            calib_loader = g.calib_loader(num=cfg.calib_size, batch_size=cfg.calib_batch_size, seed=args.seed)
            quant_calibrator = QuantCalibrator(model, calib_loader)
            quant_calibrator.batching_quant_calib(fp32_baseline=fp32_baseline)
            model = wrap_reparamed_modules_in_net(model)
            model.to(device)
            logging.info("{} - calibration finished.".format(get_cur_time()))
            from utils.wrap_net import apply_tome_to_model
            apply_tome_to_model(model, r=13)
            if not args.optimize:
                finish_training(model)
            save_model(model, args, cfg, mode='calibrate')
        
            logging.info('Validating after calibration ...')
           
            val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
    
    if args.optimize:
        logging.info('Building calibrator ...')
        calib_loader = g.calib_loader(num=3, batch_size=cfg.optim_batch_size, seed=args.seed)
        logging.info("{} - start block reconstruction".format(get_cur_time()))
        block_reconstructor = BlockReconstructor(model, full_model, calib_loader)
        block_reconstructor.reconstruct_model(quant_act=cfg.train_act, keep_gpu=cfg.keep_gpu)
        finish_training(model)
        logging.info("{} - block reconstruction finished.".format(get_cur_time()))
        save_model(model, args, cfg, mode='optimize')
    if args.load_optimize_checkpoint:
        logging.info('Building calibrator ...')
        calib_loader = g.calib_loader(num=cfg.optim_size, batch_size=cfg.optim_batch_size, seed=args.seed)
        model = load_model(model, args, device, mode='optimize')
    if args.optimize or args.test_optimize_checkpoint:
        logging.info('Validating on calibration set after block reconstruction ...')
        val_loss, val_prec1, val_prec5 = validate(calib_loader, model, criterion, print_freq=args.print_freq, device=device)
        logging.info('Validating on test set after block reconstruction ...')
        val_loss, val_prec1, val_prec5 = validate(val_loader, model, criterion, print_freq=args.print_freq, device=device)
    logging.info("{} - finished the process.".format(get_cur_time()))
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
    