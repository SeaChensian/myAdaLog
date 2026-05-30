"""
完整量化流程：量化 ViT-Base 全部层 (Conv2d + Linear + MatMul)
校准: val 中 3 张 | 测试: val 中 10 张 | 统计 Top-1 正确数
"""
import os
import sys
import torch
import timm
import copy
import numpy as np
from torch import nn
from torch.utils.data import Subset, DataLoader
from torchvision import datasets
from timm.data import resolve_data_config, create_transform
from timm.models.vision_transformer import Attention
from types import MethodType

from utils.wrap_net import wrap_modules_in_net, wrap_reparamed_modules_in_net
from utils.calibrator import QuantCalibrator
from utils.test_utils import validate

# ============================================================
# 1. 配置（参考 configs/6bit.py）
# ============================================================
class Config:
    def __init__(self):
        self.calib_size = 3          # 3 张校准
        self.calib_batch_size = 1
        self.w_bit = 6
        self.a_bit = 6
        self.s_bit = 6
        self.qconv_a_bit = 8
        self.qhead_a_bit = 6
        self.matmul_head_channel_wise = True
        self.post_softmax_quantizer = 'adalog'
        self.post_gelu_quantizer = 'adalog'
        self.eq_n = 128
        self.search_round = 1         # 快速测试用 1 轮
        self.fpcs = False
        self.steps = 4
        self.keep_gpu = True
        self.train_act = True

cfg = Config()

# ============================================================
# 2. 加载模型
# ============================================================
MODEL_NAME = "vit_base_patch16_224"
print("加载原始模型...")
model = timm.create_model(MODEL_NAME, pretrained=True)
model.eval()
model = model.cuda()

# 保留一份完整原始模型用于最终对比
full_model = copy.deepcopy(model)
full_model.eval()
full_model = full_model.cuda()

# ============================================================
# 3. 加载 val 数据
# ============================================================
VAL_PATH = r"D:\tiimm\timmvit\val"
config = resolve_data_config(model.default_cfg, model=model)
val_transform = create_transform(**config)
full_val = datasets.ImageFolder(VAL_PATH, transform=val_transform)
class_names = full_val.classes
print(f"Val 数据集: {len(full_val)} 张, {len(class_names)} 类")

# 校准集: 索引 0,1,2 (3 张)
calib_indices = [0, 1, 2]
calib_set = Subset(full_val, calib_indices)
calib_loader = DataLoader(calib_set, batch_size=1, shuffle=False)

# 测试集: 索引 3~12 (10 张)
test_indices = list(range(3, 13))
test_set = Subset(full_val, test_indices)
test_loader = DataLoader(test_set, batch_size=1, shuffle=False)

# ============================================================
# 4. 替换所有层为量化版本
# ============================================================
print("\n替换模块为量化版本...")
model = wrap_modules_in_net(model, cfg, reparam=True)
model.eval()
model = model.cuda()

# ============================================================
# 5. 校准
# ============================================================
print(f"\n=== 校准：{len(calib_set)} 张图片 ===")
quant_calibrator = QuantCalibrator(model, calib_loader)
quant_calibrator.batching_quant_calib()

# reparam 之后的包裹
model = wrap_reparamed_modules_in_net(model)
model.eval()
model = model.cuda()

# 切换到量化推理模式
for _, module in model.named_modules():
    if hasattr(module, 'mode'):
        module.mode = 'quant_forward'

# ============================================================
# 6. 逐张测试 10 张图片
# ============================================================
print(f"\n=== 推理测试：{len(test_set)} 张图片 ===")

correct_full = 0
correct_quant = 0
total = 0

for i, (img, label) in enumerate(test_loader):
    img = img.cuda()
    label = label.cuda()

    with torch.no_grad():
        out_full = full_model(img)
        out_quant = model(img)

    pred_full = out_full.argmax(dim=1)
    pred_quant = out_quant.argmax(dim=1)

    full_ok = (pred_full == label).item()
    quant_ok = (pred_quant == label).item()
    correct_full += full_ok
    correct_quant += quant_ok
    total += 1

    gt_name = class_names[label.item()]
    print(f"  图片 {i+1:2d} | 标签: {gt_name:20s} | "
          f"原始: {'✓' if full_ok else '✗'} ({class_names[pred_full.item()]:20s}) | "
          f"量化: {'✓' if quant_ok else '✗'} ({class_names[pred_quant.item()]:20s})")

# ============================================================
# 7. 汇总
# ============================================================
print(f"\n====== 汇总结果 ======")
print(f"原始模型 Top-1: {correct_full}/{total} ({correct_full/total*100:.1f}%)")
print(f"量化模型 Top-1: {correct_quant}/{total} ({correct_quant/total*100:.1f}%)")

print("\n✅ 完成！")