import random
import torch
from torch import nn
import timm
from timm.models.vision_transformer import Attention

BIT_CHOICES = [4, 6, 8]

# 创建模型（和 test_quant.py 一样的方式）
model = timm.create_model("vit_base_patch16_224", pretrained=False)

# 固定种子
random.seed(42)

layer_bits = {}
for name, module in model.named_modules():
    if isinstance(module, nn.Conv2d):
        layer_bits[name] = (random.choice(BIT_CHOICES), random.choice(BIT_CHOICES))
    elif isinstance(module, nn.Linear):
        layer_bits[name] = (random.choice(BIT_CHOICES), random.choice(BIT_CHOICES))
    elif isinstance(module, Attention):
        layer_bits[f'{name}.matmul1'] = (random.choice(BIT_CHOICES), random.choice(BIT_CHOICES))
        layer_bits[f'{name}.matmul2'] = (random.choice(BIT_CHOICES), random.choice(BIT_CHOICES))

# 打印成可直接复制的 Python 字典
print("FIXED_BIT_DICT = {")
for k, v in sorted(layer_bits.items()):
    print(f"    {k!r}: {v},")
print("}")