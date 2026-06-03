"""
灵活混合精度配置系统
支持每个模块的两个相乘矩阵独立选择 2/4/6/8 bit 精度

PrecisionConfig 设计:
  - 每层可以独立设置两个量化器的 bit-width
  - Linear/Conv2d: (w_bit, a_bit) 分别对应权重和激活
  - MatMul:        (A_bit, B_bit) 分别对应两个输入矩阵
  - 未在 overrides 中指定的层使用默认精度
"""

import copy
from typing import Dict, List, Tuple, Optional, Union
import random
import random
import torch.nn as nn
from timm.models.vision_transformer import Attention
from timm.models.swin_transformer import WindowAttention

# 可选的 bit-width 集合
BIT_CHOICES = [2, 4, 6, 8]


class PrecisionConfig:
    """
    混合精度配置类
    
    存储每层每个量化器的 bit-width 分配方案。
    支持序列化/反序列化，方便多目标优化中使用。
    """
    
    def __init__(self,
                 default_w_bit: int = 8,
                 default_a_bit: int = 8,
                 default_s_bit: int = 8,
                 default_qconv_a_bit: int = 8,
                 default_qhead_a_bit: int = 8):
        """
        Args:
            default_w_bit: 默认权重 bit-width
            default_a_bit: 默认激活 bit-width  
            default_s_bit: 默认 post-softmax bit-width
            default_qconv_a_bit: 默认 conv 激活 bit-width
            default_qhead_a_bit: 默认 head 层激活 bit-width
        """
        self.default_w_bit = default_w_bit
        self.default_a_bit = default_a_bit
        self.default_s_bit = default_s_bit
        self.default_qconv_a_bit = default_qconv_a_bit
        self.default_qhead_a_bit = default_qhead_a_bit
        
        # 逐层精度覆盖: {layer_full_name: {"type": "linear"|"conv"|"matmul1"|"matmul2",
        #                                    "first_bit": w_or_A_bit, 
        #                                    "second_bit": a_or_B_bit}}
        self.layer_overrides: Dict[str, Dict] = {}
        
        # 按层类型分组的精度设置（应用于所有该类型层）
        self.type_defaults: Dict[str, Tuple[int, int]] = {}
    
    # ---- 工厂方法 ----
    
    def random_create_dict(self, model) :
        """创建统一精度配置（兼容旧接口）"""
        layer_bits={}
        for name,module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                layer_bits[name] = (random.choice(BIT_CHOICES),   # ③ 赋值 tuple
                                random.choice(BIT_CHOICES))
        
            elif isinstance(module, nn.Linear):
                layer_bits[name] = (random.choice(BIT_CHOICES),
                                random.choice(BIT_CHOICES))
        
            elif isinstance(module, (Attention, WindowAttention)):
                layer_bits[f'{name}.matmul1'] = (random.choice(BIT_CHOICES),
                                              random.choice(BIT_CHOICES))
                layer_bits[f'{name}.matmul2'] = (random.choice(BIT_CHOICES),
                                              random.choice(BIT_CHOICES))
        return layer_bits
            
        

    # def get_bits(self, layer_name, layer_type=''):
    # # 就是一个 dict.get，没命中用默认值
    #     return self.layer_overrides.get(layer_name, self.default_bits)
    # # ---- 精度设置 ----
