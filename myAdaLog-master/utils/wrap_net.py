import torch
from tome.merge import bipartite_soft_matching, merge_wavg  # 改这行
from torch import nn
from quant_layers.linear import *
from quant_layers.matmul import *
from quant_layers.conv import *
from functools import partial
import timm
import random
from timm.models.vision_transformer import Attention
from timm.models.swin_transformer import WindowAttention
from types import MethodType
from tqdm import tqdm
import re
from tome.merge import bipartite_soft_matching
BIT_CHOICES = [ 4, 6, 8]
FIXED_BIT_DICT = {
    'blocks.0.attn.matmul1': (4, 8),
    'blocks.0.attn.matmul2': (6, 4),
    'blocks.0.attn.proj': (8, 4),
    'blocks.0.attn.qkv': (4, 4),
    'blocks.0.mlp.fc1': (8, 8),
    'blocks.0.mlp.fc2': (8, 4),
    'blocks.1.attn.matmul1': (8, 6),
    'blocks.1.attn.matmul2': (4, 4),
    'blocks.1.attn.proj': (4, 8),
    'blocks.1.attn.qkv': (4, 4),
    'blocks.1.mlp.fc1': (8, 4),
    'blocks.1.mlp.fc2': (8, 4),
    'blocks.10.attn.matmul1': (6, 4),
    'blocks.10.attn.matmul2': (6, 4),
    'blocks.10.attn.proj': (8, 8),
    'blocks.10.attn.qkv': (4, 8),
    'blocks.10.mlp.fc1': (6, 8),
    'blocks.10.mlp.fc2': (8, 6),
    'blocks.11.attn.matmul1': (8, 6),
    'blocks.11.attn.matmul2': (6, 4),
    'blocks.11.attn.proj': (6, 4),
    'blocks.11.attn.qkv': (4, 8),
    'blocks.11.mlp.fc1': (4, 4),
    'blocks.11.mlp.fc2': (4, 8),
    'blocks.2.attn.matmul1': (8, 8),
    'blocks.2.attn.matmul2': (8, 8),
    'blocks.2.attn.proj': (6, 8),
    'blocks.2.attn.qkv': (6, 4),
    'blocks.2.mlp.fc1': (6, 4),
    'blocks.2.mlp.fc2': (4, 8),
    'blocks.3.attn.matmul1': (6, 6),
    'blocks.3.attn.matmul2': (6, 4),
    'blocks.3.attn.proj': (4, 4),
    'blocks.3.attn.qkv': (4, 6),
    'blocks.3.mlp.fc1': (6, 4),
    'blocks.3.mlp.fc2': (6, 6),
    'blocks.4.attn.matmul1': (8, 6),
    'blocks.4.attn.matmul2': (4, 8),
    'blocks.4.attn.proj': (4, 6),
    'blocks.4.attn.qkv': (6, 8),
    'blocks.4.mlp.fc1': (4, 8),
    'blocks.4.mlp.fc2': (6, 8),
    'blocks.5.attn.matmul1': (8, 6),
    'blocks.5.attn.matmul2': (8, 4),
    'blocks.5.attn.proj': (4, 8),
    'blocks.5.attn.qkv': (8, 4),
    'blocks.5.mlp.fc1': (4, 6),
    'blocks.5.mlp.fc2': (4, 4),
    'blocks.6.attn.matmul1': (4, 6),
    'blocks.6.attn.matmul2': (6, 6),
    'blocks.6.attn.proj': (4, 6),
    'blocks.6.attn.qkv': (8, 6),
    'blocks.6.mlp.fc1': (6, 4),
    'blocks.6.mlp.fc2': (8, 6),
    'blocks.7.attn.matmul1': (8, 8),
    'blocks.7.attn.matmul2': (8, 4),
    'blocks.7.attn.proj': (4, 8),
    'blocks.7.attn.qkv': (8, 8),
    'blocks.7.mlp.fc1': (8, 4),
    'blocks.7.mlp.fc2': (4, 6),
    'blocks.8.attn.matmul1': (6, 6),
    'blocks.8.attn.matmul2': (8, 8),
    'blocks.8.attn.proj': (8, 6),
    'blocks.8.attn.qkv': (8, 4),
    'blocks.8.mlp.fc1': (4, 4),
    'blocks.8.mlp.fc2': (4, 6),
    'blocks.9.attn.matmul1': (6, 6),
    'blocks.9.attn.matmul2': (4, 4),
    'blocks.9.attn.proj': (6, 4),
    'blocks.9.attn.qkv': (8, 8),
    'blocks.9.mlp.fc1': (8, 6),
    'blocks.9.mlp.fc2': (6, 8),
    'head': (4, 8),
    'patch_embed.proj': (8, 4),
}



class MatMul(nn.Module):
    def forward(self, A, B):
        return A @ B
def apply_tome_to_model(model, r=13):
    """
    官方 ToMe：Block 级 token merge，token 数随层递减。

    Args:
        model: 已标定完成的量化模型
        r: 每层合并的 token 数（统一），默认 13
    """
    from timm.models.vision_transformer import Attention, Block

    # 共享状态 dict（所有 block 引用同一个）
    tome_info = {
        'size': None,
        'class_token': model.cls_token is not None,
    }
    model._tome_info = tome_info

    # 替换 Attention.forward → 返回 (x, metric)
    # 替换 Block.forward  → 在 attn/mlp 之间 merge
    n_attn, n_block = 0, 0
    for module in model.modules():
        if isinstance(module, Attention):
            module.forward = MethodType(vit_attn_forward_tome, module)
            n_attn += 1
        elif isinstance(module, Block):
            module._tome_r = r
            module._tome_info = tome_info
            module.forward = MethodType(block_forward_tome, module)
            n_block += 1

    # 每次 forward 前重置 token size（对应官方 make_tome_class 的初始化）
    orig_forward = model.forward

    def forward_reset(self, *args, **kwargs):
        self._tome_info['size'] = None
        return orig_forward(*args, **kwargs)

    model.forward = MethodType(forward_reset, model)

    print(f"[ToMe] Official block-level: r={r}, {n_block} blocks, {n_attn} attn layers")

def vit_attn_forward(self, x):
    B, N, C = x.shape
    x = self.qkv(x)
    qkv = x.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = (qkv[0], qkv[1], qkv[2])
    q, k = self.q_norm(q), self.k_norm(k)

    attn = self.matmul1(q, k.transpose(-2, -1)) * self.scale
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)
    x = self.matmul2(attn, v)
    x = x.transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x
def block_forward_tome(self, x):
    """官方 ToMe Block：在 attention 和 MLP 之间合并 token"""
    # ---- Attention ----
    x_attn, metric = self.attn(self.norm1(x))
    if hasattr(self, 'drop_path1'):
        x = x + self.drop_path1(x_attn)
    elif hasattr(self, 'drop_path'):
        x = x + self.drop_path(x_attn)
    else:
        x = x + x_attn

    # ---- ToMe Merge (官方逻辑) ----
    r = self._tome_r
    if r > 0:
        merge_fn, _ = bipartite_soft_matching(
            metric, r,
            class_token=self._tome_info['class_token'],
        )
        x, self._tome_info['size'] = merge_wavg(
            merge_fn, x, self._tome_info['size']
        )

    # ---- MLP ----
    x_mlp = self.mlp(self.norm2(x))
    if hasattr(self, 'drop_path2'):
        x = x + self.drop_path2(x_mlp)
    elif hasattr(self, 'drop_path'):
        x = x + self.drop_path(x_mlp)
    else:
        x = x + x_mlp

    return x
def vit_attn_forward_tome(self, x):
    """ToMe 版 attention：返回 (output, metric)"""
    B, N, C = x.shape
    x = self.qkv(x)
    qkv = x.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = (qkv[0], qkv[1], qkv[2])
    q, k = self.q_norm(q), self.k_norm(k)

    attn = self.matmul1(q, k.transpose(-2, -1)) * self.scale
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)
    x = self.matmul2(attn, v)
    x = x.transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)

    return x, k.mean(1)
def swin_attn_forward(self, x, mask=None):
    B_, N, C = x.shape
    x = self.qkv(x)
    qkv = x.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    q = q * self.scale
    attn = self.matmul1(q, k.transpose(-2, -1))
    attn = attn + self._get_rel_pos_bias()
    if mask is not None:
        nW = mask.shape[0]
        attn = attn.view(-1, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
        attn = attn.view(-1, self.num_heads, N, N)
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)
    x = self.matmul2(attn, v).transpose(1, 2).reshape(B_, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x
def random_create_dict( model) :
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
        return FIXED_BIT_DICT.copy()  
  
def wrap_modules_in_net(model, cfg, reparam=False, precision_config=None, use_config_bits=False):
    """
    将模型中的标准模块替换为量化模块
    
    Args:
        model: 原始模型
        cfg: 全局配置（兼容旧接口）
        reparam: 是否使用 reparam 模式
        precision_config: PrecisionConfig 对象，用于逐层精度控制。
                          如果为 None，则使用 cfg 中的全局精度设置。
    """
    # 如果传入了 precision_config，从 cfg 同步全局默认值

    for name, module in model.named_modules():
        if isinstance(module, Attention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.forward = MethodType(vit_attn_forward, module)
        if isinstance(module, WindowAttention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.forward = MethodType(swin_attn_forward, module)
    if use_config_bits:
        # ===== 路径 A: 统一使用 cfg 配置的精度 =====
        layer_dict = random_create_dict(model)  # 仅用于获取层名列表
        print("\n" + "=" * 60)
        print("DEBUG: 使用 cfg 统一精度分配 (--use-config-bits)")
        print(f"  w_bit={cfg.w_bit}, a_bit={cfg.a_bit}")
        print("=" * 60)
        for k in sorted(layer_dict.keys()):
            print(f"  {k:50s} → ({cfg.w_bit}, {cfg.a_bit})")
        print(f"  Total: {len(layer_dict)} layers")
        print("=" * 60 + "\n")
    else:
        # ===== 路径 B: 随机精度分配 (原有逻辑) =====
        layer_dict = random_create_dict(model)
        print("\n" + "=" * 60)
        print("DEBUG: random_create_dict 生成的精度分配")
        print("=" * 60)
        for k, v in sorted(layer_dict.items()):
            print(f"  {k:50s} → ({v[0]}, {v[1]})")
        print(f"  Total: {len(layer_dict)} layers")
        print("=" * 60 + "\n")
  
    # ===== END DEBUG =====

    module_dict={}
    for name, module in model.named_modules():
        module_dict[name] = module
        idx = name.rfind('.')
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            raise RuntimeError(f"father module {father_name} not found")

        if isinstance(module, nn.Conv2d):
            if use_config_bits:
                w_bit, a_bit = cfg.w_bit, cfg.a_bit
            else:
                w_bit, a_bit = layer_dict[name]
            idx = idx + 1 if idx != 0 else idx
            new_module = AsymmetricallyBatchingQuantConv2d(
                in_channels = module.in_channels, 
                out_channels = module.out_channels,
                kernel_size = module.kernel_size,
                stride = module.stride,
                mode = 'raw',
                w_bit = w_bit,
                a_bit = a_bit,
                calib_batch_size = cfg.calib_batch_size,
                search_round = cfg.search_round,
                eq_n = cfg.eq_n,
                fpcs = cfg.fpcs,
                steps = cfg.steps,
            )
            new_module.weight.data.copy_(module.weight.data)
            new_module.bias.data.copy_(module.bias.data)
            setattr(father_module, name[idx:], new_module)
        if isinstance(module, MatMul):
            idx = idx + 1 if idx != 0 else idx
            layer_type = 'matmul2' if 'matmul2' in name else 'matmul1'
            if use_config_bits:
                A_bit, B_bit = cfg.a_bit, cfg.w_bit
            else:
                A_bit, B_bit = layer_dict[name]
            matmul_kwargs = {
                'B_bit': B_bit,
                'mode': 'raw',
                'calib_batch_size': cfg.calib_batch_size,
                'search_round': cfg.search_round,
                'eq_n': cfg.eq_n,
                'head_channel_wise': cfg.matmul_head_channel_wise,
                'num_heads': father_module.num_heads,
                'fpcs': cfg.fpcs,
                'steps': cfg.steps,
            }
            if 'matmul2' in name:
                new_module = PostSoftmaxAsymmetricallyBatchingQuantMatMul(
                    A_bit = A_bit,
                    **matmul_kwargs,
                    quantizer = cfg.post_softmax_quantizer,
                )
            else:
                new_module = AsymmetricallyBatchingQuantMatMul(
                    A_bit = A_bit,
                    **matmul_kwargs
                )
            setattr(father_module, name[idx:], new_module)
        if isinstance(module, nn.Linear):
            if use_config_bits:
                w_bit, a_bit = cfg.w_bit, cfg.a_bit
            else:
                w_bit, a_bit = layer_dict[name]
            linear_kwargs = {
                'in_features': module.in_features,
                'out_features': module.out_features,
                'bias': module.bias is not None,
                'mode': 'raw',
                'w_bit': w_bit,
                'a_bit': a_bit,
                'calib_batch_size': cfg.calib_batch_size,
                'search_round': cfg.search_round,
                'eq_n': cfg.eq_n,
                'n_V': 3 if 'qkv' in name else 1,
                'fpcs': cfg.fpcs,
                'steps': cfg.steps,
            }
            idx = idx + 1 if idx != 0 else idx
            if w_bit == a_bit and reparam and ('qkv' in name or 'reduction' in name or 'fc1' in name):
                idxx = father_name.rfind('.')
                idxx = 0 if idxx == -1 else idxx
                grandfather_name = father_name[:idxx]
                if grandfather_name in module_dict:
                    grandfather_module = module_dict[grandfather_name]
                new_module = AsymmetricallyChannelWiseBatchingQuantLinear(
                    **linear_kwargs, 
                )
                if 'qkv' in name:
                    new_module.prev_layer = grandfather_module.norm1
                if 'fc1' in name:
                    new_module.prev_layer = grandfather_module.norm2
                if 'reduction' in name:
                    new_module.prev_layer = father_module.norm
            elif 'fc2' in name and False:
                if cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2']:
                    new_module = PostGeluLogBasedBatchingQuantLinear(
                        **linear_kwargs,
                        quantizer = cfg.post_gelu_quantizer,
                    )
                elif cfg.post_gelu_quantizer == 'ptq4vit':
                    new_module = PostGeluTwinUniformBatchingQuantLinear(
                        **linear_kwargs,
                    )
            else: 
                new_module = AsymmetricallyBatchingQuantLinear(
                    **linear_kwargs,
                )
            new_module.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                new_module.bias.data.copy_(module.bias.data)
            setattr(father_module, name[idx:], new_module)
    return model


def wrap_reparamed_modules_in_net(model):
    module_dict={}
    for name, module in model.named_modules():
        module_dict[name] = module
        idx = name.rfind('.')
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            raise RuntimeError(f"father module {father_name} not found")

        if isinstance(module, AsymmetricallyChannelWiseBatchingQuantLinear):
            idx = idx + 1 if idx != 0 else idx
            linear_kwargs = {
                'in_features': module.in_features,
                'out_features': module.out_features,
                'bias': module.bias is not None,
                'mode': module.mode,
                'w_bit': module.w_quantizer.n_bits,
                'a_bit': module.a_quantizer.n_bits,
                'calib_batch_size': module.calib_batch_size,
                'search_round': module.search_round,
                'eq_n': module.eq_n,
                'n_V': module.n_V,
                'fpcs': module.fpcs,
                'steps': module.steps,
            }
            new_module = AsymmetricallyBatchingQuantLinear(**linear_kwargs)
            new_module.load_state_dict(module.state_dict())
            new_module.calibrated = True
            new_module.a_quantizer.inited = True
            new_module.w_quantizer.inited = True
            setattr(father_module, name[idx:], new_module)
    return model
def print_quant_diagnostics(model, dataloader, device='cuda', max_batches=1):
    """
    打印每层量化诊断信息：bit-width, scale, zero_point, 输入/输出范围。
    在 validate 之前调用一次即可。
    """
    model.eval()

    # 确保所有模块是 quant_forward 模式
    for _, m in model.named_modules():
        if hasattr(m, 'mode'):
            m.mode = 'quant_forward'

    hooks = []
    results = {}

    def make_hook(name):
        def hook(module, inp, outp):
            x = inp[0].detach()
            info = {
                'input_min':  x.min().item(),
                'input_max':  x.max().item(),
                'output_min': outp.detach().min().item(),
                'output_max': outp.detach().max().item(),
            }
            # --- 权重量化器 ---
            if hasattr(module, 'w_quantizer'):
                info['w_bits'] = module.w_quantizer.n_bits
                info['w_scale'] = module.w_quantizer.scale.data.float().mean().item()
                zp = getattr(module.w_quantizer, 'zero_point', None)
                info['w_zp'] = zp.data.float().mean().item() if zp is not None else 0
            # --- 激活量化器 ---
            if hasattr(module, 'a_quantizer'):
                info['a_bits'] = module.a_quantizer.n_bits
                info['a_scale'] = module.a_quantizer.scale.data.float().mean().item()
                zp = getattr(module.a_quantizer, 'zero_point', None)
                info['a_zp'] = zp.data.float().mean().item() if zp is not None else 0
            # --- MatMul 的 A/B 量化器 ---
            if hasattr(module, 'A_quantizer'):
                info['A_bits'] = module.A_quantizer.n_bits
                info['B_bits'] = module.B_quantizer.n_bits
                info['A_scale'] = module.A_quantizer.scale.data.float().mean().item()
                info['B_scale'] = module.B_quantizer.scale.data.float().mean().item()

            results[name] = info
        return hook

    # 注册 hook
    for name, m in model.named_modules():
        if hasattr(m, 'calibrated') and m.calibrated:
            hooks.append(m.register_forward_hook(make_hook(name)))

    # 跑一批数据
    with torch.no_grad():
        for i, (inp, _) in enumerate(dataloader):
            if i >= max_batches:
                break
            _ = model(inp.to(device))

    for h in hooks:
        h.remove()

    # ---- 打印 ----
    print("\n" + "=" * 80)
    print("PER-MODULE QUANTIZATION DIAGNOSTICS")
    print("=" * 80)
    for name, d in sorted(results.items()):
        if 'w_bits' in d:   # Linear / Conv
            print(f"  [{d['w_bits']}w/{d['a_bits']}a] {name}")
            print(f"    w: scale={d['w_scale']:.4e}, zp={d['w_zp']:.1f}")
            print(f"    a: scale={d['a_scale']:.4e}, zp={d['a_zp']:.1f}")
        elif 'A_bits' in d:  # MatMul
            print(f"  [{d['A_bits']}A/{d['B_bits']}B] {name}")
            print(f"    A_scale={d['A_scale']:.4e}, B_scale={d['B_scale']:.4e}")
        print(f"    input : [{d['input_min']:.4f}, {d['input_max']:.4f}]")
        print(f"    output: [{d['output_min']:.4f}, {d['output_max']:.4f}]")
        print()
    print("=" * 80 + "\n")
    