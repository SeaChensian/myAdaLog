import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
from quant_layers import MinMaxQuantMatMul, MinMaxQuantConv2d, MinMaxQuantLinear


class QuantCalibrator:
    def __init__(self, model, calib_loader):
        self.model = model
        self.calib_loader = calib_loader
        
    def single_input_forward_hook(self, module, inp, outp):
        if module.tmp_input is None:
            module.tmp_input = []
        module.tmp_input.append(inp[0].cpu().detach())
        
    def double_input_forward_hook(self, module, inp, outp):
        if module.tmp_input is None:
            module.tmp_input = [[],[]]
        module.tmp_input[0].append(inp[0].cpu().detach())
        module.tmp_input[1].append(inp[1].cpu().detach())
    
    def outp_forward_hook(self, module, inp, outp):
        if module.tmp_out is None:
            module.tmp_out = []
        module.tmp_out.append(outp.cpu().detach())

    def batching_quant_calib(self, fp32_baseline=None):
        device = next(self.model.parameters()).device
        total = sum(1 for name, module in self.model.named_modules() if hasattr(module, 'calibrated') and not module.calibrated)
        input_info={}
        scale_zp_info={}
        with tqdm(total=total) as progress_bar:
            for name, module in self.model.named_modules():
                if not hasattr(module, 'calibrated') or module.calibrated:
                    continue
                progress_bar.set_description(f"calibrating {name}")
                hooks = []
                hooks.append(module.register_forward_hook(self.outp_forward_hook))
                if isinstance(module, MinMaxQuantLinear) or isinstance(module, MinMaxQuantConv2d):
                    hooks.append(module.register_forward_hook(self.single_input_forward_hook))
                if isinstance(module, MinMaxQuantMatMul):
                    hooks.append(module.register_forward_hook(self.double_input_forward_hook))
                with torch.no_grad():
                    for i, (inp, target) in enumerate(self.calib_loader):
                        inp = inp.to(device)
                        _ = self.model(inp)
                module.raw_out = torch.cat(module.tmp_out, dim=0)
                if isinstance(module, MinMaxQuantLinear) or isinstance(module, MinMaxQuantConv2d):
                    module.raw_input = torch.cat(module.tmp_input, dim=0)
                if isinstance(module, MinMaxQuantMatMul):
                    module.raw_input = [torch.cat(_, dim=0) for _ in module.tmp_input]
                for hook in hooks:
                    hook.remove()
                module.tmp_input = module.tmp_out = None
                if isinstance(module, MinMaxQuantMatMul):
                    # MatMul: [input_A, input_B]
                    input_info[name] = (
                        module.raw_input[0],  # A 矩阵
                        module.raw_input[1],  # B 矩阵
                    )
                else:
                    # Linear/Conv: [input, weight]
                    input_info[name] = (
                        module.raw_input,          # 输入激活
                        module.weight.data.clone(), # 权重
                    )
                
                with torch.no_grad():
                    module.hyperparameter_searching()
                    s_info = {}
                    for qname in ['w_quantizer', 'a_quantizer']:
                        if hasattr(module, qname):
                            q = getattr(module, qname)
                            s_info[qname] = {
                                'bits': q.n_bits,
                                'scale': q.scale.data.float().mean().item(),
                                'zp': (q.zero_point.data.float().mean().item()
                                       if hasattr(q, 'zero_point') else 0),
                            }
                    for qname in ['A_quantizer', 'B_quantizer']:
                        if hasattr(module, qname):
                            q = getattr(module, qname)
                            s_info[qname] = {
                                'bits': q.n_bits,
                                'scale': q.scale.data.float().mean().item(),
                            }
                    scale_zp_info[name] = s_info
                    if hasattr(module, 'prev_layer') and module.prev_layer is not None:
                      progress_bar.set_description(f"reparaming {name}")
                      module.reparam()
                progress_bar.update()
        for name, module in self.model.named_modules():
            if hasattr(module, 'mode'):
                module.mode = "quant_forward"
                quant_info = {}

        # 6a. 注册 forward hook 收集量化输入
        hooks = []
        def _quant_input_hook(name):
            def hook(module, inp, outp):
                # inp[0] 已经是前一层量化后的输出
                quant_info.setdefault(name, {})['input'] = inp[0].detach().cpu()
                quant_info[name]['output'] = outp.detach().cpu()
            return hook

        for name, m in self.model.named_modules():
            if hasattr(m, 'calibrated') and m.calibrated:
                hooks.append(m.register_forward_hook(_quant_input_hook(name)))

        with torch.no_grad():
            for inp, _ in self.calib_loader:
                _ = self.model(inp.to(device))
                break

        for h in hooks:
            h.remove()

        # 6b. 获取量化后的权重 (直接调 quant_weight_bias)
        for name, m in self.model.named_modules():
            if hasattr(m, 'calibrated') and m.calibrated:
                if hasattr(m, 'quant_weight_bias'):
                    w_quant, _ = m.quant_weight_bias()
                    quant_info.setdefault(name, {})['weight'] = w_quant.detach().cpu()

        # ===== 7. 打印对比 =====
        self._print_diag(input_info, scale_zp_info, quant_info, fp32_baseline)
        
    def _print_diag(self, input_info, scale_zp_info, quant_info, fp32_baseline=None):
        print("\n" + "=" * 100)
        print("PER-MODULE DIAGNOSTICS (raw vs quant)")
        print("=" * 100)

        for name in sorted(input_info.keys()):
            inp_raw = input_info[name]
            s = scale_zp_info.get(name, {})
            q = quant_info.get(name, {})

            # 类型标签
            if 'w_quantizer' in s:
                tag = f"[{s['w_quantizer']['bits']}w/{s['a_quantizer']['bits']}a]"
            else:
                tag = f"[{s.get('A_quantizer',{}).get('bits','?')}A/{s.get('B_quantizer',{}).get('bits','?')}B]"

            print(f"\n{tag} {name}")
            print(f"  {'─'*80}")

            if isinstance(inp_raw, tuple) and len(inp_raw) == 2:
                t0, t1 = inp_raw[0].float(), inp_raw[1].float()

                if 'A_quantizer' in s:  # MatMul
                    print(f"  raw  A: [{t0.min():.4f}, {t0.max():.4f}] mean={t0.mean():.4f}")
                    print(f"  raw  B: [{t1.min():.4f}, {t1.max():.4f}] mean={t1.mean():.4f}")
                    if 'input' in q:
                        qi = q['input'].float()
                        print(f"  quant A input: [{qi.min():.4f}, {qi.max():.4f}] mean={qi.mean():.4f}")
                else:  # Linear/Conv
                    print(f"  raw  input:  [{t0.min():.4f}, {t0.max():.4f}] mean={t0.mean():.4f}")
                    print(f"  raw  weight: [{t1.min():.4f}, {t1.max():.4f}] mean={t1.mean():.4f}")
                    if 'input' in q:
                        qi = q['input'].float()
                        print(f"  quant input:  [{qi.min():.4f}, {qi.max():.4f}] mean={qi.mean():.4f}")
                    if 'weight' in q:
                        qw = q['weight'].float()
                        print(f"  quant weight: [{qw.min():.4f}, {qw.max():.4f}] mean={qw.mean():.4f}")
                    if fp32_baseline is not None:
                        fp = fp32_baseline.get(name)
                        if fp:
                            if 'input' in fp:
                                fpi = fp['input'].float()
                                print(f"  fp32  input:  [{fpi.min():.4f}, {fpi.max():.4f}] mean={fpi.mean():.4f}")
                            if 'weight' in fp:
                                fpw = fp['weight'].float()
                                print(f"  fp32  weight: [{fpw.min():.4f}, {fpw.max():.4f}] mean={fpw.mean():.4f}")

            # 输出对比
            if 'output' in q:
                qo = q['output'].float()
                print(f"  quant output: [{qo.min():.4f}, {qo.max():.4f}] mean={qo.mean():.4f}")
            if fp32_baseline is not None:
                fp = fp32_baseline.get(name)
                if fp and 'output' in fp:
                    fpo = fp['output'].float()
                    print(f"  fp32  output: [{fpo.min():.4f}, {fpo.max():.4f}] mean={fpo.mean():.4f}")

            # Scale / ZP
            for qname, qinfo in s.items():
                zp_str = f", zp={qinfo.get('zp',0):.4e}" if 'zp' in qinfo else ""
                print(f"  {qname}: bits={qinfo['bits']}, scale={qinfo['scale']:.4e}{zp_str}")

        print("=" * 100 + "\n")
def collect_fp32_baseline(model, calib_loader, device='cuda'):
        model.eval()
        fp32_info = {}
        hooks = []

        def _hook(name):
            def hook(module, inp, outp):
                info = {
                    'input': inp[0].detach().cpu(),
                    'output': outp.detach().cpu(),
                }
                if hasattr(module, 'weight') and module.weight is not None:
                    info['weight'] = module.weight.data.clone().cpu()
                fp32_info[name] = info
            return hook

    # hook 所有 nn.Linear 和 nn.Conv2d（原始模型没有 MatMul，Attention 内部是直接 @ 运算）
        import torch.nn as nn
        for name, m in model.named_modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                hooks.append(m.register_forward_hook(_hook(name)))

        with torch.no_grad():
            for inp, _ in calib_loader:
                _ = model(inp.to(device))

        for h in hooks:
            h.remove()

        return fp32_info