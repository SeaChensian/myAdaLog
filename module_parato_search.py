import argparse

import os

import sys






def get_args_parser():
	parser = argparse.ArgumentParser("Module Pareto Search")
	parser.add_argument("--seed", type=int, default=5)
	parser.add_argument("--model", default="vit_base",
		choices=["vit_tiny", "vit_small", "vit_base", "vit_large",
			"deit_tiny", "deit_small", "deit_base",
			"swin_tiny", "swin_small", "swin_base", "swin_base_384"])
	parser.add_argument("--config", type=str, default="./configs/4bit.py")
	parser.add_argument("--dataset", type=str, default="/data1/czx/timmvit/")
	parser.add_argument("--calib-size", type=int, default=32)
	parser.add_argument("--calib-batch-size", type=int, default=16)
	parser.add_argument("--eq-n", type=int, default=64)
	parser.add_argument("--search-round", type=int, default=1)
	parser.add_argument("--search-steps", type=int, default=3)
	parser.add_argument("--num-workers", type=int, default=4)
	parser.add_argument("--bit-candidates", type=str, default="8,4,2")
	parser.add_argument("--max-modules", type=int, default=0)
	parser.add_argument("--output", type=str, default="./checkpoints/mixed_precision/module_pareto_search_results.json")
	parser.add_argument("--device", type=str, default="cuda")
	return parser
if __name__ == "__main__":
	parser = get_args_parser()
	args = parser.parse_args()

	# 2. **关键：在 import torch 之前设置环境变量**
	if args.device.startswith("cuda:"):
		gpu_id = args.device.split(":")[1]
		os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
		print(f"[INFO] 已设置 CUDA_VISIBLE_DEVICES={gpu_id}")
		args.device = "cuda:0"
import copy
import importlib
import json
import random

import numpy as np
import timm
import torch
from tqdm import tqdm

from quant_layers import MinMaxQuantConv2d, MinMaxQuantLinear, MinMaxQuantMatMul
from utils.datasets import ViTImageNetLoaderGenerator
from utils.wrap_net import wrap_modules_in_net
QUANT_MODULE_TYPES = (MinMaxQuantLinear, MinMaxQuantConv2d, MinMaxQuantMatMul)


def seed_all(seed: int) -> None:
	os.environ["PYTHONHASHSEED"] = str(seed)
	os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)

	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False
	try:
		torch.use_deterministic_algorithms(True, warn_only=True)
	except Exception:
		pass
def load_cfg(config_path: str):
	dir_path = os.path.dirname(os.path.abspath(config_path))
	if dir_path not in sys.path:
		sys.path.append(dir_path)
	module_name = os.path.splitext(os.path.basename(config_path))[0]
	imported_module = importlib.import_module(module_name)
	Config = getattr(imported_module, "Config")
	return Config()


def build_raw_model(model_name: str):
	model_zoo = {
		"vit_tiny": "vit_tiny_patch16_224",
		"vit_small": "vit_small_patch16_224",
		"vit_base": "vit_base_patch16_224",
		"vit_large": "vit_large_patch16_224",
		"deit_tiny": "deit_tiny_patch16_224",
		"deit_small": "deit_small_patch16_224",
		"deit_base": "deit_base_patch16_224",
		"swin_tiny": "swin_tiny_patch4_window7_224",
		"swin_small": "swin_small_patch4_window7_224",
		"swin_base": "swin_base_patch4_window7_224",
		"swin_base_384": "swin_base_patch4_window12_384",
	}
	arch = model_zoo[model_name]
	ckpt_path = f"./checkpoints/vit_raw/{arch}.pth"
	try:
		model = timm.create_model(arch, checkpoint_path=ckpt_path)
	except Exception:
		model = timm.create_model(arch, pretrained=True)
	model.eval()
	return model


def build_quant_model(raw_model: torch.nn.Module, cfg, device: torch.device):
	model = copy.deepcopy(raw_model)
	model = wrap_modules_in_net(model, cfg, reparam=False)
	model.to(device)
	model.eval()
	return model


def parse_bit_candidates(bit_candidates: str):
	bits = []
	for token in bit_candidates.split(","):
		bits.append(int(token))
	return bits


def run_module_search(quant_model: torch.nn.Module, args):
	device = next(quant_model.parameters()).device
	bit_candidates = parse_bit_candidates(args.bit_candidates)
	generator = ViTImageNetLoaderGenerator(
		args.dataset,
		args.calib_batch_size,
		args.num_workers,
		kwargs={"model": quant_model},
	)
	calib_loader = generator.calib_loader(
		num=args.calib_size,
		batch_size=args.calib_batch_size,
		seed=args.seed,
		in_memory=True,
	)
	batches = [(x, y) for x, y in calib_loader]

	quant_modules = []
	for name, module in quant_model.named_modules():
		if isinstance(module, QUANT_MODULE_TYPES):
			quant_modules.append((name, module))
	if args.max_modules > 0:
		quant_modules = quant_modules[:args.max_modules]

	def _set_all_raw_mode():
		for _, module in quant_modules:
			module.mode = "raw"

	@torch.no_grad()
	def _eval_top1(model):
		correct = 0
		total = 0
		for x_cpu, y_cpu in batches:
			x = x_cpu.to(device, non_blocking=True)
			y = y_cpu.to(device, non_blocking=True)
			pred = model(x).argmax(dim=1)
			correct += (pred == y).sum().item()
			total += y.numel()
		return 100.0 * correct / max(total, 1)

	_set_all_raw_mode()
	fp_acc = _eval_top1(quant_model)

	results = {
		"meta": {
			"model": args.model,
			"seed": args.seed,
			"dataset": args.dataset,
			"calib_size": args.calib_size,
			"calib_batch_size": args.calib_batch_size,
			"bit_candidates": bit_candidates,
			"pareto_objectives": ["rel_l2", "model_size_proxy"],
			"model_size_proxy": "bit_left + bit_right",
		},
		"fp32_baseline": {
			"acc1": float(fp_acc),
		},
		"module_results": {},
	}

	def _set_quantizer_bits(q, n_bits: int):
		q.n_bits = int(n_bits)
		q.n_levels = 2 ** (q.n_bits - 1)
		if hasattr(q, "table1"):
			q.table1 = torch.zeros((q.n_levels * 2), device=q.table1.device)
		if hasattr(q, "table2"):
			q.table2 = torch.zeros((q.n_levels * 2), device=q.table2.device)
		if hasattr(q, "update_table"):
			q.update_table()
		if hasattr(q, "inited"):
			q.inited = False

	def _apply_single_module_config(target_name: str, bit_left: int, bit_right: int):
		for name, module in quant_modules:
			if name != target_name:
				module.mode = "raw"
				continue
			if hasattr(module, "w_quantizer") and hasattr(module, "a_quantizer"):
				_apply_labels = ("w", "a")
				_set_quantizer_bits(module.w_quantizer, bit_left)
				_set_quantizer_bits(module.a_quantizer, bit_right)
			elif hasattr(module, "A_quantizer") and hasattr(module, "B_quantizer"):
				_apply_labels = ("A", "B")
				_set_quantizer_bits(module.A_quantizer, bit_left)
				_set_quantizer_bits(module.B_quantizer, bit_right)
			else:
				raise RuntimeError(f"Unsupported quant module type: {type(module).__name__}")
			module.mode = "quant_forward"
			return _apply_labels
		raise RuntimeError(f"Target module not found: {target_name}")

	def _set_single_module_quant_mode_only(target_name: str):
		for name, module in quant_modules:
			module.mode = "quant_forward" if name == target_name else "raw"

	def _dominates(lhs: dict, rhs: dict, eps: float = 1e-12) -> bool:
		# Minimize rel_l2 and model_size_proxy.
		lhs_l2, lhs_size = lhs["rel_l2"], lhs["model_size_proxy"]
		rhs_l2, rhs_size = rhs["rel_l2"], rhs["model_size_proxy"]
		no_worse = (lhs_l2 <= rhs_l2 + eps) and (lhs_size <= rhs_size + eps)
		strictly_better = (lhs_l2 < rhs_l2 - eps) or (lhs_size < rhs_size - eps)
		return no_worse and strictly_better

	def _extract_module_pareto_front(module_results: dict):
		items = []
		for bit_config_key, metrics in module_results.items():
			items.append({
				"bit_config": bit_config_key,
				"rel_l2": float(metrics["rel_l2"]),
				"model_size_proxy": float(metrics["model_size_proxy"]),
			})

		pareto_front = []
		for i, cand in enumerate(items):
			dominated = False
			for j, other in enumerate(items):
				if i == j:
					continue
				if _dominates(other, cand):
					dominated = True
					break
			if not dominated:
				pareto_front.append(cand)

		pareto_front.sort(key=lambda x: (x["model_size_proxy"], x["rel_l2"], x["bit_config"]))
		return pareto_front

	@torch.no_grad()
	def _build_raw_output_cache():
		# Cache each quant module's raw-mode outputs once and reuse for rel_l2.
		cached_outs = {name: [] for name, _ in quant_modules}
		hooks = []

		def _make_hook(module_name):
			def _hook(_, __, outp):
				cached_outs[module_name].append(outp.detach().float().cpu())
			return _hook

		for name, module in quant_modules:
			hooks.append(module.register_forward_hook(_make_hook(name)))

		_set_all_raw_mode()
		for x_cpu, _ in batches:
			x = x_cpu.to(device, non_blocking=True)
			_ = quant_model(x)

		for h in hooks:
			h.remove()

		raw_cache = {}
		for name, outs in cached_outs.items():
			if len(outs) == 0:
				raise RuntimeError(f"No cached raw outputs for module: {name}")
			raw_cache[name] = torch.cat([x.reshape(-1) for x in outs], dim=0)
		return raw_cache

	raw_output_cache = _build_raw_output_cache()



	@torch.no_grad()
	def _capture_module_outputs(module):
		outs = []
		def _hook(_, __, outp):
			outs.append(outp.detach().float().cpu())
		h = module.register_forward_hook(_hook)
		for x_cpu, _ in batches:
			x = x_cpu.to(device, non_blocking=True)
			_ = quant_model(x)
		h.remove()
		return outs

	@torch.no_grad()
	def _collect_raw_io_for_calib(module):
		tmp_out = []
		if isinstance(module, MinMaxQuantMatMul):
			tmp_input = [[], []]
		else:
			tmp_input = []

		def _out_hook(_, __, outp):
			tmp_out.append(outp.detach().cpu())

		def _single_in_hook(_, inp, __):
			tmp_input.append(inp[0].detach().cpu())

		def _double_in_hook(_, inp, __):
			tmp_input[0].append(inp[0].detach().cpu())
			tmp_input[1].append(inp[1].detach().cpu())

		hooks = [module.register_forward_hook(_out_hook)]
		if isinstance(module, MinMaxQuantMatMul):
			hooks.append(module.register_forward_hook(_double_in_hook))
		else:
			hooks.append(module.register_forward_hook(_single_in_hook))

		_set_all_raw_mode()
		for x_cpu, _ in batches:
			x = x_cpu.to(device, non_blocking=True)
			_ = quant_model(x)

		for h in hooks:
			h.remove()

		module.raw_out = torch.cat(tmp_out, dim=0)
		if isinstance(module, MinMaxQuantMatMul):
			module.raw_input = [torch.cat(tmp_input[0], dim=0), torch.cat(tmp_input[1], dim=0)]
		else:
			module.raw_input = torch.cat(tmp_input, dim=0)

	for module_name, module in tqdm(quant_modules, desc="Module search"):
		module_info = {
			"module_type": type(module).__name__,
			"results": {},
			"pareto_front": [],
		}
		for bit_left in bit_candidates:
			for bit_right in bit_candidates:
				left_label, right_label = _apply_single_module_config(module_name, bit_left, bit_right)

				module.calibrated = False
				_collect_raw_io_for_calib(module)
				module.hyperparameter_searching()
				if hasattr(module, "prev_layer") and getattr(module, "prev_layer") is not None and hasattr(module, "reparam"):
					module.reparam()

				_set_single_module_quant_mode_only(module_name)
				quant_outs = _capture_module_outputs(module)

				quant_flat = torch.cat([x.reshape(-1) for x in quant_outs], dim=0)
				raw_flat = raw_output_cache[module_name]
				if quant_flat.numel() != raw_flat.numel():
					raise RuntimeError(
						f"Output size mismatch for {module_name}: "
						f"quant={quant_flat.numel()}, raw={raw_flat.numel()}"
					)
				rel_l2 = torch.linalg.vector_norm(quant_flat - raw_flat) / (torch.linalg.vector_norm(raw_flat) + 1e-12)

				bit_config_key = f"{left_label}{bit_left}_{right_label}{bit_right}"
				module_info["results"][bit_config_key] = {
					"rel_l2": float(rel_l2.item()),
					"model_size_proxy": float(bit_left + bit_right),
				}
				if device.type == "cuda":
					torch.cuda.empty_cache()
		module_info["pareto_front"] = _extract_module_pareto_front(module_info["results"])
		results["module_results"][module_name] = module_info

	return results


def save_results(results: dict, output_path: str):
	output_dir = os.path.dirname(output_path)
	if output_dir:
		os.makedirs(output_dir, exist_ok=True)
	with open(output_path, "w", encoding="utf-8") as f:
		json.dump(results, f, indent=2)


if __name__ == "__main__":
	# 这里的 args 已经在上面解析过了，环境变量也设置好了
	seed_all(args.seed)
	device = torch.device(args.device)

	# 验证一下是否真的生效
	print(f"[INFO] PyTorch 可见 GPU 数量: {torch.cuda.device_count()}")
	if torch.cuda.is_available():
		print(f"[INFO] 当前使用 GPU: {torch.cuda.get_device_name(0)}")

	cfg = load_cfg(args.config)
	cfg.calib_size = args.calib_size
	cfg.calib_batch_size = args.calib_batch_size
	cfg.eq_n = args.eq_n
	cfg.search_round = args.search_round
	cfg.steps = args.search_steps

	raw_model = build_raw_model(args.model)
	quant_model = build_quant_model(raw_model, cfg, device)
	del raw_model
	if device.type == "cuda":
		torch.cuda.empty_cache()
	results = run_module_search(quant_model, args)
	save_results(results, args.output)

	print(f"Seed fixed to {args.seed}")
	print(f"Raw model ready: {args.model}")
	print("Quant model created by wrap_modules_in_net")
	print(f"Search cfg: calib_batch={cfg.calib_batch_size}, eq_n={cfg.eq_n}, search_round={cfg.search_round}, steps={cfg.steps}")
	print(f"FP32 baseline acc@1 on {args.calib_size} calib samples: {results['fp32_baseline']['acc1']:.4f}")
	print(f"Saved module search results to: {args.output}")
    