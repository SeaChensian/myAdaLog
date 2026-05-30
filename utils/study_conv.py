import torch
import torch.nn as nn
import torch.nn.functional as F

from quantizers.uniform import UniformQuantizer


class MinMaxQuantConv2d(nn.Conv2d):
	def __init__(self,
				 in_channels: int,
				 out_channels: int,
				 kernel_size,
				 stride=1,
				 padding=0,
				 dilation=1,
				 groups: int = 1,
				 bias: bool = True,
				 padding_mode: str = "zeros",
				 mode="raw",
				 w_bit=8,
				 a_bit=8,
				 calib_batch_size=32):
		super().__init__(
			in_channels,
			out_channels,
			kernel_size,
			stride=stride,
			padding=padding,
			dilation=dilation,
			groups=groups,
			bias=bias,
			padding_mode=padding_mode,
		)
		self.mode = mode
		self.calib_batch_size = calib_batch_size

		self.w_quantizer = UniformQuantizer(n_bits=w_bit, symmetric=True, channel_wise=True)
		self.a_quantizer = UniformQuantizer(n_bits=a_bit, symmetric=True, channel_wise=False)
		self.w_quantizer.scale = nn.Parameter(torch.zeros((out_channels, 1)))
		self.a_quantizer.scale = nn.Parameter(torch.zeros((1, 1, 1, 1)))

		self.raw_input = None
		self.tmp_input = None
		self.calibrated = False

	def forward(self, x):
		if self.mode == "raw":
			out = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
		elif self.mode == "quant_forward":
			out = self.quant_forward(x)
		elif self.mode == "debug_only_quant_weight":
			out = self.debug_only_quant_weight(x)
		elif self.mode == "debug_only_quant_act":
			out = self.debug_only_quant_act(x)
		else:
			raise NotImplementedError
		return out

	def quant_weight_bias(self):
		oc, ic, kh, kw = self.weight.data.shape
		w_sim = self.w_quantizer(self.weight.view(oc, -1)).view(oc, ic, kh, kw)
		return w_sim, self.bias if self.bias is not None else None

	def quant_input(self, x):
		return self.a_quantizer(x)

	def quant_forward(self, x):
		assert self.calibrated, f"Module should be calibrated before run quant_forward for {self}"
		w_sim, bias_sim = self.quant_weight_bias()
		x_sim = self.quant_input(x)
		return F.conv2d(x_sim, w_sim, bias_sim, self.stride, self.padding, self.dilation, self.groups)

	def debug_only_quant_weight(self, x):
		w_sim, bias_sim = self.quant_weight_bias()
		return F.conv2d(x, w_sim, bias_sim, self.stride, self.padding, self.dilation, self.groups)

	def debug_only_quant_act(self, x):
		x_sim = self.quant_input(x)
		return F.conv2d(x_sim, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

	def _initialize_weight_scale(self):
		oc = self.weight.shape[0]
		w_view = self.weight.view(oc, -1)
		scale = w_view.abs().amax(dim=1, keepdim=True) / (self.w_quantizer.n_levels - 0.5)
		self.w_quantizer.scale.data.copy_(scale)
		self.w_quantizer.inited = True

	def _initialize_activation_scale(self):
		device = self.weight.device
		max_val = None
		for b_st in range(0, self.raw_input.shape[0], self.calib_batch_size):
			b_ed = min(self.raw_input.shape[0], b_st + self.calib_batch_size)
			x_ = self.raw_input[b_st:b_ed].to(device)
			cur = x_.abs().amax()
			max_val = cur if max_val is None else torch.maximum(max_val, cur)
		scale = max_val / (self.a_quantizer.n_levels - 0.5)
		self.a_quantizer.scale.data.copy_(scale.view(1, 1, 1, 1))
		self.a_quantizer.inited = True


class PTQSLBatchingQuantConv2d(MinMaxQuantConv2d):
	pass


class AsymmetricallyBatchingQuantConv2d(MinMaxQuantConv2d):
	def __init__(self,
				 in_channels: int,
				 out_channels: int,
				 kernel_size,
				 stride=1,
				 padding=0,
				 dilation=1,
				 groups: int = 1,
				 bias: bool = True,
				 padding_mode: str = "zeros",
				 mode="raw",
				 w_bit=8,
				 a_bit=8,
				 calib_batch_size=32):
		super().__init__(
			in_channels,
			out_channels,
			kernel_size,
			stride=stride,
			padding=padding,
			dilation=dilation,
			groups=groups,
			bias=bias,
			padding_mode=padding_mode,
			mode=mode,
			w_bit=w_bit,
			a_bit=a_bit,
			calib_batch_size=calib_batch_size,
		)
		self.w_quantizer = UniformQuantizer(n_bits=w_bit, symmetric=False, channel_wise=True)
		self.a_quantizer = UniformQuantizer(n_bits=a_bit, symmetric=False, channel_wise=False)
		self.w_quantizer.scale = nn.Parameter(torch.zeros((out_channels, 1)))
		self.w_quantizer.zero_point = nn.Parameter(torch.zeros((out_channels, 1)))
		self.a_quantizer.scale = nn.Parameter(torch.zeros((1, 1, 1, 1)))
		self.a_quantizer.zero_point = nn.Parameter(torch.zeros((1, 1, 1, 1)))

	def _initialize_weight_scale(self):
		oc = self.weight.shape[0]
		w_view = self.weight.view(oc, -1)
		w_min = w_view.amin(dim=1, keepdim=True)
		w_max = w_view.amax(dim=1, keepdim=True)
		eps = 1e-8
		scale = (w_max - w_min) / (2 * self.w_quantizer.n_levels - 1)
		scale = torch.clamp(scale, min=eps)
		self.w_quantizer.scale.data.copy_(scale)
		self.w_quantizer.zero_point.data.copy_(-w_min / scale)
		self.w_quantizer.inited = True

	def _initialize_activation_scale(self):
		device = self.weight.device
		min_val, max_val = None, None
		for b_st in range(0, self.raw_input.shape[0], self.calib_batch_size):
			b_ed = min(self.raw_input.shape[0], b_st + self.calib_batch_size)
			x_ = self.raw_input[b_st:b_ed].to(device)
			cur_min = x_.amin()
			cur_max = x_.amax()
			min_val = cur_min if min_val is None else torch.minimum(min_val, cur_min)
			max_val = cur_max if max_val is None else torch.maximum(max_val, cur_max)
		min_val = min_val.view(1, 1, 1, 1)
		max_val = max_val.view(1, 1, 1, 1)
		eps = 1e-8
		scale = (max_val - min_val) / (2 * self.a_quantizer.n_levels - 1)
		scale = torch.clamp(scale, min=eps)
		self.a_quantizer.scale.data.copy_(scale)
		self.a_quantizer.zero_point.data.copy_(-min_val / scale)
		self.a_quantizer.inited = True
