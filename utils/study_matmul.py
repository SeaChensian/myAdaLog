import torch
from torch import nn

from quantizers.uniform import UniformQuantizer
from quantizers.logarithm import AdaLogQuantizer, Log2Quantizer, LogSqrt2Quantizer


class MinMaxQuantMatMul(nn.Module):
	def __init__(self,
				 A_bit=8,
				 B_bit=8,
				 mode="raw",
				 calib_batch_size=32,
				 head_channel_wise=False,
				 num_heads=1):
		super().__init__()
		self.mode = mode
		self.calib_batch_size = calib_batch_size
		self.head_channel_wise = head_channel_wise
		self.num_heads = num_heads

		self.A_quantizer = UniformQuantizer(n_bits=A_bit, symmetric=True, channel_wise=head_channel_wise)
		self.B_quantizer = UniformQuantizer(n_bits=B_bit, symmetric=True, channel_wise=head_channel_wise)

		target_shape = (1, num_heads, 1, 1) if head_channel_wise else (1, 1, 1, 1)
		self.A_quantizer.scale = nn.Parameter(torch.zeros(*target_shape))
		self.B_quantizer.scale = nn.Parameter(torch.zeros(*target_shape))

		self.raw_input = None
		self.tmp_input = None
		self.calibrated = False

	def forward(self, A, B):
		if self.mode == "raw":
			out = A @ B
		elif self.mode == "quant_forward":
			out = self.quant_forward(A, B)
		else:
			raise NotImplementedError
		return out

	def quant_input_A(self, x):
		return self.A_quantizer(x)

	def quant_input_B(self, x):
		return self.B_quantizer(x)

	def quant_forward(self, A, B):
		assert self.calibrated, f"Module should be calibrated before run quant_forward for {self}"
		return self.quant_input_A(A) @ self.quant_input_B(B)

	def _max_abs(self, x):
		device = self.A_quantizer.scale.device
		if self.head_channel_wise:
			max_val = None
			reduce_dims = [0] + list(range(2, x.ndim))
			for b_st in range(0, x.shape[0], self.calib_batch_size):
				b_ed = min(x.shape[0], b_st + self.calib_batch_size)
				x_ = x[b_st:b_ed].to(device)
				cur = x_.abs().amax(dim=reduce_dims, keepdim=True)
				max_val = cur if max_val is None else torch.maximum(max_val, cur)
			return max_val

		max_val = None
		for b_st in range(0, x.shape[0], self.calib_batch_size):
			b_ed = min(x.shape[0], b_st + self.calib_batch_size)
			x_ = x[b_st:b_ed].to(device)
			cur = x_.abs().amax()
			max_val = cur if max_val is None else torch.maximum(max_val, cur)
		return max_val.view(1, 1, 1, 1)

	def _initialize_activation_scale(self):
		A = self.raw_input[0]
		B = self.raw_input[1]

		A_max = self._max_abs(A)
		B_max = self._max_abs(B)

		self.A_quantizer.scale.data.copy_(A_max / (self.A_quantizer.n_levels - 0.5))
		self.B_quantizer.scale.data.copy_(B_max / (self.B_quantizer.n_levels - 0.5))
		self.A_quantizer.inited = True
		self.B_quantizer.inited = True


class PTQSLBatchingQuantMatMul(MinMaxQuantMatMul):
	pass


class AsymmetricallyBatchingQuantMatMul(nn.Module):
	def __init__(self,
				 A_bit=8,
				 B_bit=8,
				 mode="raw",
				 calib_batch_size=32,
				 head_channel_wise=True,
				 num_heads=12):
		super().__init__()
		self.mode = mode
		self.calib_batch_size = calib_batch_size
		self.head_channel_wise = head_channel_wise
		self.num_heads = num_heads

		self.A_quantizer = UniformQuantizer(n_bits=A_bit, symmetric=False, channel_wise=head_channel_wise)
		self.B_quantizer = UniformQuantizer(n_bits=B_bit, symmetric=False, channel_wise=head_channel_wise)

		target_shape = (1, num_heads, 1, 1) if head_channel_wise else (1, 1, 1, 1)
		self.A_quantizer.scale = nn.Parameter(torch.zeros(*target_shape))
		self.B_quantizer.scale = nn.Parameter(torch.zeros(*target_shape))
		self.A_quantizer.zero_point = nn.Parameter(torch.zeros(*target_shape))
		self.B_quantizer.zero_point = nn.Parameter(torch.zeros(*target_shape))

		self.raw_input = None
		self.tmp_input = None
		self.calibrated = False

	def forward(self, A, B):
		if self.mode == "raw":
			out = A @ B
		elif self.mode == "quant_forward":
			out = self.quant_forward(A, B)
		else:
			raise NotImplementedError
		return out

	def quant_input_A(self, x):
		return self.A_quantizer(x)

	def quant_input_B(self, x):
		return self.B_quantizer(x)

	def quant_forward(self, A, B):
		assert self.calibrated, f"Module should be calibrated before run quant_forward for {self}"
		return self.quant_input_A(A) @ self.quant_input_B(B)

	def _min_max(self, x):
		device = self.A_quantizer.scale.device
		if self.head_channel_wise:
			min_val, max_val = None, None
			reduce_dims = [0] + list(range(2, x.ndim))
			for b_st in range(0, x.shape[0], self.calib_batch_size):
				b_ed = min(x.shape[0], b_st + self.calib_batch_size)
				x_ = x[b_st:b_ed].to(device)
				cur_min = x_.amin(dim=reduce_dims, keepdim=True)
				cur_max = x_.amax(dim=reduce_dims, keepdim=True)
				min_val = cur_min if min_val is None else torch.minimum(min_val, cur_min)
				max_val = cur_max if max_val is None else torch.maximum(max_val, cur_max)
			return min_val, max_val

		min_val, max_val = None, None
		for b_st in range(0, x.shape[0], self.calib_batch_size):
			b_ed = min(x.shape[0], b_st + self.calib_batch_size)
			x_ = x[b_st:b_ed].to(device)
			cur_min = x_.amin()
			cur_max = x_.amax()
			min_val = cur_min if min_val is None else torch.minimum(min_val, cur_min)
			max_val = cur_max if max_val is None else torch.maximum(max_val, cur_max)
		return min_val.view(1, 1, 1, 1), max_val.view(1, 1, 1, 1)

	def _initialize_activation_scale(self):
		A = self.raw_input[0]
		B = self.raw_input[1]
		A_min, A_max = self._min_max(A)
		B_min, B_max = self._min_max(B)

		eps = 1e-8
		A_scale = (A_max - A_min) / (2 * self.A_quantizer.n_levels - 1)
		B_scale = (B_max - B_min) / (2 * self.B_quantizer.n_levels - 1)
		A_scale = torch.clamp(A_scale, min=eps)
		B_scale = torch.clamp(B_scale, min=eps)

		self.A_quantizer.scale.data.copy_(A_scale)
		self.B_quantizer.scale.data.copy_(B_scale)
		self.A_quantizer.zero_point.data.copy_(-A_min / A_scale)
		self.B_quantizer.zero_point.data.copy_(-B_min / B_scale)
		self.A_quantizer.inited = True
		self.B_quantizer.inited = True


class PostSoftmaxAsymmetricallyBatchingQuantMatMul(AsymmetricallyBatchingQuantMatMul):
	def __init__(self,
				 A_bit=8,
				 B_bit=8,
				 mode="raw",
				 calib_batch_size=32,
				 head_channel_wise=True,
				 num_heads=12,
				 quantizer="adalog"):
		super().__init__(
			A_bit=A_bit,
			B_bit=B_bit,
			mode=mode,
			calib_batch_size=calib_batch_size,
			head_channel_wise=head_channel_wise,
			num_heads=num_heads,
		)

		if quantizer == "log2":
			self.A_quantizer = Log2Quantizer(n_bits=A_bit, symmetric=False, channel_wise=False)
		elif quantizer == "logsqrt2":
			self.A_quantizer = LogSqrt2Quantizer(n_bits=A_bit, symmetric=False, channel_wise=False)
		elif quantizer == "adalog":
			self.A_quantizer = AdaLogQuantizer(n_bits=A_bit, symmetric=False, channel_wise=False)
		else:
			self.A_quantizer = UniformQuantizer(n_bits=A_bit, symmetric=False, channel_wise=False)

		self.A_quantizer.scale = nn.Parameter(torch.zeros((1, 1, 1, 1)))

	def _initialize_activation_scale(self):
		A = self.raw_input[0]
		B = self.raw_input[1]

		A_max = A.abs().amax()
		self.A_quantizer.scale.data.copy_(A_max.view(1, 1, 1, 1))
		self.A_quantizer.inited = True

		B_min, B_max = self._min_max(B)
		eps = 1e-8
		B_scale = (B_max - B_min) / (2 * self.B_quantizer.n_levels - 1)
		B_scale = torch.clamp(B_scale, min=eps)
		self.B_quantizer.scale.data.copy_(B_scale)
		self.B_quantizer.zero_point.data.copy_(-B_min / B_scale)
		self.B_quantizer.inited = True
