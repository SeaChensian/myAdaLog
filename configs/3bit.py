
class Config:
    def __init__(self):
        # calibration settings
        # 只允许 8/4/2
        self.allowed_bits = {8, 4, 2}
        self.bits_default = {
            "qkv":   {"w": 4, "a": 4},
            "qk":    {"A": 8, "B": 4},  # A=Q, B=K^T
            "av":    {"A": 4, "B": 2},  # A=softmax(QK), B=V
            "proj":  {"w": 4, "a": 4},
            "fc1":   {"w": 4, "a": 4},
            "fc2":   {"w": 2, "a": 2},
            "head":  {"w": 8, "a": 8},
            "linear": {"w": 4, "a": 4},  # 兜底
        }
        self.bits_per_layer = {
            # "blocks.0": {"qkv": {"w": 8, "a": 8}, "fc2": {"w": 4, "a": 4}},
        }

        self.calib_size = 32
        self.optim_size = 1024
        self.calib_batch_size = 32
        self.optim_batch_size = 32
        self.w_bit = 3
        self.a_bit = 3
        self.s_bit = 3
        self.qconv_a_bit = 8
        self.qhead_a_bit = 3
        self.matmul_head_channel_wise = True
        self.post_softmax_quantizer = 'adalog'
        self.post_gelu_quantizer = 'adalog'
        # search settings
        self.eq_n = 128
        self.search_round = 3
        self.fpcs = True
        self.steps = 6
        # optimization settings
        self.keep_gpu = True
        self.train_act = True
