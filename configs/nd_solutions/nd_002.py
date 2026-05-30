import importlib.util
import os

_base = os.path.join(os.path.dirname(__file__), '..', '4bit.py')
_spec = importlib.util.spec_from_file_location('base4bit', _base)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

class Config(_mod.Config):
    def __init__(self):
        super().__init__()
        self.per_module_bits = {
        "blocks.0.attn.matmul1": {
                "a_bit": 6,
                "b_bit": 6
        },
        "blocks.0.attn.matmul2": {
                "a_bit": 6,
                "b_bit": 6
        },
        "blocks.0.attn.proj": {
                "w_bit": 4,
                "a_bit": 4
        },
        "blocks.0.attn.qkv": {
                "w_bit": 4,
                "a_bit": 4
        },
        "blocks.0.mlp.fc1": {
                "w_bit": 4,
                "a_bit": 4
        },
        "blocks.0.mlp.fc2": {
                "w_bit": 4,
                "a_bit": 4
        },
        "head": {
                "w_bit": 4,
                "a_bit": 4
        },
        "patch_embed.proj": {
                "w_bit": 4,
                "a_bit": 4
        }
}
