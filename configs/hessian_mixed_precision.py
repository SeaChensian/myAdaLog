"""
基于Hessian迹的自适应混合精度配置生成器
该配置文件可以自动根据模型的敏感度分配量化位宽
"""

class Config:
    def __init__(self):
        # ========== 基础校准设置 ==========
        self.calib_size = 32
        self.optim_size = 1024
        self.calib_batch_size = 32
        self.optim_batch_size = 32
        
        # ========== 默认量化位宽（如果不使用Hessian分配） ==========
        self.w_bit = 4
        self.a_bit = 4
        self.s_bit = 4
        self.qconv_a_bit = 8
        self.qhead_a_bit = 8
        
        # ========== 量化器配置 ==========
        self.matmul_head_channel_wise = True
        self.post_softmax_quantizer = 'adalog'
        self.post_gelu_quantizer = 'adalog'
        
        # ========== 搜索设置 ==========
        self.eq_n = 128
        self.search_round = 3
        self.fpcs = True
        self.steps = 6
        
        # ========== 优化设置 ==========
        self.keep_gpu = True
        self.train_act = True
        
        # ========== Hessian混合精度配置 ==========
        # 是否启用基于Hessian的自动精度分配
        self.use_hessian_allocation = True
        
        # Hessian计算设置
        self.hessian_calib_samples = 32  # 用于计算Hessian的样本数
        self.hessian_method = 'fisher'   # 'fisher' 或 'hutchinson'
        
        # 混合精度分配设置
        self.available_bits = [3, 4, 5, 6, 8]  # 可用的位宽选项
        self.target_avg_bits = 4.5              # 目标平均位宽
        self.weight_activation_coupled = True   # 权重和激活是否使用相同位宽
        
        # 特殊层的固定位宽（这些层不参与自动分配）
        self.fixed_precision_layers = {
            'patch_embed.proj': {'w_bit': 8, 'a_bit': 8},  # Patch embedding层
            'head': {'w_bit': 8, 'a_bit': 8},               # 分类头
        }
        
        # 层类型的位宽约束
        self.layer_constraints = {
            'qkv': {'min_bit': 4, 'max_bit': 8},      # QKV投影
            'proj': {'min_bit': 3, 'max_bit': 8},     # 输出投影
            'matmul': {'min_bit': 4, 'max_bit': 8},   # 注意力矩阵乘法
            'fc1': {'min_bit': 3, 'max_bit': 6},      # MLP第一层
            'fc2': {'min_bit': 3, 'max_bit': 6},      # MLP第二层
        }
        
        # ========== 混合精度配置（备用/示例） ==========
        # 如果use_hessian_allocation=False，将使用以下预定义配置
        self.per_module_bits = {
            # ============ Patch Embedding ============
            'patch_embed.proj': {'w_bit': 8, 'a_bit': 8},
            
            # ============ 各个Block的配置 ============
            # 这里只是示例，实际会由Hessian自动生成
            'blocks.0.attn.qkv': {'w_bit': 8, 'a_bit': 8},
            'blocks.0.attn.proj': {'w_bit': 6, 'a_bit': 6},
            
            # ... 其他层的配置 ...
            
            # ============ 分类头 ============
            'head': {'w_bit': 8, 'a_bit': 8},
        }
    
    def apply_hessian_allocation(self, hessian_config):
        """
        应用基于Hessian计算得到的精度分配方案
        
        Args:
            hessian_config: dict, {module_name: {'w_bit': X, 'a_bit': Y}}
        """
        # 首先应用固定精度的层
        self.per_module_bits = self.fixed_precision_layers.copy()
        
        # 然后应用Hessian分配的精度
        for name, bits in hessian_config.items():
            # 检查是否有层类型约束
            layer_type = self._get_layer_type(name)
            if layer_type in self.layer_constraints:
                constraints = self.layer_constraints[layer_type]
                # 应用约束
                w_bit = max(constraints['min_bit'], 
                           min(constraints['max_bit'], bits.get('w_bit', self.w_bit)))
                a_bit = max(constraints['min_bit'], 
                           min(constraints['max_bit'], bits.get('a_bit', self.a_bit)))
                
                self.per_module_bits[name] = {'w_bit': w_bit, 'a_bit': a_bit}
            else:
                self.per_module_bits[name] = bits
        
        # 确保固定层不被覆盖
        for name, bits in self.fixed_precision_layers.items():
            self.per_module_bits[name] = bits
    
    def _get_layer_type(self, module_name):
        """
        从模块名称推断层类型
        
        Args:
            module_name: str, 模块名称
            
        Returns:
            str: 层类型标识
        """
        if 'qkv' in module_name:
            return 'qkv'
        elif 'proj' in module_name and 'attn' in module_name:
            return 'proj'
        elif 'matmul' in module_name:
            return 'matmul'
        elif 'fc1' in module_name or 'mlp.0' in module_name:
            return 'fc1'
        elif 'fc2' in module_name or 'mlp.1' in module_name:
            return 'fc2'
        else:
            return 'other'
    
    def get_allocation_summary(self):
        """
        获取当前精度分配的统计信息
        
        Returns:
            dict: 统计信息
        """
        if not hasattr(self, 'per_module_bits') or not self.per_module_bits:
            return {}
        
        from collections import defaultdict
        
        stats = {
            'total_modules': len(self.per_module_bits),
            'bit_distribution': defaultdict(int),
            'avg_w_bit': 0,
            'avg_a_bit': 0,
        }
        
        total_w_bits = 0
        total_a_bits = 0
        
        for name, bits in self.per_module_bits.items():
            w_bit = bits.get('w_bit', self.w_bit)
            a_bit = bits.get('a_bit', self.a_bit)
            
            stats['bit_distribution'][w_bit] += 1
            total_w_bits += w_bit
            total_a_bits += a_bit
        
        if stats['total_modules'] > 0:
            stats['avg_w_bit'] = total_w_bits / stats['total_modules']
            stats['avg_a_bit'] = total_a_bits / stats['total_modules']
        
        return stats
