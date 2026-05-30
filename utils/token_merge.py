"""
Token Merging (ToMe) for Vision Transformer Blocks
Merge happens AFTER attention, BEFORE the feed-forward network (MLP).
Each layer has independently configurable merge count.

Reference: ToMe (Token Merging, CVPR 2023)
Algorithm: Bipartite Soft Matching based on cosine similarity
"""

import math
import torch
import torch.nn as nn
from typing import Tuple, Callable, Dict, Optional


# ============================================================
# 核心算法：二分图软匹配 (Bipartite Soft Matching)
# ============================================================

def do_nothing(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    return x


def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int,
    class_token: bool = True,
) -> Tuple[Callable, Callable]:
    """
    基于余弦相似度的二分图软匹配。

    将 token 分成偶数位置 (Set A) 和奇数位置 (Set B) 两组，
    对每个 A 中的 token 找到 B 中最相似的 token，合并相似度最高的 r 对。

    Args:
        metric: [B, N, C] 用于计算相似度的特征张量
        r: 要合并的 token 数量（即减少的数量）
        class_token: 是否保护 class token（位置 0 不参与合并）

    Returns:
        merge_fn: Callable(x, mode="mean") -> merged_x  合并函数
        unmerge_fn: Callable(merged_x) -> original_x    恢复函数
    """
    B, N, C = metric.shape
    protected = 1 if class_token else 0

    # 最多减少 50% 的 token（受二分图结构限制）
    r = min(r, (N - protected) // 2)

    if r <= 0:
        return do_nothing, do_nothing

    with torch.no_grad():
        # L2 归一化 → 余弦相似度
        metric = metric / metric.norm(dim=-1, keepdim=True)

        # 分成两组：偶数位置 (A) 和奇数位置 (B)
        a = metric[:, ::2, :]    # [B, N//2, C]
        b = metric[:, 1::2, :]   # [B, N//2, C]

        # 余弦相似度矩阵
        scores = a @ b.transpose(-1, -2)  # [B, N//2, N//2]

        # class token 在位置 0，属于 A 组 → 屏蔽它的所有匹配
        if class_token:
            scores[:, 0, :] = -math.inf

        # 对每个 A token，找到 B 中最相似的
        node_max, node_idx = scores.max(dim=-1)       # node_max: [B, N//2], node_idx: [B, N//2]
        edge_idx = node_max.argsort(dim=-1, descending=True)  # 按相似度从高到低排序

        # 分区：前 r 个要合并，剩余的保持
        unm_idx = edge_idx[:, r:]   # [B, N//2 - r]  不合并的 A token 索引
        src_idx = edge_idx[:, :r]   # [B, r]          要合并的 A token 索引
        dst_idx = node_idx.gather(dim=-1, index=src_idx)  # [B, r]  对应的 B token 索引

        # class token 保持A组在原始位置
        if class_token:
            unm_idx = unm_idx.sort(dim=1)[0]

    def merge(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        """
        合并 token：将 A 组中的 src 合并到 B 组中的 dst
        """
        src = x[:, ::2, :]   # [B, N//2, C]
        dst = x[:, 1::2, :]  # [B, N//2, C]
        B_s, _, C_s = src.shape

        # 不合并的 A token
        unm = src.gather(dim=1, index=unm_idx.unsqueeze(-1).expand(B_s, unm_idx.shape[1], C_s))

        # 要合并的 A token
        src_tokens = src.gather(dim=1, index=src_idx.unsqueeze(-1).expand(B_s, r, C_s))

        # 把 src_tokens 合并到对应的 dst token 上（平均池化）
        dst = dst.scatter_reduce(
            dim=1,
            index=dst_idx.unsqueeze(-1).expand(B_s, r, C_s),
            src=src_tokens,
            reduce=mode
        )

        # 拼在一起：[不合并的A, 增强后的B]
        return torch.cat([unm, dst], dim=1)  # [B, N - r, C]

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        """
        恢复原始 token 序列
        """
        unm_len = unm_idx.shape[1]
        unm = x[:, :unm_len, :]    # [B, N//2 - r, C]  不合并的 A token
        dst = x[:, unm_len:, :]    # [B, N//2, C]      B token（含合并信息）
        B_s, _, C_s = dst.shape

        # 从 dst 中提取被合并的源 token（近似恢复）
        src = dst.gather(dim=1, index=dst_idx.unsqueeze(-1).expand(B_s, r, C_s))

        # 重建完整序列 [B, N, C]
        out = torch.zeros(B_s, N, C_s, device=x.device, dtype=x.dtype)

        # B 组放在奇数位置
        out[:, 1::2, :] = dst
        # A 组的不合并 token 放在偶数位置
        out.scatter_(dim=1, index=(2 * unm_idx).unsqueeze(-1).expand(B_s, unm_len, C_s), src=unm)
        # A 组的合并 token 放在偶数位置
        out.scatter_(dim=1, index=(2 * src_idx).unsqueeze(-1).expand(B_s, r, C_s), src=src)

        return out

    return merge, unmerge


# ============================================================
# 逐层管理：每层独立配置合并数量
# ============================================================

def parse_r_schedule(
    schedule_str: Optional[str],
    num_layers: int,
    default_r: int = 0,
) -> Dict[int, int]:
    """
    解析逐层合并数量配置。

    支持格式：
        "0:16,2:12,4:8,6:0"
           → 层0~1 减16, 层2~3 减12, 层4~5 减8, 层6+ 不减

        None → 所有层用 default_r

    Args:
        schedule_str: 配置字符串
        num_layers: 模型总层数
        default_r: 默认合并数量

    Returns:
        Dict[int, int]: {layer_index: r_value}
    """
    if schedule_str is None or schedule_str.strip() == "":
        return {i: default_r for i in range(num_layers)}

    # 解析 "start_layer:r" 对
    segments = []
    for item in schedule_str.split(","):
        item = item.strip()
        if ":" not in item:
            continue
        start, r = item.split(":")
        segments.append((int(start), int(r)))

    if not segments:
        return {i: default_r for i in range(num_layers)}

    segments.sort(key=lambda x: x[0])

    # 填充所有层
    schedule = {}
    seg_idx = 0
    current_r = default_r

    for layer in range(num_layers):
        while seg_idx < len(segments) and segments[seg_idx][0] <= layer:
            current_r = segments[seg_idx][1]
            seg_idx += 1
        schedule[layer] = current_r

    return schedule


class TokenMergeManager:
    """
    管理整个模型的逐层 Token Merging 配置。

    用法：
        manager = TokenMergeManager(num_layers=12, schedule="0:16,8:0")
        # 层 0~7 减 16 token, 层 8+ 不减

        # 在每层的 forward 中：
        r = manager.get_r(layer_idx)
        if r > 0:
            merge_fn, unmerge_fn = bipartite_soft_matching(x, r)
            x = merge_fn(x)
            ...
            x = unmerge_fn(x)
    """

    def __init__(
        self,
        num_layers: int,
        schedule: Optional[str] = None,
        default_r: int = 0,
        class_token: bool = True,
    ):
        self.num_layers = num_layers
        self.class_token = class_token
        self.schedule = parse_r_schedule(schedule, num_layers, default_r)

    def get_r(self, layer_idx: int) -> int:
        """获取指定层的合并数量"""
        return self.schedule.get(layer_idx, 0)

    def is_active(self, layer_idx: int) -> bool:
        """该层是否启用了 Token Merging"""
        return self.get_r(layer_idx) > 0

    def compute_merge(
        self, x: torch.Tensor, layer_idx: int
    ) -> Tuple[Callable, Callable]:
        """
        为指定层计算合并/恢复函数。

        Args:
            x: [B, N, C] 用于计算相似度的 token 特征
            layer_idx: 层索引

        Returns:
            (merge_fn, unmerge_fn)
        """
        r = self.get_r(layer_idx)
        if r <= 0:
            return do_nothing, do_nothing
        return bipartite_soft_matching(x, r, class_token=self.class_token)

    def summary(self) -> str:
        """生成配置摘要字符串"""
        lines = ["TokenMerge Schedule:"]
        for layer in range(self.num_layers):
            r = self.schedule[layer]
            marker = " ◀" if r > 0 else ""
            lines.append(f"  Layer {layer:3d}: r={r}{marker}")
        total_reduced = sum(self.schedule.values())
        lines.append(f"  Total tokens reduced across all layers: {total_reduced}")
        return "\n".join(lines)