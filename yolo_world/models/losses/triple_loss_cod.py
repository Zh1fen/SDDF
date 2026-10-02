# 实现了
# 图像→文本方向（第一项）
# 正类相似度：S(v_i, t_i)
# 负类相似度：S(v_i, t_j)，对所有 j≠i（也就是本 batch/本块内“其它正文本”）为负样本
# 直观：固定图像 v_i，要求它与自己的正文本 t_i 比与其它样本的文本 t_j 都更相似，至少大 margin。

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from mmyolo.registry import MODELS 

# @MODELS.register_module()
# class TripleHingeLossCod(nn.Module):
#     """
#     proposal 级三元组铰链损失（支持正样本掩码与可选 top-k 硬负样本）
#     - 新增 chunk_size 参数以分块处理正样本，降低显存峰值。
#     """
#     def __init__(self, margin=0.2, loss_weight=1.0, hard_negative=False, neg_topk=0, normalize=True, chunk_size=1024):
#         super().__init__()
#         self.margin = float(margin)
#         self.loss_weight = float(loss_weight)
#         self.hard_negative = bool(hard_negative)
#         self.neg_topk = int(neg_topk)
#         self.normalize = bool(normalize)
#         self.chunk_size = int(chunk_size)

#     def forward(self, obj_embeds, fused_cls, gt_labels, pos_mask=None, top_mask=None):
#         B, N, D = obj_embeds.shape
#         _, _, C, _ = fused_cls.shape
#         if C <= 1:
#             return obj_embeds.new_tensor(0.0)

#         # 处理标签与选择掩码（不创建大张量）
#         gt_labels = gt_labels.long()
#         valid_label_mask = gt_labels >= 0
#         if pos_mask is None:
#             sel_mask = valid_label_mask
#         else:
#             sel_mask = pos_mask.bool() & valid_label_mask
#         if top_mask is not None:
#             sel_mask = sel_mask & top_mask.bool()

#         # 选中的 (b, n) 索引
#         pos_indices_b, pos_indices_n = torch.where(sel_mask)
#         P = int(pos_indices_b.numel())
#         if P == 0:
#             return obj_embeds.new_tensor(0.0)

#         total_loss_sum = obj_embeds.new_tensor(0.0)
#         total_weight = 0

#         # 分块计算：按选中的 proposal 分块，逐块构建 (P_chunk, C) 的相似度
#         for i in range(0, P, self.chunk_size):
#             chunk_end = min(i + self.chunk_size, P)
#             idx_b = pos_indices_b[i:chunk_end]
#             idx_n = pos_indices_n[i:chunk_end]

#             P_chunk = int(idx_b.numel())
#             if P_chunk == 0:
#                 continue

#             # 当前块的特征
#             obj_chunk = obj_embeds[idx_b, idx_n, :]             # (P_chunk, D)
#             cls_chunk = fused_cls[idx_b, idx_n, :, :]           # (P_chunk, C, D)

#             if self.normalize:
#                 obj_chunk = F.normalize(obj_chunk, dim=-1)
#                 cls_chunk = F.normalize(cls_chunk, dim=-1)

#             # 相似度 (P_chunk, C)
#             sim_chunk = torch.einsum('pd,pcd->pc', obj_chunk, cls_chunk)

#             labels_chunk = gt_labels[idx_b, idx_n].clamp(min=0)   # (P_chunk,)
#             pos_vals = sim_chunk.gather(1, labels_chunk.unsqueeze(1)).squeeze(1)  # (P_chunk,)

#             # 构建负样本掩码 (P_chunk, C)
#             neg_mask_chunk = sim_chunk.new_ones(sim_chunk.shape, dtype=torch.bool)
#             neg_mask_chunk.scatter_(1, labels_chunk.unsqueeze(1), False)
#             neg_vals = sim_chunk[neg_mask_chunk].view(P_chunk, C - 1)  # (P_chunk, C-1)

#             # Hinge 损失 (P_chunk, C-1)
#             hinge_chunk = F.relu(self.margin + neg_vals - pos_vals.unsqueeze(1))

#             # 聚合：hard negative / top-k / all
#             if self.hard_negative:
#                 k = self.neg_topk if self.neg_topk > 0 else 1
#                 k = min(k, hinge_chunk.shape[1])
#                 topk_vals, _ = torch.topk(hinge_chunk, k=k, dim=1)
#                 chunk_loss = topk_vals.mean()
#             elif self.neg_topk > 0:
#                 k = min(self.neg_topk, hinge_chunk.shape[1])
#                 topk_vals, _ = torch.topk(hinge_chunk, k=k, dim=1)
#                 chunk_loss = topk_vals.mean()
#             else:
#                 chunk_loss = hinge_chunk.mean()

#             # 使用样本数加权，近似整体平均
#             total_loss_sum = total_loss_sum + chunk_loss * P_chunk
#             total_weight += P_chunk

#         if total_weight == 0:
#             return obj_embeds.new_tensor(0.0)

#         final_loss = total_loss_sum / float(total_weight)
#         return final_loss * self.loss_weight

""""
同时实现：
图像→文本方向（第一项）

正类相似度：S(v_i, t_i)
负类相似度：S(v_i, t_j)，对所有 j≠i（也就是本 batch/本块内“其它正文本”）为负样本
直观：固定图像 v_i，要求它与自己的正文本 t_i 比与其它样本的文本 t_j 都更相似，至少大 margin。
文本→图像方向（第二项）

正类相似度：S(v_i, t_i)（同上）
负类相似度：S(v_j, t_i)，对所有 j≠i（也就是本 batch/本块内“其它正图像”）为负样本
直观：固定文本 t_i，要求它与自己的正图像 v_i 比与其它样本的图像 v_j 都更相似，至少大 margin。
"""

# ========== 双向三元组（对称排名）实现 ==========
# 说明：在保持文件前半部分“仅图像→文本方向”实现作为注释备份的同时，
# 下面提供一个包含图像→文本(i2t) 与 文本→图像(t2i) 两个方向的对称排名损失实现。

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmyolo.registry import MODELS


@MODELS.register_module()
class TripleHingeLossCod(nn.Module):
	"""
	对称三元组铰链损失（proposal 级），同时约束：
	- 图像→文本(i2t)：固定 v_i，要求 S(v_i, t_i) ≥ S(v_i, t_j) + margin, j≠i
	- 文本→图像(t2i)：固定 t_i，要求 S(v_i, t_i) ≥ S(v_j, t_i) + margin, j≠i

	输入约定：
	- obj_embeds: (B, N, D) proposal 嵌入
	- fused_cls: (B, N, C, D) 类别向量（可从其中按 gt 取 t_i）
	- gt_labels: (B, N) 每个 proposal 的 gt 类别索引，-1 表示无效
	- pos_mask/top_mask: 可选掩码，筛选有效 proposal

	显存友好策略：
	- 先采样每图最多 max_pos_per_img 个正对，得到 P 个 (v_i, t_i)
	- 在 P×P 上分块计算行/列相似度，逐块聚合（hard-negative 或均值）
	"""

	def __init__(self,
				 margin: float = 0.2,
				 loss_weight: float = 1.0,
				 normalize: bool = True,
				 chunk_size: int = 1024,
				 hard_negative: bool = True,
				 neg_topk: int = 5,
				 exclude_same_class: bool = True,
				 exclude_same_image: bool = True,
				 max_pos_per_img: int = 16,
				 i2t_weight: float = 1.0,
				 t2i_weight: float = 1.0):
		super().__init__()
		self.margin = float(margin)
		self.loss_weight = float(loss_weight)
		self.normalize = bool(normalize)
		self.chunk_size = int(chunk_size)
		self.hard_negative = bool(hard_negative)
		self.neg_topk = int(neg_topk)
		self.exclude_same_class = bool(exclude_same_class)
		self.exclude_same_image = bool(exclude_same_image)
		self.max_pos_per_img = int(max_pos_per_img)
		self.i2t_weight = float(i2t_weight)
		self.t2i_weight = float(t2i_weight)

	@torch.no_grad()
	def _subsample_per_image(self, idx_b: torch.Tensor, idx_n: torch.Tensor,
							  max_pos_per_img: int) -> tuple:
		"""每张图最多保留 M 个索引，控制 P 的规模。"""
		if max_pos_per_img <= 0:
			return idx_b, idx_n
		device = idx_b.device
		keep_mask = torch.zeros_like(idx_b, dtype=torch.bool, device=device)
		unique_bs = torch.unique(idx_b)
		for b in unique_bs.tolist():
			sel = (idx_b == b).nonzero(as_tuple=False).squeeze(1)
			if sel.numel() <= max_pos_per_img:
				keep_mask[sel] = True
			else:
				# 取前 M 个（也可改为随机采样）
				keep_mask[sel[:max_pos_per_img]] = True
		return idx_b[keep_mask], idx_n[keep_mask]

	def _agg_neg(self, hinge: torch.Tensor, valid_mask: torch.Tensor,
				 dim: int) -> torch.Tensor:
		"""
		对负例在指定维度 dim 聚合：
		- hard_negative/top-k：对每行/每列取 top-k 均值
		- 否则：对有效负例均值
		返回向量，长度等于另一维（即每个样本一项）。
		"""
		# 将无效位置置为极小，避免被 topk 选到；与 relu 结合后可认为 0。
		hinge_masked = hinge.masked_fill(~valid_mask, float('-inf'))
		if self.hard_negative or (self.neg_topk > 0):
			k = self.neg_topk if self.neg_topk > 0 else 1
			# k 不得超过该维长度，否则 torch.topk 会报错
			size_dim = hinge_masked.size(dim)
			k = max(1, min(k, size_dim))
			# 对 dim 维做 topk
			topk_vals, _ = torch.topk(hinge_masked, k=k, dim=dim)
			# -inf 通过 relu 变 0；取均值
			agg = F.relu(topk_vals).mean(dim=dim)
		else:
			# 对有效负例做均值
			hinge_pos = F.relu(hinge) * valid_mask.float()
			denom = valid_mask.sum(dim=dim).clamp(min=1)
			agg = hinge_pos.sum(dim=dim) / denom
		return agg

	def forward(self,
				obj_embeds: torch.Tensor,
				fused_cls: torch.Tensor,
				gt_labels: torch.Tensor,
				pos_mask: torch.Tensor = None,
				top_mask: torch.Tensor = None) -> torch.Tensor:
		assert obj_embeds.dim() == 3 and fused_cls.dim() == 4 and gt_labels.dim() == 2
		B, N, D = obj_embeds.shape
		_, _, C, D2 = fused_cls.shape
		if C <= 0 or D2 != D:
			return obj_embeds.new_tensor(0.0)

		# 选择有效 proposal
		gt_labels = gt_labels.long()
		valid_label_mask = gt_labels >= 0
		sel_mask = valid_label_mask if pos_mask is None else (pos_mask.bool() & valid_label_mask)
		if top_mask is not None:
			sel_mask = sel_mask & top_mask.bool()

		idx_b, idx_n = torch.where(sel_mask)
		P_all = int(idx_b.numel())
		if P_all == 0:
			return obj_embeds.new_tensor(0.0)

		# 限制每图采样数，控制 P
		idx_b, idx_n = self._subsample_per_image(idx_b, idx_n, self.max_pos_per_img)
		P = int(idx_b.numel())
		if P == 0:
			return obj_embeds.new_tensor(0.0)

		# 构造 V, T, 以及辅助标签/图索引
		V = obj_embeds[idx_b, idx_n, :]  # (P, D)
		labels = gt_labels[idx_b, idx_n].clamp(min=0)  # (P,)
		# 从 fused_cls 取对应 gt 类别向量
		cls_chunk = fused_cls[idx_b, idx_n, :, :]  # (P, C, D)
		T = cls_chunk.gather(1, labels.view(-1, 1, 1).expand(P, 1, D)).squeeze(1)  # (P, D)

		if self.normalize:
			V = F.normalize(V, dim=-1)
			T = F.normalize(T, dim=-1)

		# 正类相似度（对角）
		pos_vals = (V * T).sum(dim=-1)  # (P,)

		# 预先缓存全体的 b、c 标识用于掩码
		b_all = idx_b
		c_all = labels

		total_row_sum = V.new_tensor(0.0)
		total_row_cnt = V.new_tensor(0.0)
		total_col_sum = V.new_tensor(0.0)
		total_col_cnt = V.new_tensor(0.0)

		cs = max(1, int(self.chunk_size))

		# 方向一：i2t（按行分块）
		for r0 in range(0, P, cs):
			r1 = min(r0 + cs, P)
			Vi = V[r0:r1, :]  # (p_i, D)
			# (p_i, P)
			sim_row = Vi @ T.t()
			pos_row = pos_vals[r0:r1]  # (p_i,)

			# 构造有效负例掩码 (p_i, P)
			p_i = r1 - r0
			row_mask = torch.ones((p_i, P), dtype=torch.bool, device=V.device)
			# 排除自身（对角）
			row_mask[torch.arange(p_i, device=V.device), torch.arange(r0, r1, device=V.device)] = False
			if self.exclude_same_class:
				c_chunk = c_all[r0:r1]
				row_mask &= (c_chunk[:, None] != c_all[None, :])
			if self.exclude_same_image:
				b_chunk = b_all[r0:r1]
				row_mask &= (b_chunk[:, None] != b_all[None, :])

			hinge_row = F.relu(self.margin + sim_row - pos_row[:, None])
			agg_row = self._agg_neg(hinge_row, row_mask, dim=1)  # (p_i,)
			valid_rows = row_mask.any(dim=1).float()
			total_row_sum = total_row_sum + (agg_row * valid_rows).sum()
			total_row_cnt = total_row_cnt + valid_rows.sum()

		# 方向二：t2i（按列分块）
		for c0 in range(0, P, cs):
			c1 = min(c0 + cs, P)
			Tj = T[c0:c1, :]  # (p_j, D)
			# (P, p_j)
			sim_col = V @ Tj.t()
			pos_col = pos_vals[c0:c1]  # (p_j,)

			p_j = c1 - c0
			col_mask = torch.ones((P, p_j), dtype=torch.bool, device=V.device)
			# 排除自身（对角）
			col_mask[torch.arange(c0, c1, device=V.device), torch.arange(p_j, device=V.device)] = False
			if self.exclude_same_class:
				c_chunk = c_all[c0:c1]
				col_mask &= (c_all[:, None] != c_chunk[None, :])
			if self.exclude_same_image:
				b_chunk = b_all[c0:c1]
				col_mask &= (b_all[:, None] != b_chunk[None, :])

			hinge_col = F.relu(self.margin + sim_col - pos_col[None, :])
			# 对列方向聚合（沿 dim=0 聚合每列）
			agg_col = self._agg_neg(hinge_col, col_mask, dim=0)  # (p_j,)
			valid_cols = col_mask.any(dim=0).float()
			total_col_sum = total_col_sum + (agg_col * valid_cols).sum()
			total_col_cnt = total_col_cnt + valid_cols.sum()

		# 汇总
		loss_i2t = (total_row_sum / total_row_cnt.clamp(min=1.0)) if total_row_cnt > 0 else V.new_tensor(0.0)
		loss_t2i = (total_col_sum / total_col_cnt.clamp(min=1.0)) if total_col_cnt > 0 else V.new_tensor(0.0)
		loss = (self.i2t_weight * loss_i2t + self.t2i_weight * loss_t2i) / max(self.i2t_weight + self.t2i_weight, 1e-6)
		return loss * self.loss_weight

