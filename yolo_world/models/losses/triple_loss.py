import torch
import torch.nn as nn
import torch.nn.functional as F
from mmyolo.registry import MODELS 
from torch.cuda.amp import autocast

@MODELS.register_module()
class TripleHingeLoss(nn.Module):
    def __init__(self, margin=0.2, logit_scale_init=1.0, in_dim=1536, out_dim=512, loss_weight=0.5):
        super().__init__()
        self.margin = margin
        self.logit_scale = nn.Parameter(torch.ones([]) * logit_scale_init)
        # 新增：视觉特征投影层
        # self.vision_proj = nn.Linear(in_dim, out_dim)
        self.loss_weight = loss_weight

    def forward(self, img_feats, txt_feats):
        with autocast(enabled=False):
            # 正确做法：clamp 只在用到时，不破坏 autograd 链
            # 强制转 float32
            # img_feats = [f.float() for f in img_feats]
            # if txt_feats is not None:
            #     txt_feats = txt_feats.float()
            logit_scale = torch.clamp(self.logit_scale, 0, 4.6052)  # 4.6052 ≈ ln(100)
            """
            img_feats: tuple/list of [batch, c, h, w]，三个层级
            txt_feats: [batch, c] 或 [batch, num_classes, c]
            """
            # 对每个层级做全局平均池化，然后拼接
            pooled = [F.adaptive_avg_pool2d(f, 1).squeeze(-1).squeeze(-1) for f in img_feats]  # [batch, c]
            vision = torch.cat(pooled, dim=1)  # [batch, c_total]
            # vision = self.vision_proj(vision)  # [batch, out_dim]
            # print('vision shape:', vision.shape)

            # 处理文本特征shape
            if isinstance(txt_feats, (list, tuple)):
                # [tensor([batch, c]), tensor([batch, c]), tensor([batch, c])]
                text = torch.cat([f[:, 0, :] for f in txt_feats], dim=1)  # [batch, c_total]
            else:
                if txt_feats.dim() == 3:
                    text = txt_feats[:, 0, :]  # [batch, c]
                else:
                    text = txt_feats  # [batch, c]
            # print('text shape:', text.shape)

            # 归一化，与主干一致
            vision = F.normalize(vision, dim=1)
            text = F.normalize(text, dim=1)
            # print('vision shape:', vision.shape)
            # 相似度矩阵
            sim = torch.matmul(vision, text.t()) * logit_scale.exp()

            if torch.isnan(sim).any():
                print("[TripleHingeLoss] sim has NaN!")

            batch_size = vision.size(0)
            # loss = 0.0
            # num = 0
            # for i in range(batch_size):
            #     for j in range(batch_size):
            #         if i == j:
            #             continue
            #         s_vi_ti = sim[i, i]
            #         s_vi_tj = sim[i, j]
            #         s_vj_ti = sim[j, i]
            #         loss1 = F.relu(self.margin + s_vi_tj - s_vi_ti)
            #         loss2 = F.relu(self.margin + s_vj_ti - s_vi_ti)
            #         loss += loss1 + loss2
            #         num += 2

            # 使用矩阵加速计算
            diag = sim.diag().unsqueeze(1)  # [batch, 1]
            # mask: 不考虑对角线
            mask = ~torch.eye(batch_size, dtype=torch.bool, device=sim.device)
            # loss1: margin + s_vi_tj - s_vi_ti
            loss1 = F.relu(self.margin + sim - diag)  # [B, B]
            # loss2: margin + s_vj_ti - s_vi_ti
            loss2 = F.relu(self.margin + sim.t() - diag)  # [B, B]

            loss1 = loss1[mask]
            loss2 = loss2[mask]
            loss = (loss1.sum() + loss2.sum()) / (2 * mask.sum())
            # if num > 0:
            #     loss = loss / num
            # if torch.isnan(loss):
            #     print("[TripleHingeLoss] loss is NaN!")
            # print(f"logit_scale: {logit_scale.item():.4f}")
            # print(f"sim max: {sim.max().item():.4f}, sim min: {sim.min().item():.4f}")
            # print(f"loss: {loss:.4f}")
            return loss * self.loss_weight