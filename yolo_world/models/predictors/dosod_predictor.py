# Copyright (c) Tencent Inc. All rights reserved.
import torch
import torch.nn as nn
from torch import Tensor
from timm.models.layers import LayerNorm2d, trunc_normal_
import math
from typing import List, Sequence, Tuple, Union
from mmdet.utils import (ConfigType, OptConfigType, OptInstanceList,
                         OptMultiConfig)
from torch import Tensor
from mmyolo.registry import MODELS, TASK_UTILS
from mmdet.models.detectors.base import ForwardResults
from mmdet.structures import OptSampleList, SampleList
from mmyolo.models.detectors import YOLODetector
from torchvision.transforms.functional import gaussian_blur

class MultiBlockMask(object):

    def __init__(
        self,
        input_size=(224, 224),
        patch_size=32,
        enc_mask_scale=(0.85, 1.0),
        pred_mask_scale=(0.15, 0.2),
        aspect_ratio=(0.75, 1.5),
        num_enc_blocks=1,
        num_pred_blocks=4,
        min_keep=4,
        allow_overlap=False
    ):
        super(MultiBlockMask, self).__init__()
        if not isinstance(input_size, tuple):
            input_size = (input_size, ) * 2
        self.patch_size = patch_size
        self.height, self.width = int(input_size[0] // patch_size), int(input_size[1] // patch_size)
        self.enc_mask_scale = enc_mask_scale
        self.pred_mask_scale = pred_mask_scale
        self.aspect_ratio = aspect_ratio
        self.nenc = num_enc_blocks
        self.npred = num_pred_blocks
        self.min_keep = min_keep  # minimum number of patches to keep
        self.allow_overlap = allow_overlap  # whether to allow overlap b/w enc and pred masks        
        # self._itr_counter = Value('i', -1)  # collator is shared across worker processes
        self.__itr_counter = 0

    def step(self):
        # i = self._itr_counter
        # with i.get_lock():
        #     i.value += 1
        #     v = i.value
        self.__itr_counter += 1
        return self.__itr_counter


    def _sample_block_size(self, generator, scale, aspect_ratio_scale):
        _rand = torch.rand(1, generator=generator).item()
        # -- Sample block scale
        min_s, max_s = scale
        mask_scale = min_s + _rand * (max_s - min_s)
        max_keep = int(self.height * self.width * mask_scale)
        # -- Sample block aspect-ratio
        min_ar, max_ar = aspect_ratio_scale
        aspect_ratio = min_ar + _rand * (max_ar - min_ar)
        # -- Compute block height and width (given scale and aspect-ratio)
        h = int(round(math.sqrt(max_keep * aspect_ratio)))
        w = int(round(math.sqrt(max_keep / aspect_ratio)))
        while h > self.height:
            h -= 1
        while w > self.width:
            w -= 1

        return (h, w)

    def _sample_block_mask(self, b_size, acceptable_regions=None):
        h, w = b_size

        def constrain_mask(mask, tries=0):
            """ Helper to restrict given mask to a set of acceptable regions """
            N = max(int(len(acceptable_regions)-tries), 0)
            for k in range(N):
                mask *= acceptable_regions[k]
        # --
        # -- Loop to sample masks until we find a valid one
        tries = 0
        timeout = og_timeout = 20
        valid_mask = False
        while not valid_mask:
            if self.height - h > 0 and self.width - w > 0:
                # -- Sample block top-left corner
                top = torch.randint(0, int(self.height - h), (1,))
                left = torch.randint(0, int(self.width - w), (1,))
            else:
                top = 0
                left = 0
                                
            mask = torch.zeros((int(self.height), int(self.width)), dtype=torch.int32)
            mask[top:top+h, left:left+w] = 1

            # -- Constrain mask to a set of acceptable regions
            if acceptable_regions is not None:
                constrain_mask(mask, tries)
            mask = torch.nonzero(mask.flatten())
            # -- If mask too small try again
            valid_mask = len(mask) > self.min_keep
            if not valid_mask:
                timeout -= 1
                if timeout == 0:
                    tries += 1
                    timeout = og_timeout
        mask = mask.squeeze()
        # --
        mask_complement = torch.ones((int(self.height), int(self.width)), dtype=torch.int32)
        mask_complement[top:top+h, left:left+w] = 0
        # --
        return mask, mask_complement

    def __call__(self, batch_size):
        '''
        Create encoder and predictor masks when collating imgs into a batch
        # 1. sample enc block (size + location) using seed
        # 2. sample pred block (size) using seed
        # 3. sample several enc block locations for each image (w/o seed)
        # 4. sample several pred block locations for each image (w/o seed)
        # 5. return enc mask and pred mask
        '''
        
        seed = self.step()
        g = torch.Generator()
        g.manual_seed(seed)
        p_size = self._sample_block_size(
            generator=g,
            scale=self.pred_mask_scale,
            aspect_ratio_scale=self.aspect_ratio)
        e_size = self._sample_block_size(
            generator=g,
            scale=self.enc_mask_scale,
            aspect_ratio_scale=(1., 1.))

        collated_masks_pred, collated_masks_enc = [], []
        min_keep_pred = self.height * self.width
        min_keep_enc = self.height * self.width
        for _ in range(batch_size):

            masks_p, masks_C = [], []
            for _ in range(self.npred):
                mask, mask_C = self._sample_block_mask(p_size)
                masks_p.append(mask)
                masks_C.append(mask_C)
                min_keep_pred = min(min_keep_pred, len(mask))
            collated_masks_pred.append(masks_p)

            acceptable_regions = masks_C
            try:
                if self.allow_overlap:
                    acceptable_regions= None
            except Exception as e:
                print(f'Encountered exception in mask-generator {e}')

            masks_e = []
            for _ in range(self.nenc):
                mask, _ = self._sample_block_mask(e_size, acceptable_regions=acceptable_regions)
                masks_e.append(mask)
                min_keep_enc = min(min_keep_enc, len(mask))
            collated_masks_enc.append(masks_e)

        # This is only needed for ViTs
        # collated_masks_pred = [[cm[:min_keep_pred] for cm in cm_list] for cm_list in collated_masks_pred]
        # collated_masks_enc = [[cm[:min_keep_enc] for cm in cm_list] for cm_list in collated_masks_enc]

        # merge blocks to mask
        collated_masks_pred = [torch.cat(cm_list).unique() for cm_list in collated_masks_pred]
        collated_masks_enc = [torch.cat(cm_list).unique() for cm_list in collated_masks_enc]

        # Convert to width x height binary mask from index
        collated_masks_pred = [self.indeces_to_hw_mask(m) for m in collated_masks_pred]
        collated_masks_enc = [self.indeces_to_hw_mask(m) for m in collated_masks_enc]

        # Stack masks
        collated_masks_enc = torch.stack(collated_masks_enc)
        collated_masks_pred = torch.stack(collated_masks_pred)

        return collated_masks_enc, collated_masks_pred
    
    def indeces_to_hw_mask(self, indeces):
        mask = torch.zeros(int(self.height*self.width), dtype=torch.int32)
        mask[indeces] = 1
        mask = mask.view(int(self.height), int(self.width))
        return mask
    



 
   
@MODELS.register_module()
class DOSODPredictor(YOLODetector):
    """
    Predictor used in `DOSOD` self-supervised pretraining
    """

    def __init__(self,
                 *args,
                 backbone_text: ConfigType,
                 l_predictor: ConfigType = None,
                 m_predictor: ConfigType = None,
                 h_predictor: ConfigType = None,
                 mix_predictor: ConfigType = None, # 用以指定是否使用MoE,mix_predictor是使用MoE的
                 num_train_classes=80,
                 num_test_classes=80,
                 **kwargs) -> None:

        super().__init__(*args, **kwargs)
        self.num_train_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.backbone_text = MODELS.build(backbone_text)
        self.l_predictor = None
        self.m_predictor = None
        self.h_predictor = None
        self.mix_predictor = None
        if l_predictor is not None:
            self.l_predictor = MODELS.build(l_predictor)
            self.l_mask_token = nn.Parameter(torch.zeros(1, l_predictor['in_channels'], 1, 1))
        if m_predictor is not None:
            self.m_predictor = MODELS.build(m_predictor)
            self.m_mask_token = nn.Parameter(torch.zeros(1, m_predictor['in_channels'], 1, 1))
        if h_predictor is not None:
            self.h_predictor = MODELS.build(h_predictor)
            self.h_mask_token = nn.Parameter(torch.zeros(1, h_predictor['in_channels'], 1, 1))
        if mix_predictor is not None:
            self.mix_predictor = MODELS.build(mix_predictor)
            self.l_mask_token = nn.Parameter(torch.zeros(1, mix_predictor['in_channels'][0], 1, 1))
            self.m_mask_token = nn.Parameter(torch.zeros(1, mix_predictor['in_channels'][1], 1, 1))
            self.h_mask_token = nn.Parameter(torch.zeros(1, mix_predictor['in_channels'][2], 1, 1))

        self.backbone_momentum = MODELS.build(kwargs['backbone'])
        self.neck_momentum = MODELS.build(kwargs['neck'])
        
        self.backbone_momentum.load_state_dict(self.backbone.state_dict(), strict=True)
        self.neck_momentum.load_state_dict(self.neck.state_dict(), strict=True)

        for param in self.backbone_momentum.parameters():
            param.requires_grad = False  
        
        for param in self.neck_momentum.parameters():
            param.requires_grad = False
            
        self.mask_mixed_mutli_block_ratio = 0.6
        self.mask_strategy = "mixed"
        self.mask_ratio = 0.6 
        
        for mask_param in [self.l_mask_token, self.m_mask_token, self.h_mask_token]:
            trunc_normal_(mask_param, mean=0, std=0.02, a=-0.02, b=0.02)
        
        
    def forward(self,
                inputs: torch.Tensor,
                data_samples: OptSampleList = None,
                mode: str = 'tensor') -> ForwardResults:
        """
        The unified entry for a forward process in both training and test.

        The method should accept three modes: "tensor", "predict" and "loss":

        - "tensor": Forward the whole network and return tensor or tuple of
        tensor without any post-processing, same as a common nn.Module.
        - "predict": Forward and return the predictions, which are fully
        processed to a list of :obj:`DetDataSample`.
        - "loss": Forward and return a dict of losses according to the given
        inputs and data samples.

        Note that this method doesn't handle either back propagation or
        parameter update, which are supposed to be done in :meth:`train_step`.

        Args:
            inputs (torch.Tensor): The input tensor with shape
                (N, C, ...) in general.
            data_samples (list[:obj:`DetDataSample`], optional): A batch of
                data samples that contain annotations and predictions.
                Defaults to None.
            mode (str): Return what kind of value. Defaults to 'tensor'.

        Returns:
            The return type depends on ``mode``.

            - If ``mode="tensor"``, return a tensor or a tuple of tensor.
            - If ``mode="predict"``, return a list of :obj:`DetDataSample`.
            - If ``mode="loss"``, return a dict of tensor.
        """
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self._forward(inputs, data_samples)
        elif mode == 'deploy':
            return self.deploy(inputs)
        else:
            raise RuntimeError(f'Invalid mode "{mode}". '
                               'Only supports loss, predict and tensor mode')



    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
 
        img_feats_m, h_tar_m, m_tar_m, l_tar_m = self.extract_context_feat(batch_inputs,
                                                 batch_data_samples)
        txt_feats, t = self.extract_target_feat(batch_inputs,
                                                 batch_data_samples)
        
        # Normalize in Multi-Scale feature dimension separately for each patch
        if self.l_predictor is not None:
            l_loss = self.l_predictor.loss(img_feats_m[0], t[0], l_tar_m, batch_data_samples)
        if self.m_predictor is not None:
            m_loss = self.m_predictor.loss(img_feats_m[1], t[1], m_tar_m, batch_data_samples)
        if self.h_predictor is not None:
            h_loss = self.h_predictor.loss(img_feats_m[2], t[2], h_tar_m, batch_data_samples)
        if self.mix_predictor is not None:
            t_loss = self.mix_predictor.loss(img_feats_m, t, [l_tar_m, m_tar_m, h_tar_m], batch_data_samples)
            l_loss = {k: v for k, v in t_loss.items() if 'l_loss' in k}
            m_loss = {k: v for k, v in t_loss.items() if 'm_loss' in k}
            h_loss = {k: v for k, v in t_loss.items() if 'h_loss' in k}

        self.bbox_head.num_classes = self.num_train_classes
        losses = self.bbox_head.loss(t, txt_feats, batch_data_samples)
        
        # loss = F.cosine_similarity(p, h, dim=1).unsqueeze(1)  # (B, 1, H, W)
        # self.log(f"{metric_label}/ijepa_loss", loss, on_epoch=True)
        losses = {**losses, **l_loss, **m_loss, **h_loss}
        return losses

    def mask(self, B: int, device, f_size, generator=None):
        self.len_keep = round(f_size * f_size * (1 - self.mask_ratio))
        if self.mask_strategy == "mixed":
            if torch.rand(1) < self.mask_mixed_mutli_block_ratio:
                strategy = "multi-block" # 采样若干连续区域
            else:
                strategy = "random" # 全局随机采样mask位置
        else:
            strategy = self.mask_strategy
        if strategy == "random":
            h, w = f_size, f_size
            idx = torch.rand(B, h * w, generator=generator).argsort(dim=1)
            idx = idx[:, :self.len_keep].to(device)  # (B, len_keep)
            context_mask = torch.zeros(B, h * w, dtype=torch.bool, device=device).scatter_(dim=1, index=idx, value=True).view(B, 1, h, w)
            target_mask = context_mask.logical_not()
            return context_mask, target_mask   
        elif strategy == "multi-block":
            self.multi_block_mask = MultiBlockMask(
            input_size = 640,
            patch_size = 640 / f_size,
        )
            context_mask, target_mask = self.multi_block_mask(B)
            context_mask = context_mask.unsqueeze(1).to(device, dtype=torch.bool)
            target_mask = target_mask.unsqueeze(1).to(device, dtype=torch.bool)
            return context_mask, target_mask
        
    def apply_gaussian_blur(self, x: Tensor, kernel_size: int, sigma: float) -> Tensor:
        return gaussian_blur(x, kernel_size=(kernel_size, kernel_size), sigma=(sigma, sigma))

    
    
    def extract_target_feat(
            self,
            batch_inputs: Tensor,
            batch_data_samples: SampleList,
            vocab_embeddings: Tensor=None) -> Tuple[Tuple[Tensor], Tensor]:
        
        # 从输入的数据中查看是否可以直接得到文本特征
        txt_feats = None
        """Extract Text features."""
        if vocab_embeddings is not None:
            self.text_feats = vocab_embeddings

        if batch_data_samples is None:
            txt_feats = self.text_feats
        elif isinstance(batch_data_samples,
                        dict) and 'texts' in batch_data_samples:
            texts = batch_data_samples['texts']
        elif isinstance(batch_data_samples, list) and hasattr(
                batch_data_samples[0], 'texts'):
            texts = [data_sample.texts for data_sample in batch_data_samples]
        elif hasattr(self, 'text_feats'):
            texts = self.texts
            txt_feats = self.text_feats
        else:
            raise TypeError('batch_data_samples should be dict or list.')
        
        # 如果没有文本特征就使用text的backbone抽取特征
        if txt_feats is None:
           txt_feats = self.backbone_text(texts)
        
        z = self.backbone_momentum(batch_inputs)
        z = self.neck_momentum(z)
        
        # t.detach用于断开梯度
        return txt_feats, tuple(t.detach() for t in z)
    
    def extract_context_feat( # 返回的是多个张量的元组，分别是多尺度特征和不同尺度的目标掩码
            self,
            batch_inputs: Tensor,
            batch_data_samples: SampleList,
            vocab_embeddings: Tensor=None) -> Tuple[Tuple[Tensor], Tensor]:

        features_m_bcff = []
        """Extract Image features."""
        
        inp_bchw = batch_inputs
        # step1. Multi-Scale Mask
        # 用mask方法可以自动分配上下文块和目标块的掩码
        h_context_mask_b1ff, h_target_mask_b1ff  = self.mask(inp_bchw.shape[0], inp_bchw.device, f_size = 20)  # (B, 1, f, f)
        # 将上下文块和目标块的高分辨率的掩码拓展到中低分辨率
        m_context_mask_b1ff = h_context_mask_b1ff.repeat_interleave(2, 2).repeat_interleave(2, 3)  # (B, 1, fx2, fx2)
        l_context_mask_b1ff = h_context_mask_b1ff.repeat_interleave(4, 2).repeat_interleave(4, 3)  # (B, 1, fx4, fx4)
        m_target_mask_b1ff = h_target_mask_b1ff.repeat_interleave(2, 2).repeat_interleave(2, 3)  # (B, 1, fx2, fx2)
        l_target_mask_b1ff = h_target_mask_b1ff.repeat_interleave(4, 2).repeat_interleave(4, 3)  # (B, 1, fx4, fx4)
        
        # repeat_interleave函数是将张量的某个维度进行重复扩展,repeat_interleave(32,3)是指在第3个维度上每个元素重复32次
        # 拓展后的分辨率通常对应原始图像的分辨率，所以可以用于指定哪些区域是模糊的
        active_b1hw = h_context_mask_b1ff.repeat_interleave(32, 2).repeat_interleave(32, 3)  # (B, 1, H, W)

        blurred_bchw = self.apply_gaussian_blur(inp_bchw, kernel_size=15, sigma=15.0) # 对输入的图像进行高斯模糊处理
        
        # step2. Encode image
        blurred_bchw = inp_bchw * active_b1hw + blurred_bchw * (~active_b1hw) # 将模糊图像和原始图像合并，用active_b1hw指定哪些区域使用模糊
        
        # neck only processes image feats
        features_bcff = self.backbone(blurred_bchw) # 使用backbone和neck提取图像特征，这里的backbone和neck都是yolov8的，分别是darknet和pafpn
        
        features_bcff = self.neck(features_bcff)
        
        # step3. Fill-in Multi-Scale mask tokens
        l_mask_tokens = self.l_mask_token.expand_as(features_bcff[0]) # expands singleton dimensions to match the shape of low-level features_bcff
        m_mask_tokens = self.m_mask_token.expand_as(features_bcff[1]) # expands singleton dimensions to match the shape of mid-level features_bcff
        h_mask_tokens = self.h_mask_token.expand_as(features_bcff[2]) # expands singleton dimensions to match the shape of high-level features_bcff
        # where context_mask_b1ff is True, use features_bcff, where it's False (i.e. where it masked out a patch) use mask_tokens
        features_m_bcff.append(torch.where(l_context_mask_b1ff.expand_as(features_bcff[0]).cuda(), features_bcff[0], l_mask_tokens.to(features_bcff[0].dtype).cuda()))   # fill in empty (non-active) positions with [mask] tokens
        features_m_bcff.append(torch.where(m_context_mask_b1ff.expand_as(features_bcff[1]).cuda(), features_bcff[1], m_mask_tokens.to(features_bcff[1].dtype).cuda()))   # fill in empty (non-active) positions with [mask] tokens
        features_m_bcff.append(torch.where(h_context_mask_b1ff.expand_as(features_bcff[2]).cuda(), features_bcff[2], h_mask_tokens.to(features_bcff[2].dtype).cuda()))   # fill in empty (non-active) positions with [mask] tokens
        
        return features_m_bcff, h_target_mask_b1ff, m_target_mask_b1ff, l_target_mask_b1ff


    def predict(self,
                    batch_inputs: Tensor,
                    batch_data_samples: SampleList,
                    rescale: bool = True) -> SampleList:
            """Predict results from a batch of inputs and data samples with post-
            processing.
            """

            txt_feats, img_feats = self.extract_target_feat(batch_inputs,
                                                    batch_data_samples)

            # self.bbox_head.num_classes = self.num_test_classes
            self.bbox_head.num_classes = txt_feats[0].shape[0]
            results_list = self.bbox_head.predict(img_feats,
                                                txt_feats,
                                                batch_data_samples,
                                                rescale=rescale)

            batch_data_samples = self.add_pred_to_datasample(
                batch_data_samples, results_list)
            return batch_data_samples

    def deploy(self, batch_inputs: Tensor, vocab_embeddings: Tensor = None):

        batch_inputs = self.data_preprocessor.deploy(batch_inputs)
        txt_feats, img_feats = self.extract_target_feat(batch_inputs, batch_data_samples=None, vocab_embeddings=vocab_embeddings)
        results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        txt_feats, img_feats = self.extract_target_feat(batch_inputs,
                                                 batch_data_samples)
        results = self.bbox_head.forward(img_feats, txt_feats)
        return results
    

    def reparameterize(self, texts: List[List[str]]) -> None:
        # encode text embeddings into the detector
        self.texts = texts
        self.text_feats = self.backbone_text(texts)


