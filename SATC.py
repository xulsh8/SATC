import cv2
import torch
import numpy as np
import torch.nn.functional as F
from typing import Dict, List

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

def split_mask(mask: torch.Tensor, area_threshold: float=1) -> Dict:
    # mask with shape(H, W)
    device = mask.device
    mask_np = mask.cpu().numpy().astype(np.uint8)
    area_threshold = mask.shape[0] * mask.shape[1] // area_threshold

    res_none_dict = {
        "masks": mask.unsqueeze(0)[:0].unsqueeze(1),  # (0, 1, H, W)
        "boxes": torch.zeros((0, 4), device=device),
        "keep": torch.ones(0, dtype=torch.bool, device=device)
    }

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_np, connectivity=8)

    if num_labels == 1:
        return res_none_dict

    split_masks = []
    bboxes = []
    keep = torch.ones(num_labels - 1, dtype=torch.bool, device=device)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] <= area_threshold:
            keep[label_id-1] = False
        component_mask = (labels == label_id)
        split_masks.append(component_mask)

        x = stats[label_id, cv2.CC_STAT_LEFT]
        y = stats[label_id, cv2.CC_STAT_TOP]
        w = stats[label_id, cv2.CC_STAT_WIDTH]
        h = stats[label_id, cv2.CC_STAT_HEIGHT]
        bboxes.append((x, y, x+w, y+h))

    if len(split_masks) == 0:
        return res_none_dict

    split_masks = np.stack(split_masks, axis=0)
    bboxes = np.stack(bboxes, axis=0)
    res_dict = {
        "masks": torch.from_numpy(split_masks).unsqueeze(1).to(device), # (num, 1, H, W)
        "boxes": torch.from_numpy(bboxes).to(device), # (num, 4)
        "keep": keep # (num)
    }
    return res_dict


class SemanticComparator:
    def __init__(self, device):
        self.device = device

    def semantic_match(self, state_1: Dict, state_2: Dict):
        mask_1, mask_2 = state_1["masks"].squeeze(1), state_2["masks"].squeeze(1)
        mask_data = torch.cat([mask_1, mask_2], dim=0)
        embed_data1 = state_1["embed_data"]
        embed_data2 = state_2["embed_data"]

        n, h, w = mask_data.shape
        n1 = mask_1.shape[0]
        embed_num = embed_data1.shape[0]

        se_scores = torch.zeros(n, dtype=torch.float32, device=self.device)
        for i in range(n):
            bmask = mask_data[i]
            for j in range(embed_num):
                embed_1 = embed_data1[[j]]
                embed_2 = embed_data2[[j]]
                embed_1 = F.interpolate(embed_1, size=(h, w), mode='bilinear').squeeze(0)  # with shape (1, c, h, w)
                embed_2 = F.interpolate(embed_2, size=(h, w), mode='bilinear').squeeze(0)

                obj_embed1 = torch.mean(embed_1[:, bmask], dim=-1)
                obj_embed2 = torch.mean(embed_2[:, bmask], dim=-1)
                score = 1 - F.cosine_similarity(obj_embed1, obj_embed2, dim=0, eps=1e-8)
                se_scores[i] = torch.max(se_scores[i], score)

        return se_scores[0: n1], se_scores[n1: n]

    def latent_match_for_label(self, mask_data, state_1: Dict, state_2: Dict):
        embed_data1 = state_1["embed_data"]
        embed_data2 = state_2["embed_data"]

        n, h, w = mask_data.shape
        embed_num = embed_data1.shape[0]
        embed_data1 = F.interpolate(embed_data1, size=(h, w), mode='bilinear')  # with shape (bs, c, h, w)
        embed_data2 = F.interpolate(embed_data2, size=(h, w), mode='bilinear')

        se_scores = torch.zeros(n, dtype=torch.float32, device=self.device)
        for i in range(n):
            bmask = mask_data[i]
            for j in range(embed_num):
                embed_1 = embed_data1[j]
                embed_2 = embed_data2[j]
                obj_embed1 = torch.mean(embed_1[:, bmask], dim=-1)
                obj_embed2 = torch.mean(embed_2[:, bmask], dim=-1)
                score = F.cosine_similarity(obj_embed1, obj_embed2, dim=0, eps=1e-8)
                se_scores[i] = torch.max(se_scores[i], score)

        return se_scores

class SpatialComparator:
    def __init__(self, device):
        self.device = device

    def spatial_match(self, state1: Dict, state2: Dict):
        n, k = state1["boxes"].shape[0], state2["boxes"].shape[0]
        sp_scores_1 = torch.ones(n, device=self.device)
        sp_scores_2 = torch.ones(k, device=self.device)
        if n == 0 or k == 0:
            return sp_scores_1, sp_scores_2

        bbox_iou_tensor = self.get_box_iou_tensor(state1["boxes"], state2["boxes"])
        box_idx = torch.where(bbox_iou_tensor)
        for i in range(box_idx[0].shape[0]):
            idx1 = box_idx[0][i]
            idx2 = box_idx[1][i]
            mask1 = state1["masks"][idx1]
            mask2 = state2["masks"][idx2]

            sp_score = 1 - self.get_mask_iou_tensor(mask1, mask2)
            sp_scores_1[idx1] = torch.min(sp_scores_1[idx1], sp_score)
            sp_scores_2[idx2] = torch.min(sp_scores_2[idx2], sp_score)

        return sp_scores_1, sp_scores_2

    @staticmethod
    def get_box_iou_tensor(boxes1: torch.Tensor, boxes2: torch.Tensor):
        b1 = boxes1[:, None, :]
        b2 = boxes2[None, :, :]

        inter_x1 = torch.max(b1[..., 0], b2[..., 0])
        inter_y1 = torch.max(b1[..., 1], b2[..., 1])
        inter_x2 = torch.min(b1[..., 2], b2[..., 2])
        inter_y2 = torch.min(b1[..., 3], b2[..., 3])

        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter_area = inter_w * inter_h

        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1[:, None] + area2[None, :] - inter_area

        return inter_area / (union + 1e-6)

    @staticmethod
    def get_mask_iou_tensor(masks1: torch.Tensor, masks2: torch.Tensor):
        masks1 = masks1.bool()
        masks2 = masks2.bool()
        inter = torch.logical_and(masks1, masks2).sum(dim=(1, 2))
        union = torch.logical_or(masks1, masks2).sum(dim=(1, 2))
        return inter / (union + 1e-6)

class SegmentTargetChange:
    def __init__(self,
                 tgt_prompt: List[str],
                 bkg_prompt: List[str],
                 confidence_threshold: float,
                 change_threshold: float=0.5,
                 ssc_threshold: float=0.5,
                 area_threshold: float=200,
                 use_not_change_mask: bool=False,
                 not_change_threshold: float=0,
                 device=torch.device('cuda'),
                 bpe_path: str="./assets/bpe_simple_vocab_16e6.txt.gz",
                 checkpoint_path:str="sam3/checkpoint/sam3.pt"
                 ):

        self.device = device

        self.tgt_words = tgt_prompt
        self.bkg_words = bkg_prompt
        self.foreground_prob = confidence_threshold * 0.5
        self.change_threshold = change_threshold
        self.ssc_threshold = ssc_threshold
        self.area_threshold = area_threshold

        self.use_not_change_mask = use_not_change_mask
        self.not_change_threshold = not_change_threshold

        model = build_sam3_image_model(bpe_path=bpe_path, checkpoint_path=checkpoint_path)
        self.processor = Sam3Processor(model, confidence_threshold=confidence_threshold, device=self.device)
        self.semantic_comp = SemanticComparator(device)
        self.spatial_comp = SpatialComparator(device)

    def segment_with_prompt(self, state, prompts: List[str]):
        n = len(prompts)
        h, w = state["original_height"], state["original_width"]

        # Early return if prompt is None
        if n == 0:
            mask_logit = torch.zeros((h, w), device=self.device)
            return mask_logit, state

        mask_logits = torch.zeros((n, h, w), device=self.device)

        state_res = {}
        for idx, word in enumerate(prompts):
            self.processor.reset_all_prompts(state)
            state = self.processor.set_text_prompt(state=state, prompt=[word])

            # save the target data
            for k, v in state.items():
                if k in ["masks", "boxes", "embed_data"]:
                    if k not in state_res:
                        state_res[k] = v
                    else:
                        state_res[k] = torch.cat([state_res[k], v], dim=0)

            # Get the Final Logits
            mask_len = state["masks_logits"].shape[0]
            if mask_len != 0:
                for mask_id in range(mask_len):
                    # state["mask_logits"] with shape (n, 1, h, w)
                    instance_logits = state["masks_logits"][mask_id].squeeze(1)
                    instance_score = state["scores"][mask_id] # state["scores"] shape: [200]
                    mask_logits[idx] = torch.max(mask_logits[idx], instance_logits * instance_score)

            semantic_logits = state["semantic_scores"]
            mask_logits[idx] = torch.max(mask_logits[idx], semantic_logits)
            mask_logits[idx] = mask_logits[idx] * state["presence_score"]

        mask_logits = mask_logits.max(0)[0] # mask_logit with shape (h, w)
        return mask_logits, state_res

    def segment_single_image(self, img):
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(img)

            bkg_mask_logits, bkg_state = self.segment_with_prompt(state, self.bkg_words)
            tgt_mask_logits, tgt_state = self.segment_with_prompt(state, self.tgt_words)

            semantic_mask = torch.gt(tgt_mask_logits, bkg_mask_logits) & (tgt_mask_logits >= self.foreground_prob)

            del bkg_state, state
            torch.cuda.empty_cache()

            _masks = tgt_state["masks"].squeeze(1) # (n, h, w)

            keep = (tgt_mask_logits * _masks).sum(dim=(1, 2)) > (bkg_mask_logits * _masks).sum(dim=(1, 2))
            tgt_state["masks"] = tgt_state["masks"][keep]
            tgt_state["boxes"] = tgt_state["boxes"][keep]

        return tgt_state, semantic_mask

    def predict(self, img1, img2):
        """
        input:
            img: with shape (c, h, w), RGB format
        output:
            diff_mask: with shape (n, h, w)
        """
        state_1, semantic_mask1 = self.segment_single_image(img1)
        state_2, semantic_mask2 = self.segment_single_image(img2)

        # Compare semantic mask
        semantic_stats1 = split_mask(semantic_mask1, area_threshold=self.area_threshold)
        semantic_stats2 = split_mask(semantic_mask2, area_threshold=self.area_threshold)
        sem_scores1, sem_scores2 = self.spatial_comp.spatial_match(semantic_stats1, semantic_stats2)
        dec_keep1 = (sem_scores1 >= 0.99) & semantic_stats1["keep"]
        dec_keep2 = (sem_scores2 >= 0.99) & semantic_stats2["keep"]
        sem_stats = {
            "masks": torch.cat([semantic_stats1["masks"][dec_keep1], semantic_stats2["masks"][dec_keep2]], dim=0),
            "boxes": torch.cat([semantic_stats1["boxes"][dec_keep1], semantic_stats2["boxes"][dec_keep2]], dim=0),
        }

        # Compare instance mask
        sp_scores1, sp_scores2 = self.spatial_comp.spatial_match(state_1, state_2)
        se_scores1, se_scores2 = self.semantic_comp.semantic_match(state_1, state_2)
        sp_scores1 = torch.where(sp_scores1 <= self.ssc_threshold, torch.tensor(0), torch.tensor(1))
        keep_change1 = sp_scores1 * se_scores1 >= self.change_threshold
        sp_scores2 = torch.where(sp_scores2 <= self.ssc_threshold, torch.tensor(0), torch.tensor(1))
        keep_change2 = sp_scores2 * se_scores2 >= self.change_threshold
        change_stats = {
            "masks": torch.cat([state_1["masks"][keep_change1], state_2["masks"][keep_change2]], dim=0),
            "boxes": torch.cat([state_1["boxes"][keep_change1], state_2["boxes"][keep_change2]], dim=0),
        }

        # Fuse the instance masks and semantic masks as the change masks
        sp_scores, dec_scores = self.spatial_comp.spatial_match(change_stats, sem_stats)
        dec_keep = dec_scores >= 0.99
        change_mask = torch.cat([change_stats["masks"], sem_stats["masks"][dec_keep]], dim=0).any(dim=0).squeeze(0)

        if self.use_not_change_mask:
            keep_not_change1 = sp_scores1 * se_scores1 <= self.not_change_threshold
            keep_not_change2 = sp_scores2 * se_scores2 <= self.not_change_threshold
            not_change_stats = {
                "masks": torch.cat([state_1["masks"][keep_not_change1], state_2["masks"][keep_not_change2]], dim=0),
                "boxes": torch.cat([state_1["boxes"][keep_not_change1], state_2["boxes"][keep_not_change2]], dim=0),
            }
            change_scores, unchange_scores = self.spatial_comp.spatial_match(change_stats, not_change_stats)
            change_keep = change_scores >= 0.99
            change_mask = change_stats["masks"][change_keep].any(dim=0).squeeze(0)

        return change_mask