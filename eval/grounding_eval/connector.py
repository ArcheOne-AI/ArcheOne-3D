"""Evaluation collator and adapters for detector-style predictions."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import List

import torch

from .data_types import GroundingInput


class GroundingCollator:
    """Create one prompt per category (text) or per retained GT box (oracle)."""

    def __init__(self, max_prompts_per_image=50, use_text_prompts=True,
                 text_query_prob=1.0, filter_empty_boxes=False, oracle_eval=False):
        if text_query_prob != 1.0 or filter_empty_boxes:
            raise ValueError("Evaluation requires text-only or oracle prompts and unfiltered images")
        self.max_prompts_per_image = max_prompts_per_image
        self.use_text_prompts = use_text_prompts
        self.oracle_eval = oracle_eval
        self.default_text = "visual"
        self.geometric_query_str = "geometric"

    def __call__(self, batch: List[dict]) -> GroundingInput:
        """Collate batch of per-image samples to GroundingInput.

        Args:
            batch: List of dicts, each containing:
                - images: (3, H, W)
                - boxes2d: (N_i, 4) pixel xyxy
                - boxes2d_classes: (N_i,) class indices
                - boxes2d_names: List[str] class names (optional)
                - boxes3d: (N_i, 7+) 3D box params
                - intrinsics: (3, 3)
                - masks2d: (N_i, H, W) binary masks (optional)

        Returns:
            GroundingInput with per-prompt batch
        """
        B = len(batch)
        if B == 0:
            raise ValueError("Cannot collate an empty batch")

        device = batch[0]["images"].device if batch[0]["images"].is_cuda else "cpu"

        # Collect image-level data
        # Images might be (3, H, W) or (1, 3, H, W) depending on data pipeline
        images_list = []
        for b in batch:
            img = b["images"]
            # Handle case where img might have extra batch dim
            if img.dim() == 4 and img.shape[0] == 1:
                img = img.squeeze(0)  # (1, 3, H, W) -> (3, H, W)
            images_list.append(img)
        images = torch.stack(images_list)  # (B, 3, H, W)
        intrinsics = torch.stack([b["intrinsics"] for b in batch])  # (B, 3, 3)
        H, W = images.shape[-2:]  # Use -2: and -1 for H, W to be safe

        # Collect metadata for evaluation/visualization
        sample_names = []
        dataset_name_list = []
        original_hw_list = []
        original_images_list = []
        original_intrinsics_list = []
        padding_list = []
        for b_idx, b in enumerate(batch):
            # sample_names - image identifier for evaluation
            if "sample_names" in b:
                sample_names.append(b["sample_names"])
            elif "image_id" in b:
                sample_names.append(b["image_id"])
            else:
                sample_names.append(None)

            # dataset_name - for evaluator to route to correct dataset
            if "dataset_name" in b:
                dataset_name_list.append(b["dataset_name"])
            else:
                dataset_name_list.append(None)

            # original_hw - for coordinate scaling back
            if "original_hw" in b:
                original_hw_list.append(b["original_hw"])
            else:
                original_hw_list.append(None)

            # original_images - unresized images for visualization
            if "original_images" in b:
                original_images_list.append(b["original_images"])
            else:
                original_images_list.append(None)

            # original_intrinsics - intrinsics before resize
            if "original_intrinsics" in b:
                original_intrinsics_list.append(b["original_intrinsics"])
            else:
                original_intrinsics_list.append(None)

            # padding - CenterPad offsets [pad_left, pad_right, pad_top, pad_bottom]
            if "padding" in b:
                padding_list.append(b["padding"])
            else:
                padding_list.append(None)

        # Collect depth maps for geometry backend supervision
        depth_maps_list = []
        for b in batch:
            # depth_maps - K.depth_maps key from dataset
            if "depth_maps" in b and b["depth_maps"] is not None:
                depth_maps_list.append(b["depth_maps"])
            else:
                depth_maps_list.append(None)

        # Stack depth maps if available (all images must have depth)
        depth_gt = None
        if depth_maps_list and all(d is not None for d in depth_maps_list):
            try:
                depth_gt = torch.stack(depth_maps_list, dim=0)  # (B, H, W) or (B, 1, H, W)
                if depth_gt.dim() == 3:
                    depth_gt = depth_gt.unsqueeze(1)  # (B, H, W) -> (B, 1, H, W)
            except (RuntimeError, TypeError):
                depth_gt = None

        # Convert to proper format (None if all are None)
        sample_names = sample_names if any(s is not None for s in sample_names) else None
        dataset_name = dataset_name_list if any(d is not None for d in dataset_name_list) else None
        original_hw = original_hw_list if any(h is not None for h in original_hw_list) else None
        padding = padding_list if any(p is not None for p in padding_list) else None
        original_images = None
        if any(img is not None for img in original_images_list):
            # Convert numpy arrays to tensors, then try stacking.
            # Different-sized images (e.g. cross-dataset) cannot be stacked;
            # in that case keep as list for the visualizer.
            imgs = []
            for img in original_images_list:
                if img is None:
                    continue
                if not isinstance(img, torch.Tensor):
                    img = torch.as_tensor(img)
                imgs.append(img)
            if len(imgs) == 1:
                original_images = imgs[0].unsqueeze(0) if imgs[0].dim() == 3 else imgs[0]
            elif len(imgs) > 1:
                try:
                    original_images = torch.stack(imgs)
                except RuntimeError:
                    # Different shapes across batch - keep first only
                    original_images = imgs[0].unsqueeze(0) if imgs[0].dim() == 3 else imgs[0]
        original_intrinsics = None
        if any(intr is not None for intr in original_intrinsics_list):
            intrs = []
            for intr in original_intrinsics_list:
                if intr is None:
                    continue
                if not isinstance(intr, torch.Tensor):
                    intr = torch.as_tensor(intr)
                intrs.append(intr)
            try:
                original_intrinsics = torch.stack(intrs)
            except (RuntimeError, TypeError):
                original_intrinsics = None

        img_ids_list = []
        text_ids_list = []
        geo_boxes_list = []  # normalized cxcywh (for visual/geometry queries)
        query_types_list = []

        # Multi-instance targets: list of lists
        # gt_boxes2d_per_query[i] = list of normalized xyxy boxes for query i
        gt_boxes2d_per_query = []
        gt_boxes3d_per_query = []
        gt_category_ids_list = []

        # Ignore boxes per query (for negative loss suppression)
        ignore_boxes2d_per_query = []

        # Build unique text list
        unique_texts = []
        text_to_id = {}

        # Helper function to normalize box to xyxy [0,1]
        def normalize_box_xyxy(box_xyxy_raw):
            if isinstance(box_xyxy_raw, torch.Tensor):
                gt_box_norm = box_xyxy_raw.clone().float()
            else:
                gt_box_norm = torch.tensor(box_xyxy_raw, dtype=torch.float32)
            gt_box_norm[0::2] /= W
            gt_box_norm[1::2] /= H
            return gt_box_norm.to(device)

        # Helper function to convert xyxy to cxcywh
        def xyxy_to_cxcywh(box_norm_xyxy):
            cx = (box_norm_xyxy[0] + box_norm_xyxy[2]) / 2
            cy = (box_norm_xyxy[1] + box_norm_xyxy[3]) / 2
            w_box = box_norm_xyxy[2] - box_norm_xyxy[0]
            h_box = box_norm_xyxy[3] - box_norm_xyxy[1]
            return torch.tensor([cx, cy, w_box, h_box], device=device)

        if self.oracle_eval:
            # ========== Oracle Mode: Each GT box = one geometry prompt ==========
            # Following DetAny3D's GT prompt evaluation approach.
            # One-to-one mapping: each GT box becomes a separate geometry
            # prompt, model predicts 3D for each box independently.
            geo_text = self.geometric_query_str
            if geo_text not in text_to_id:
                text_to_id[geo_text] = len(unique_texts)
                unique_texts.append(geo_text)
            geo_text_id = text_to_id[geo_text]

            for img_idx, sample in enumerate(batch):
                boxes2d = sample.get("boxes2d")
                boxes3d = sample.get("boxes3d")
                class_ids = sample.get("boxes2d_classes")

                if boxes2d is None or len(boxes2d) == 0:
                    continue

                # During test, boxes2d are in original pixel space (test
                # transforms don't include ResizeBoxes2D / CenterPadBoxes2D).
                # Transform to padded pixel space using the SAME math as
                # _forward_test's inverse (subtract pad, divide scale), reversed:
                #   original -> padded: x * scale_x + pad_left
                # where scale_x = content_w / orig_w (from _forward_test)
                sample_hw = sample.get("original_hw", None)
                pad_info = sample.get("padding", None)

                if sample_hw is not None and pad_info is not None:
                    orig_h, orig_w = sample_hw
                    if isinstance(orig_h, torch.Tensor):
                        orig_h, orig_w = orig_h.item(), orig_w.item()
                    pad_left, pad_right, pad_top, pad_bottom = pad_info
                    if isinstance(pad_left, torch.Tensor):
                        pad_left = pad_left.item()
                        pad_right = pad_right.item()
                        pad_top = pad_top.item()
                        pad_bottom = pad_bottom.item()
                    content_w = W - pad_left - pad_right
                    content_h = H - pad_top - pad_bottom
                    scale_x = content_w / orig_w
                    scale_y = content_h / orig_h

                    def transform_box_to_padded(box_raw):
                        """Transform box: original pixel -> padded pixel."""
                        if isinstance(box_raw, torch.Tensor):
                            box = box_raw.clone().float()
                        else:
                            box = torch.tensor(box_raw, dtype=torch.float32)
                        box[0::2] = box[0::2] * scale_x + pad_left
                        box[1::2] = box[1::2] * scale_y + pad_top
                        return box
                else:
                    def transform_box_to_padded(box_raw):
                        if isinstance(box_raw, torch.Tensor):
                            return box_raw.clone().float()
                        return torch.tensor(box_raw, dtype=torch.float32)

                for box_idx in range(len(boxes2d)):
                    img_ids_list.append(img_idx)

                    # Category ID
                    if class_ids is not None:
                        cat_id = class_ids[box_idx]
                        if isinstance(cat_id, torch.Tensor):
                            cat_id = cat_id.item()
                    else:
                        cat_id = 0
                    gt_category_ids_list.append(cat_id)

                    # Geometry query type
                    query_types_list.append(2)  # GEOMETRY
                    text_ids_list.append(geo_text_id)

                    # Transform box to padded pixel space, then normalize
                    box_padded = transform_box_to_padded(boxes2d[box_idx])
                    box_norm_xyxy = normalize_box_xyxy(box_padded)
                    geo_boxes_list.append(xyxy_to_cxcywh(box_norm_xyxy))

                    # Target = this single box (one-to-one)
                    gt_boxes2d_per_query.append(
                        [normalize_box_xyxy(boxes2d[box_idx])]
                    )
                    if boxes3d is not None and box_idx < len(boxes3d):
                        gt_boxes3d_per_query.append(
                            [boxes3d[box_idx].to(device)]
                        )
                    else:
                        gt_boxes3d_per_query.append(None)
                    # Oracle mode: no ignore box suppression needed
                    ignore_boxes2d_per_query.append([])
        else:
            # ========== Standard Mode: Group by category ==========
            for img_idx, sample in enumerate(batch):
                boxes2d = sample.get("boxes2d")  # (N_i, 4) pixel xyxy
                boxes3d = sample.get("boxes3d")  # (N_i, 7+)
                class_ids = sample.get("boxes2d_classes")  # (N_i,)
                class_names = sample.get("boxes2d_names", None)  # List[str] or None

                if boxes2d is None or len(boxes2d) == 0:
                    continue

                cat_to_box_indices = defaultdict(list)
                for box_idx in range(len(boxes2d)):
                    if class_ids is not None:
                        cat_id = class_ids[box_idx]
                        if isinstance(cat_id, torch.Tensor):
                            cat_id = cat_id.item()
                    else:
                        cat_id = 0
                    cat_to_box_indices[cat_id].append(box_idx)

                # Group ignore boxes by category (for negative loss suppression)
                ignore_boxes2d_raw = sample.get("ignore_boxes2d", None)
                ignore_class_ids_raw = sample.get("ignore_class_ids", None)
                cat_to_ignore_indices = defaultdict(list)
                if (
                    ignore_boxes2d_raw is not None
                    and len(ignore_boxes2d_raw) > 0
                ):
                    for ign_idx in range(len(ignore_boxes2d_raw)):
                        ign_cat_id = int(ignore_class_ids_raw[ign_idx])
                        cat_to_ignore_indices[ign_cat_id].append(ign_idx)

                # Limit number of categories (queries) per image
                categories = list(cat_to_box_indices.keys())
                if len(categories) > self.max_prompts_per_image:
                    random.shuffle(categories)
                    categories = categories[:self.max_prompts_per_image]

                # ========== Create queries per category ==========
                for cat_id in categories:
                    box_indices = cat_to_box_indices[cat_id]

                    # Get category name for text
                    if self.use_text_prompts and class_names is not None:
                        cat_name = class_names[cat_id] if cat_id < len(class_names) else self.default_text
                    else:
                        cat_name = self.default_text

                    img_ids_list.append(img_idx)
                    gt_category_ids_list.append(cat_id)
                    query_types_list.append(0)
                    if cat_name not in text_to_id:
                        text_to_id[cat_name] = len(unique_texts)
                        unique_texts.append(cat_name)
                    text_ids_list.append(text_to_id[cat_name])
                    geo_boxes_list.append(None)
                    # Multi-instance targets: ALL boxes of this category
                    query_gt_boxes2d = []
                    query_gt_boxes3d = []
                    for box_idx in box_indices:
                        query_gt_boxes2d.append(normalize_box_xyxy(boxes2d[box_idx]))
                        if boxes3d is not None and box_idx < len(boxes3d):
                            query_gt_boxes3d.append(boxes3d[box_idx].to(device))
                    gt_boxes2d_per_query.append(query_gt_boxes2d)
                    gt_boxes3d_per_query.append(query_gt_boxes3d if query_gt_boxes3d else None)
                    # Collect ignore boxes for this category
                    ign_indices = cat_to_ignore_indices.get(cat_id, [])
                    query_ign = [normalize_box_xyxy(ignore_boxes2d_raw[i]) for i in ign_indices] if ign_indices and ignore_boxes2d_raw is not None else []
                    ignore_boxes2d_per_query.append(query_ign)
        N_prompts = len(img_ids_list)

        if N_prompts == 0:
            return GroundingInput(
                images=images,
                intrinsics=intrinsics,
                img_ids=torch.zeros(0, dtype=torch.long, device=device),
                text_ids=torch.zeros(0, dtype=torch.long, device=device),
                unique_texts=[self.default_text],
                sample_names=sample_names,
                dataset_name=dataset_name,
                original_hw=original_hw,
                original_images=original_images,
                original_intrinsics=original_intrinsics,
                padding=padding,
            )

        # Stack tensors
        img_ids = torch.tensor(img_ids_list, dtype=torch.long, device=device)
        text_ids = torch.tensor(text_ids_list, dtype=torch.long, device=device)

        # ========== Box prompts for visual queries ==========
        # geo_boxes: (N_prompts, 1, 4) - None for text-only queries
        geo_boxes = None
        geo_boxes_mask = None
        geo_box_labels = None

        # Check if any visual queries exist
        has_visual = any(g is not None for g in geo_boxes_list)
        if has_visual:
            # Stack geo_boxes, use zeros for text-only queries
            stacked_geo_boxes = []
            for g in geo_boxes_list:
                if g is not None:
                    stacked_geo_boxes.append(g)
                else:
                    stacked_geo_boxes.append(torch.zeros(4, device=device))
            geo_boxes = torch.stack(stacked_geo_boxes).unsqueeze(1)  # (N, 1, 4)

            # Mask: True = padding (i.e., text-only queries have no valid box)
            geo_boxes_mask = torch.tensor(
                [[g is None] for g in geo_boxes_list],
                dtype=torch.bool, device=device
            )  # (N, 1)

            # Labels: 1 for positive (valid) boxes
            geo_box_labels = torch.tensor(
                [[1 if g is not None else 0] for g in geo_boxes_list],
                dtype=torch.long, device=device
            )  # (N, 1)

        # ========== Multi-instance GT boxes: pad to (N_prompts, max_gt, 4) ==========
        # Find max number of targets per query (at least 1 for tensor shape)
        max_gt = max(
            (len(q) for q in gt_boxes2d_per_query), default=1
        )
        max_gt = max(max_gt, 1)  # Ensure at least 1 for padded tensor shape
        num_gts_list = []

        gt_boxes2d_padded = []
        for query_boxes in gt_boxes2d_per_query:
            n_gt = len(query_boxes)
            num_gts_list.append(n_gt)

            if n_gt == 0:
                # Negative query: all-zero padding, num_gts=0
                padded = [torch.zeros(4, device=device)] * max_gt
            elif n_gt < max_gt:
                # Pad with zeros
                padded = query_boxes + [torch.zeros(4, device=device)] * (max_gt - n_gt)
            else:
                padded = query_boxes
            gt_boxes2d_padded.append(torch.stack(padded))

        gt_boxes2d = torch.stack(gt_boxes2d_padded)  # (N_prompts, max_gt, 4)
        num_gts = torch.tensor(num_gts_list, dtype=torch.long, device=device)  # (N_prompts,)

        # 3D boxes (if available)
        gt_boxes3d = None
        if any(q is not None for q in gt_boxes3d_per_query):
            # Get 3D box dimension from first valid entry
            box3d_dim = None
            for q in gt_boxes3d_per_query:
                if q is not None and len(q) > 0:
                    box3d_dim = q[0].shape[-1]
                    break

            if box3d_dim is not None:
                gt_boxes3d_padded = []
                for query_boxes in gt_boxes3d_per_query:
                    if query_boxes is None or len(query_boxes) == 0:
                        # No 3D boxes for this query
                        padded = [torch.zeros(box3d_dim, device=device)] * max_gt
                    else:
                        n_gt = len(query_boxes)
                        if n_gt < max_gt:
                            padded = query_boxes + [torch.zeros(box3d_dim, device=device)] * (max_gt - n_gt)
                        else:
                            padded = query_boxes
                    gt_boxes3d_padded.append(torch.stack(padded))
                gt_boxes3d = torch.stack(gt_boxes3d_padded)  # (N_prompts, max_gt, box3d_dim)

        gt_category_ids = torch.tensor(gt_category_ids_list, dtype=torch.long, device=device)

        # ========== Ignore boxes: pad to (N_prompts, max_ignore, 4) ==========
        max_ignore = max(
            (len(q) for q in ignore_boxes2d_per_query), default=0
        )
        if max_ignore > 0:
            num_ignores_list = []
            ignore_padded = []
            for q in ignore_boxes2d_per_query:
                n_ign = len(q)
                num_ignores_list.append(n_ign)
                if n_ign < max_ignore:
                    padded = q + [
                        torch.zeros(4, device=device)
                    ] * (max_ignore - n_ign)
                else:
                    padded = q
                ignore_padded.append(torch.stack(padded))
            ignore_boxes2d_tensor = torch.stack(ignore_padded)
            num_ignores_tensor = torch.tensor(
                num_ignores_list, dtype=torch.long, device=device
            )
        else:
            ignore_boxes2d_tensor = None
            num_ignores_tensor = None

        # Query types: 0=TEXT, 1=VISUAL, 2=GEOMETRY
        query_types = torch.tensor(query_types_list, dtype=torch.long, device=device)

        return GroundingInput(
            images=images,
            intrinsics=intrinsics,
            img_ids=img_ids,
            text_ids=text_ids,
            unique_texts=unique_texts,
            geo_boxes=geo_boxes,
            geo_boxes_mask=geo_boxes_mask,
            geo_box_labels=geo_box_labels,
            gt_boxes2d=gt_boxes2d,
            gt_boxes3d=gt_boxes3d,
            num_gts=num_gts,
            gt_category_ids=gt_category_ids,
            ignore_boxes2d=ignore_boxes2d_tensor,
            num_ignores=num_ignores_tensor,
            query_types=query_types,
            # Metadata for evaluation/visualization
            sample_names=sample_names,
            dataset_name=dataset_name,
            original_hw=original_hw,
            original_images=original_images,
            original_intrinsics=original_intrinsics,
            padding=padding,
            # Depth ground truth for geometry backend supervision
            depth_gt=depth_gt,
            depth_mask=None,  # Not yet implemented
        )


class DatasetEvalConnector:
    """Eval connector that extracts from GroundingInput for evaluator.

    Same issue as the visualization connector: CallbackConnector doesn't work with
    dataclass. This connector manually extracts fields.
    """

    def __call__(self, prediction, data: GroundingInput) -> dict:
        """Extract evaluation data from dataclass + prediction.

        Args:
            prediction: Det3DOut NamedTuple from model.
            data: GroundingInput from collator.

        Returns:
            Dict with keys expected by Omni3DEvaluator.
        """
        return {
            "coco_image_id": data.sample_names,
            "dataset_names": data.dataset_name,
            "pred_boxes": prediction.boxes,
            "pred_scores": prediction.scores,
            "pred_classes": prediction.class_ids,
            "pred_boxes3d": prediction.boxes3d,
        }


class DetectionEvalConnector:
    """Eval connector for Detect3DEvaluator with GroundingInput.

    Unlike DatasetEvalConnector, this connector does not include dataset_names
    since Detect3DEvaluator.process_batch does not accept that argument.
    """

    def __call__(self, prediction, data: GroundingInput) -> dict:
        """Extract evaluation data from dataclass + prediction.

        Args:
            prediction: Det3DOut NamedTuple from model.
            data: GroundingInput from collator.

        Returns:
            Dict with keys expected by Detect3DEvaluator.process_batch.
        """
        return {
            "coco_image_id": data.sample_names,
            "pred_boxes": prediction.boxes,
            "pred_scores": prediction.scores,
            "pred_classes": prediction.class_ids,
            "pred_boxes3d": prediction.boxes3d,
        }
