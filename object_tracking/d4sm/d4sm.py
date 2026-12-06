import os
import sys
from logging import getLogger

import ailia
import cv2
import numpy as np
from PIL import Image

# import original modules
sys.path.append("../../util")
from arg_utils import get_base_parser, get_savepath, update_parser  # noqa
from model_utils import check_and_download_models  # noqa

logger = getLogger(__name__)


# ======================
# Parameters
# ======================

MODEL_TYPES = ["large", "base_plus", "small", "tiny"]
REMOTE_PATH = "https://storage.googleapis.com/ailia-models/d4sm/"

VIDEO_PATH = "demo.mp4"
SAVE_VIDEO_PATH = "output.mp4"

IMAGE_SIZE = 1024
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# memory bank settings
NUM_MASKMEM = 7
MAX_OBJ_PTRS_IN_ENCODER = 16
MAX_RAM = 3
MAX_DRM = 3
UPDATE_DELTA = 5
MAX_BATCH_SZ = 200
FILL_HOLE_AREA = 8

HIDDEN_DIM = 256
MEM_DIM = 64

COLOR_PALETTE = [
    (255, 0, 0),
    (255, 255, 0),
    (0, 0, 255),
    (0, 255, 255),
    (255, 255, 255),
    (60, 179, 113),
    (238, 130, 238),
    (230, 126, 34),
    (204, 204, 255),
]

this_dir = os.path.dirname(os.path.abspath(__file__))


# ======================
# Arguemnt Parser Config
# ======================

parser = get_base_parser("D4SM", VIDEO_PATH, SAVE_VIDEO_PATH)
parser.add_argument(
    "--txt_path",
    type=str,
    default="bbox.txt",
    help="the .txt file contains the bounding boxes of the first frame in x,y,w,h format, one object per line",
)
parser.add_argument(
    "--mask_path",
    type=str,
    nargs="+",
    default=None,
    help="mask images of the first frame, one object per file. if specified, the tracker is initialized with the masks instead of the bounding boxes",
)
parser.add_argument(
    "-m", "--model_type", default="large", choices=MODEL_TYPES, help="model type"
)
parser.add_argument("--onnx", action="store_true", help="execute onnxruntime version.")
args = update_parser(parser)


# ======================
# Secondary Functions
# ======================


def load_txt(txt_path):
    with open(txt_path, "r") as f:
        lines = [line for line in f.readlines() if line.strip()]
    bboxes = [list(map(float, line.split(","))) for line in lines]
    return bboxes


def load_masks(mask_paths):
    masks = [cv2.imread(path, cv2.IMREAD_GRAYSCALE) for path in mask_paths]
    masks = [(mask > 0).astype(np.uint8) for mask in masks]
    return masks


def load_video_frames(input_path):
    cap = cv2.VideoCapture(input_path)
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames, frame_rate


def preprocess_image(img):
    img = img[:, :, ::-1]  # BGR -> RGB
    img = np.array(Image.fromarray(img).resize((IMAGE_SIZE, IMAGE_SIZE)))

    img = img / 255.0
    img = img.astype(np.float32)
    img = (img - IMG_MEAN) / IMG_STD
    img = img.transpose(2, 0, 1)  # HWC -> CHW
    img = np.expand_dims(img, axis=0)

    return img


def get_1d_sine_pe(pos_inds, dim, temperature=10000):
    """
    Get 1D sine positional embedding as in the original Transformer paper.
    """
    pe_dim = dim // 2
    dim_t = np.arange(pe_dim, dtype=np.float32)
    dim_t = temperature ** (2 * (dim_t // 2) / pe_dim)

    pos_embed = np.expand_dims(pos_inds, axis=-1) / dim_t
    pos_embed = np.concatenate([np.sin(pos_embed), np.cos(pos_embed)], axis=-1)
    return pos_embed.astype(np.float32)


def round_to_bfloat16(x):
    # the memory features are kept with bfloat16 precision (round to nearest even)
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)


def antialias_weights(in_size, out_size):
    # bilinear (triangle) filter whose support is widened by the scale factor when downsampling
    scale = in_size / out_size
    support = max(scale, 1.0)
    weights = np.zeros((out_size, in_size), dtype=np.float32)
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        x = (np.arange(xmin, xmax) - center + 0.5) / support
        w = np.clip(1.0 - np.abs(x), 0.0, None)
        weights[i, xmin:xmax] = w / w.sum()
    return weights


def resize_antialias(img, height, width):
    # bilinear resize of a 2D float image with antialiasing
    img = antialias_weights(img.shape[0], height) @ img.astype(np.float32)
    img = img @ antialias_weights(img.shape[1], width).T
    return img


def resize_masks(masks, height, width):
    # bilinear upsampling of low-res mask logits (N, C, h, w) to the video resolution
    n, c = masks.shape[:2]
    out = np.zeros((n, c, height, width), dtype=np.float32)
    for i in range(n):
        for j in range(c):
            out[i, j] = cv2.resize(
                masks[i, j], (width, height), interpolation=cv2.INTER_LINEAR
            )
    return out


def fill_holes_in_mask_scores(mask, max_area):
    """
    Fill small holes in mask scores (N, 1, h, w) with area under `max_area`.
    Holes are connected background regions, where the mask score is not positive.
    """
    mask = mask.copy()
    for i in range(len(mask)):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (mask[i, 0] <= 0).astype(np.uint8), connectivity=8
        )
        areas = stats[:, cv2.CC_STAT_AREA][labels]
        is_hole = (labels > 0) & (areas <= max_area)
        mask[i, 0][is_hole] = 0.1
    return mask


def mask_to_box(mask):
    x_ = np.where(mask.sum(0) > 0)[0]
    y_ = np.where(mask.sum(1) > 0)[0]
    x0, x1 = x_.min(), x_.max()
    y0, y1 = y_.min(), y_.max()
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


def box_overlap(box1, box2):
    """
    IoU of two (x, y, w, h) boxes, counted in pixels.
    Two boxes whose union covers only a single row or column are regarded as identical.
    """
    l1, t1, r1, b1 = box1[0], box1[1], box1[0] + box1[2] - 1, box1[1] + box1[3] - 1
    l2, t2, r2, b2 = box2[0], box2[1], box2[0] + box2[2] - 1, box2[1] + box2[3] - 1
    if min(l1, l2) >= max(r1, r2) or min(t1, t2) >= max(b1, b2):
        return 1.0

    iw = max(0, min(r1, r2) - max(l1, l2) + 1)
    ih = max(0, min(b1, b2) - max(t1, t2) + 1)
    intersection = iw * ih
    union = box1[2] * box1[3] + box2[2] * box2[3] - intersection
    return intersection / union


def keep_largest_component(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    largest_component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    filtered_mask = np.zeros_like(mask)
    filtered_mask[labels == largest_component] = 1
    return filtered_mask


def overlay_mask(img, mask, color, alpha=0.6, line_width=1):
    m_bin = mask > 0
    img[m_bin] = alpha * img[m_bin] + (1 - alpha) * np.array(color)
    contours, _ = cv2.findContours(
        m_bin.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(img, contours, -1, color, line_width)


def overlay_rectangle(img, rect, color, line_width=1):
    tl = (int(round(rect[0])), int(round(rect[1])))
    br = (int(round(rect[0] + rect[2])), int(round(rect[1] + rect[3])))
    cv2.rectangle(img, tl, br, color, line_width)


# ======================
# Main functions
# ======================


class D4SMTracker:
    """Multi-object tracker with the distractor-aware memory (RAM + DRM) on SAM 2.1."""

    def __init__(self, models):
        self.image_encoder = models["image_encoder"]
        self.sam_heads = models["sam_heads"]
        self.memory_encoder = models["memory_encoder"]
        self.memory_attention = models["memory_attention"]

        self.maskmem_tpos_enc = models["maskmem_tpos_enc"]
        self.no_mem_embed = models["no_mem_embed"]
        self.obj_ptr_tpos_proj_weight = models["obj_ptr_tpos_proj_weight"]
        self.obj_ptr_tpos_proj_bias = models["obj_ptr_tpos_proj_bias"]

        self.img_width = None
        self.img_height = None
        self.frame_index = 0
        self.maskmem_pos_enc = None

        self.per_object_outputs_all = {}
        self.per_object_obj_ptr = {}
        self.add_to_drm_next = {}
        self.all_obj_ids = []
        self.next_obj_id = 1
        self.object_sizes = []
        self.last_added = []

    def run(self, net, feed):
        if not args.onnx:
            return net.predict(feed)
        return net.run(None, feed)

    def get_features(self, img):
        img = preprocess_image(img)
        backbone_fpn_0, backbone_fpn_1, backbone_fpn_2, vision_pos_enc_2 = self.run(
            self.image_encoder, {"image": img}
        )
        return backbone_fpn_0, backbone_fpn_1, backbone_fpn_2, vision_pos_enc_2

    def forward_sam_heads(
        self,
        backbone_features,
        point_coords,
        point_labels,
        high_res_features,
        multimask_output,
        mask_inputs=None,
    ):
        has_mask_input = mask_inputs is not None
        if not has_mask_input:
            mask_inputs = np.zeros((1, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        output = self.run(
            self.sam_heads,
            {
                "backbone_features": backbone_features,
                "point_coords": point_coords,
                "point_labels": point_labels,
                "high_res_features_0": high_res_features[0],
                "high_res_features_1": high_res_features[1],
                "multimask_output": np.array(multimask_output, dtype=np.int64),
                "mask_inputs": mask_inputs,
                "has_mask_input": np.array(has_mask_input, dtype=np.int64),
            },
        )
        low_res_multimasks, ious, low_res_masks, obj_ptr, object_score_logits = output
        return low_res_multimasks, ious, low_res_masks, obj_ptr, object_score_logits

    def encode_new_memory(
        self, pix_feat, pred_masks, object_score_logits, is_mask_from_pts
    ):
        maskmem_features, maskmem_pos_enc = self.run(
            self.memory_encoder,
            {
                "pix_feat": pix_feat,
                "pred_masks": pred_masks,
                "object_score_logits": object_score_logits,
                "is_mask_from_pts": np.array(is_mask_from_pts, dtype=np.int64),
            },
        )
        return round_to_bfloat16(maskmem_features), maskmem_pos_enc

    def initialize(self, img, init_regions):
        self.frame_index = 0
        if self.img_width is None or self.img_height is None:
            self.img_height, self.img_width = img.shape[:2]

        backbone_fpn_0, backbone_fpn_1, backbone_fpn_2, _ = self.get_features(img)
        high_res_features = [backbone_fpn_0, backbone_fpn_1]

        # the initial frame is encoded without any memory, only with the no-memory embedding
        vision_feats = backbone_fpn_2.reshape(1, HIDDEN_DIM, -1).transpose(2, 0, 1)
        pix_feat = vision_feats + self.no_mem_embed
        pix_feat = pix_feat.transpose(1, 2, 0).reshape(backbone_fpn_2.shape)

        self.object_sizes = []
        self.last_added = []

        # each region is given as either a mask or a bounding box
        for reg in init_regions:
            if "mask" in reg:
                mask_inputs = reg["mask"].astype(np.float32)
                if mask_inputs.shape != (IMAGE_SIZE, IMAGE_SIZE):
                    mask_inputs = resize_antialias(mask_inputs, IMAGE_SIZE, IMAGE_SIZE)
                    mask_inputs = (mask_inputs >= 0.5).astype(np.float32)

                # the mask itself is used as the output: only the object pointer comes from the model
                _, _, _, obj_ptr, object_score_logits = self.forward_sam_heads(
                    backbone_fpn_2,
                    np.zeros((1, 1, 2), dtype=np.float32),
                    -np.ones((1, 1), dtype=np.int32),
                    high_res_features,
                    multimask_output=False,
                    mask_inputs=mask_inputs[None, None],
                )
                # -10/+10 as logits for neg/pos pixels
                high_res_masks = mask_inputs * 20.0 - 10.0
                low_res_masks = resize_antialias(
                    high_res_masks, IMAGE_SIZE // 4, IMAGE_SIZE // 4
                )[None, None]
            else:
                bbox = reg["bbox"]
                box = np.array(
                    [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]],
                    dtype=np.float32,
                )
                point_coords = box.reshape(1, 2, 2)
                point_coords = point_coords / np.array(
                    [self.img_width, self.img_height], dtype=np.float32
                )
                point_coords = point_coords * IMAGE_SIZE
                point_labels = np.array([[2, 3]], dtype=np.int32)

                _, _, low_res_masks, obj_ptr, object_score_logits = (
                    self.forward_sam_heads(
                        pix_feat,
                        point_coords,
                        point_labels,
                        high_res_features,
                        multimask_output=False,
                    )
                )
            low_res_masks = fill_holes_in_mask_scores(low_res_masks, FILL_HOLE_AREA)

            maskmem_features, maskmem_pos_enc = self.encode_new_memory(
                backbone_fpn_2,
                low_res_masks,
                object_score_logits,
                is_mask_from_pts=True,
            )
            if self.maskmem_pos_enc is None:
                self.maskmem_pos_enc = maskmem_pos_enc[0:1]

            self.per_object_outputs_all[self.next_obj_id] = [
                {
                    "maskmem_features": maskmem_features,
                    "is_init": True,
                    "frame_idx": self.frame_index,
                    "is_drm": False,
                }
            ]
            self.per_object_obj_ptr[self.next_obj_id] = [
                {
                    "obj_ptr": obj_ptr,
                    "frame_idx": self.frame_index,
                    "is_init": True,
                }
            ]
            self.add_to_drm_next[self.next_obj_id] = None
            self.all_obj_ids.append(self.next_obj_id)
            self.next_obj_id += 1
            self.object_sizes.append([])
            self.last_added.append(-1)

    def prepare_memory_conditioned_features(
        self, vision_feats, vision_pos_embeds, obj_ids
    ):
        """Fuse the current frame's visual feature map with each object's memory."""
        per_obj_memory, per_obj_memory_pos = [], []
        per_obj_obj_ptrs, per_obj_obj_pos = [], []
        for obj_id in obj_ids:
            obj_mem = self.per_object_outputs_all[obj_id]
            memory, memory_pos = [], []
            for idx, mem_el in enumerate(obj_mem):
                memory.append(mem_el["maskmem_features"])
                # the initial frame and DRM frames share the most distant temporal position
                if mem_el["is_init"] or mem_el["is_drm"]:
                    maskmem_tpos_enc = self.maskmem_tpos_enc[-1]
                else:
                    maskmem_tpos_enc = self.maskmem_tpos_enc[len(obj_mem) - idx - 1]
                memory_pos.append(
                    self.maskmem_pos_enc + maskmem_tpos_enc.transpose(2, 0, 1)[None]
                )

            obj_mem_obj_ptr = self.per_object_obj_ptr[obj_id]
            obj_ptrs = [ptr_el["obj_ptr"] for ptr_el in obj_mem_obj_ptr]
            obj_pos = [
                self.frame_index if idx == 0 else len(obj_mem_obj_ptr) - idx
                for idx in range(len(obj_mem_obj_ptr))
            ]
            max_delta_t = max(1, len(obj_mem_obj_ptr) - 1)
            obj_pos = np.array(obj_pos, dtype=np.float32) / np.float32(max_delta_t)
            obj_pos = get_1d_sine_pe(obj_pos, dim=HIDDEN_DIM)
            obj_pos = (
                obj_pos @ self.obj_ptr_tpos_proj_weight.T + self.obj_ptr_tpos_proj_bias
            )

            per_obj_memory.append(np.concatenate(memory, axis=0))
            per_obj_memory_pos.append(np.concatenate(memory_pos, axis=0))
            per_obj_obj_ptrs.append(np.concatenate(obj_ptrs, axis=0))
            per_obj_obj_pos.append(obj_pos)

        # objects with the same number of memory elements are processed together
        per_obj_nmem_dict = {}
        for obj_idx in range(len(obj_ids)):
            nmem_el = (
                per_obj_memory[obj_idx].shape[0] * per_obj_memory[obj_idx].shape[1]
                + per_obj_obj_ptrs[obj_idx].shape[0]
            )
            per_obj_nmem_dict.setdefault(nmem_el, []).append(obj_idx)

        per_obj_pix_feat_with_mem = [None] * len(obj_ids)
        tokens_per_ptr = HIDDEN_DIM // MEM_DIM
        for obj_idxs in per_obj_nmem_dict.values():
            multi_memory, multi_memory_pos = [], []
            for obj_idx in obj_idxs:
                n_mem = per_obj_memory[obj_idx].shape[0]
                memory = (
                    per_obj_memory[obj_idx]
                    .reshape(n_mem, MEM_DIM, -1)
                    .transpose(0, 2, 1)
                    .reshape(-1, MEM_DIM)
                )
                memory_pos = (
                    per_obj_memory_pos[obj_idx]
                    .reshape(n_mem, MEM_DIM, -1)
                    .transpose(0, 2, 1)
                    .reshape(-1, MEM_DIM)
                )

                # split a pointer into (HIDDEN_DIM // MEM_DIM) tokens
                obj_ptrs = per_obj_obj_ptrs[obj_idx].reshape(-1, MEM_DIM)
                obj_pos = np.repeat(
                    per_obj_obj_pos[obj_idx][:, None, :], tokens_per_ptr, axis=1
                ).reshape(-1, MEM_DIM)
                num_obj_ptr_tokens = obj_ptrs.shape[0]

                multi_memory.append(
                    np.concatenate([memory, obj_ptrs], axis=0)[:, None, :]
                )
                multi_memory_pos.append(
                    np.concatenate([memory_pos, obj_pos], axis=0)[:, None, :]
                )

            n_obj = len(obj_idxs)
            curr = np.repeat(vision_feats, n_obj, axis=1)
            curr_pos = np.repeat(vision_pos_embeds, n_obj, axis=1)
            pix_feat_with_mem = self.run(
                self.memory_attention,
                {
                    "curr": curr,
                    "curr_pos": curr_pos,
                    "memory": np.concatenate(multi_memory, axis=1).astype(np.float32),
                    "memory_pos": np.concatenate(multi_memory_pos, axis=1).astype(
                        np.float32
                    ),
                    "num_obj_ptr_tokens": np.array(num_obj_ptr_tokens, dtype=np.int64),
                },
            )[0]
            for i, obj_idx in enumerate(obj_idxs):
                feat = pix_feat_with_mem[:, i].transpose(1, 0)
                per_obj_pix_feat_with_mem[obj_idx] = feat.reshape(1, HIDDEN_DIM, 64, 64)

        return np.concatenate(per_obj_pix_feat_with_mem, axis=0)

    def track(self, img):
        self.frame_index += 1

        backbone_fpn_0, backbone_fpn_1, backbone_fpn_2, vision_pos_enc_2 = (
            self.get_features(img)
        )
        high_res_features = [backbone_fpn_0, backbone_fpn_1]
        vision_feats = backbone_fpn_2.reshape(1, HIDDEN_DIM, -1).transpose(2, 0, 1)
        vision_pos_embeds = vision_pos_enc_2.reshape(1, HIDDEN_DIM, -1).transpose(
            2, 0, 1
        )

        # objects are processed in groups of at most MAX_BATCH_SZ
        outputs = []
        for i in range(0, len(self.all_obj_ids), MAX_BATCH_SZ):
            obj_ids = self.all_obj_ids[i : i + MAX_BATCH_SZ]
            pix_feat = self.prepare_memory_conditioned_features(
                vision_feats, vision_pos_embeds, obj_ids
            )

            # no prompt during tracking: a single padding point
            n_obj = len(obj_ids)
            point_coords = np.zeros((n_obj, 1, 2), dtype=np.float32)
            point_labels = -np.ones((n_obj, 1), dtype=np.int32)
            low_res_multimasks, ious, low_res_masks, obj_ptr, object_score_logits = (
                self.forward_sam_heads(
                    pix_feat,
                    point_coords,
                    point_labels,
                    high_res_features,
                    multimask_output=True,
                )
            )
            maskmem_features, _ = self.encode_new_memory(
                backbone_fpn_2,
                low_res_masks,
                object_score_logits,
                is_mask_from_pts=False,
            )
            outputs.append(
                (low_res_multimasks, ious, low_res_masks, obj_ptr, maskmem_features)
            )
        low_res_multimasks, all_ious, pred_masks, obj_ptr, maskmem_features = [
            np.concatenate(x, axis=0) for x in zip(*outputs)
        ]

        pred_masks = fill_holes_in_mask_scores(pred_masks, FILL_HOLE_AREA)
        masks_out = resize_masks(pred_masks, self.img_height, self.img_width)
        m = [(m_[0] > 0).astype(np.uint8) for m_ in masks_out]
        n_pixels_pos = [m_single.sum() for m_single in m]

        alternative_masks_all = resize_masks(
            low_res_multimasks, self.img_height, self.img_width
        )
        alternative_masks_all = (alternative_masks_all > 0).astype(np.uint8)

        for obj_idx, obj_id in enumerate(self.all_obj_ids):
            # a DRM element postponed from the previous frame replaces the last RAM element
            if self.add_to_drm_next[obj_id]:
                obj_mem = self.per_object_outputs_all[obj_id]
                obj_mem[-1] = self.add_to_drm_next[obj_id]
                self.add_to_drm_next[obj_id] = None
                drm_idxs = [
                    i
                    for i, mem_el in enumerate(obj_mem)
                    if (not mem_el["is_init"] and mem_el["is_drm"])
                ]
                if len(drm_idxs) > MAX_DRM:
                    obj_mem.pop(drm_idxs[0])

            # update only if object is visible
            if n_pixels_pos[obj_idx] == 0:
                continue

            obj_mem = self.per_object_outputs_all[obj_id]

            obj_mem_obj_ptr = self.per_object_obj_ptr[obj_id]
            obj_mem_obj_ptr.append(
                {
                    "obj_ptr": obj_ptr[obj_idx : obj_idx + 1],
                    "frame_idx": self.frame_index,
                    "is_init": False,
                }
            )
            if len(obj_mem_obj_ptr) > MAX_OBJ_PTRS_IN_ENCODER:
                # remove the oldest non-initial pointer
                rem_idx = None
                for i, ptr_el in enumerate(obj_mem_obj_ptr):
                    if not ptr_el["is_init"]:
                        rem_idx = i
                        break
                if rem_idx:
                    obj_mem_obj_ptr.pop(rem_idx)

            per_obj_dict = {
                "maskmem_features": maskmem_features[obj_idx : obj_idx + 1],
                "is_init": False,
                "frame_idx": self.frame_index,
                "is_drm": False,
            }

            # RAM: the last frame is always kept; a new slot is opened every UPDATE_DELTA frames
            ram_idxs = [
                i
                for i, mem_el in enumerate(obj_mem)
                if (not mem_el["is_init"] and not mem_el["is_drm"])
            ]
            if len(ram_idxs) == 0:
                obj_mem.append(per_obj_dict)
            elif (obj_mem[ram_idxs[-1]]["frame_idx"] % UPDATE_DELTA) == 0:
                obj_mem.append(per_obj_dict)
            else:
                obj_mem[ram_idxs[-1]] = per_obj_dict

            # remove the oldest non-initial RAM element when the memory is full
            ram_idxs = [
                i
                for i, mem_el in enumerate(obj_mem)
                if (not mem_el["is_init"] and not mem_el["is_drm"])
            ]
            if len(ram_idxs) > MAX_RAM and len(obj_mem) > NUM_MASKMEM:
                obj_mem.pop(ram_idxs[0])

            # DRM update
            if MAX_DRM > 0:
                m_idx = np.argmax(all_ious[obj_idx])
                m_iou = all_ious[obj_idx][m_idx]
                alternative_masks = [
                    mask
                    for i, mask in enumerate(alternative_masks_all[obj_idx])
                    if i != m_idx
                ]

                # object size relative to the recent frames
                self.object_sizes[obj_idx].append(n_pixels_pos[obj_idx])
                if len(self.object_sizes[obj_idx]) > 1:
                    obj_sizes_ratio = n_pixels_pos[obj_idx] / np.median(
                        [
                            size
                            for size in self.object_sizes[obj_idx][-300:]
                            if size >= 1
                        ][-10:]
                    )
                else:
                    obj_sizes_ratio = -1

                # the chosen mask is reliable, its size is stable and enough frames have passed since the last DRM update
                if (
                    m_iou > 0.8
                    and 0.8 <= obj_sizes_ratio <= 1.2
                    and (
                        self.frame_index - self.last_added[obj_idx] > UPDATE_DELTA
                        or self.last_added[obj_idx] == -1
                    )
                ):
                    chosen_mask_np = m[obj_idx]
                    chosen_bbox = mask_to_box(chosen_mask_np)

                    # alternative masks outside the chosen mask (largest connected component only)
                    alternative_masks = [
                        np.logical_and(m_, np.logical_not(chosen_mask_np)).astype(
                            np.uint8
                        )
                        for m_ in alternative_masks
                    ]
                    alternative_masks = [
                        keep_largest_component(m_)
                        for m_ in alternative_masks
                        if np.sum(m_) >= 1
                    ]
                    if len(alternative_masks) > 0:
                        alternative_masks = [
                            np.logical_or(m_, chosen_mask_np).astype(np.uint8)
                            for m_ in alternative_masks
                        ]
                        alternative_bboxes = [
                            mask_to_box(m_) for m_ in alternative_masks
                        ]
                        ious = [
                            box_overlap(chosen_bbox, bbox)
                            for bbox in alternative_bboxes
                        ]

                        # an alternative mask extends far beyond the chosen one: a distractor is likely present
                        if np.min(np.array(ious)) <= 0.7:
                            self.last_added[obj_idx] = self.frame_index

                            per_obj_dict = {
                                "maskmem_features": maskmem_features[
                                    obj_idx : obj_idx + 1
                                ],
                                "is_init": False,
                                "frame_idx": self.frame_index,
                                "is_drm": True,
                            }
                            if self.frame_index == obj_mem[-1]["frame_idx"]:
                                # this frame is already in RAM; add it to DRM in the next frame
                                self.add_to_drm_next[obj_id] = per_obj_dict
                            else:
                                obj_mem.append(per_obj_dict)
                                if len(obj_mem) > NUM_MASKMEM:
                                    drm_idxs = [
                                        i
                                        for i, mem_el in enumerate(obj_mem)
                                        if (not mem_el["is_init"] and mem_el["is_drm"])
                                    ]
                                    if len(drm_idxs) > MAX_DRM:
                                        obj_mem.pop(drm_idxs[0])
                                    else:
                                        ram_idxs = [
                                            i
                                            for i, mem_el in enumerate(obj_mem)
                                            if (
                                                not mem_el["is_init"]
                                                and not mem_el["is_drm"]
                                            )
                                        ]
                                        obj_mem.pop(ram_idxs[0])

        return m


def recognize_from_video(models):
    video_path = args.video if args.video else args.input[0]
    frames, frame_rate = load_video_frames(video_path)
    if args.mask_path:
        init_regions = [{"mask": mask} for mask in load_masks(args.mask_path)]
    else:
        init_regions = [{"bbox": bbox} for bbox in load_txt(args.txt_path)]
    video_height, video_width = frames[0].shape[:2]

    tracker = D4SMTracker(models)

    # saves the result as a video file.
    video_output_path = get_savepath(args.savepath, SAVE_VIDEO_PATH, ext=".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_out = cv2.VideoWriter(
        video_output_path, fourcc, frame_rate, (video_width, video_height)
    )

    for frame_idx, img in enumerate(frames):
        logger.info(f"frame {frame_idx + 1}/{len(frames)}")
        vis = img[:, :, ::-1].copy()  # BGR -> RGB
        if frame_idx == 0:
            tracker.initialize(img, init_regions)
            for i, reg in enumerate(init_regions):
                color = COLOR_PALETTE[i % len(COLOR_PALETTE)]
                if "mask" in reg:
                    overlay_mask(vis, reg["mask"], color)
                else:
                    overlay_rectangle(vis, reg["bbox"], color)
        else:
            masks = tracker.track(img)
            for i, mask in enumerate(masks):
                overlay_mask(vis, mask, COLOR_PALETTE[i % len(COLOR_PALETTE)])
        video_out.write(vis[:, :, ::-1])

    video_out.release()

    logger.info(f"saved at : {video_output_path}")

    logger.info("Script finished successfully.")


def main():
    model_type = args.model_type
    names = ["image_encoder", "sam_heads", "memory_encoder", "memory_attention"]

    # model files check and download
    for name in names:
        check_and_download_models(
            f"{name}_{model_type}.onnx",
            f"{name}_{model_type}.onnx.prototxt",
            REMOTE_PATH,
        )

    env_id = args.env_id

    # initialize
    models = {}
    if not args.onnx:
        mem_mode = ailia.get_memory_mode(
            reduce_constant=True,
            ignore_input_with_initializer=True,
            reduce_interstage=False,
            reuse_interstage=True,
        )
        for name in names:
            models[name] = ailia.Net(
                f"{name}_{model_type}.onnx.prototxt",
                f"{name}_{model_type}.onnx",
                env_id=env_id,
                memory_mode=mem_mode,
            )
    else:
        import onnxruntime

        cuda = 0 < ailia.get_gpu_environment_id()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if cuda
            else ["CPUExecutionProvider"]
        )
        for name in names:
            models[name] = onnxruntime.InferenceSession(
                f"{name}_{model_type}.onnx", providers=providers
            )

    weight_dir = os.path.join(this_dir, "weights", model_type)
    for name in [
        "maskmem_tpos_enc",
        "no_mem_embed",
        "obj_ptr_tpos_proj_weight",
        "obj_ptr_tpos_proj_bias",
    ]:
        models[name] = np.load(os.path.join(weight_dir, f"{name}.npy"))

    recognize_from_video(models)


if __name__ == "__main__":
    main()
