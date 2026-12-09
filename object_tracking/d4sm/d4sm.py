import os
import sys
from logging import getLogger

import ailia
import cv2
import numpy as np
from d4sm_utils import D4SMTracker, load_video_frames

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


def recognize_from_video(models):
    video_path = args.video if args.video else args.input[0]
    frames, frame_rate = load_video_frames(video_path)
    if args.mask_path:
        init_regions = [{"mask": mask} for mask in load_masks(args.mask_path)]
    else:
        init_regions = [{"bbox": bbox} for bbox in load_txt(args.txt_path)]
    video_height, video_width = frames[0].shape[:2]

    tracker = D4SMTracker(models, onnx=args.onnx)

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
