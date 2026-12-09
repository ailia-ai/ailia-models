import os
import sys
from logging import getLogger

import ailia
import cv2
import numpy as np
from d4sm_utils import D4SMTracker, load_video_frames
from scipy.optimize import linear_sum_assignment
from tracking_demo_utils import (
    BirthCandidates,
    DuplicateMerger,
    MotionTrack,
    apply_merges,
    decode_outputs,
    mask_box,
    overlaps,
    postprocess_persons,
    preproc,
    render_frame,
    suppress_overlaps,
)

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

WEIGHT_YOLOX_PATH = "yolox_x.opt.onnx"
MODEL_YOLOX_PATH = "yolox_x.opt.onnx.prototxt"
REMOTE_YOLOX_PATH = "https://storage.googleapis.com/ailia-models/yolox/"

VIDEO_PATH = "demo.mp4"
SAVE_VIDEO_PATH = "output_tracking.mp4"

# person detection
DETECTION_SIZE = 1280
CONF_THRE = 0.15
NMS_THRE = 0.60
MIN_BOX_WIDTH = 6
MIN_BOX_HEIGHT = 15

# a detection is a candidate of a new person only above this confidence
NEW_CONF = 0.50
# a track without mask or detection is still drawn by the motion prediction for this long
HOLD_SECONDS = 60.0
# number of objects whose memory attention is computed at once (a larger batch needs more memory)
TRACKER_BATCH_SIZE = 2

this_dir = os.path.dirname(os.path.abspath(__file__))


# ======================
# Arguemnt Parser Config
# ======================

parser = get_base_parser("D4SM tracking demo", VIDEO_PATH, SAVE_VIDEO_PATH)
parser.add_argument(
    "-m", "--model_type", default="large", choices=MODEL_TYPES, help="model type"
)
parser.add_argument(
    "--birth_confirmations",
    type=int,
    default=3,
    choices=[2, 3, 4, 5],
    help="number of detections within 6 frames needed to add a new person",
)
parser.add_argument(
    "--duplicate_merge_seconds",
    type=float,
    default=2.0,
    help="a duplicate track contained in another one for this long is merged",
)
parser.add_argument(
    "--no_merge_duplicates",
    action="store_true",
    help="only hide duplicate tracks in each frame without merging them",
)
parser.add_argument("--onnx", action="store_true", help="execute onnxruntime version.")
args = update_parser(parser)


# ======================
# Main functions
# ======================


def detect_persons(net, img):
    """Person boxes (x, y, w, h) and confidences, sorted by position."""
    height, width = img.shape[:2]
    x, ratio = preproc(img, (DETECTION_SIZE, DETECTION_SIZE))
    if not args.onnx:
        output = net.run(x[None])
    else:
        output = net.run(None, {"images": x[None]})
    outputs = output[0]
    prediction = decode_outputs(outputs, (DETECTION_SIZE, DETECTION_SIZE))[0]
    boxes, scores = postprocess_persons(prediction, CONF_THRE, NMS_THRE)

    dets = []
    for (x1, y1, x2, y2), score in zip(boxes / ratio, scores):
        x1, x2 = np.clip([x1, x2], 0, width - 1)
        y1, y2 = np.clip([y1, y2], 0, height - 1)
        if x2 - x1 < MIN_BOX_WIDTH or y2 - y1 < MIN_BOX_HEIGHT:
            continue
        dets.append((np.array([x1, y1, x2 - x1, y2 - y1], float), float(score)))
    dets.sort(key=lambda det: (det[0][0], det[0][1]))
    return dets


class PersonTracker:
    """
    Tracks every person in a video: people found by the detector are added to D4SM,
    and a person without a mask is kept for a while by the motion prediction.
    """

    def __init__(self, tracker, detector, fps):
        self.tracker = tracker
        self.detector = detector
        self.fps = fps
        self.tracks = {}
        self.candidates = BirthCandidates(args.birth_confirmations)
        self.merger = DuplicateMerger(fps, args.duplicate_merge_seconds)
        self.retired = set()
        self.frame = 0

    def detect(self, img):
        return detect_persons(self.detector, img)

    def update(self, img):
        """Process the next frame and return the visible rows and the masks of the tracks."""
        self.frame += 1
        frame = self.frame
        fps = self.fps
        tracker = self.tracker
        tracks = self.tracks

        for pid, t in tracks.items():
            if pid not in self.retired:
                t.predict()
        masks = {}
        boxes = {}
        if tracker.all_obj_ids:
            result = tracker.track(img)
            masks = dict(zip(tracker.all_obj_ids, result))
            boxes = {pid: mask_box(m) for pid, m in masks.items()}
        dets = self.detect(img)

        # one-to-one matching prevents a detection from supporting two tracks
        pids = [pid for pid in tracks if pid not in self.retired]
        matched = {}
        used_dets = set()
        if pids and dets:
            scores = np.zeros((len(pids), len(dets)))
            for i, pid in enumerate(pids):
                t = tracks[pid]
                native = boxes.get(pid)
                for j, (box, conf) in enumerate(dets):
                    if native is not None:
                        iou, ios = overlaps(native, box)
                        scores[i, j] = max(iou, 0.5 * ios)
                    elif frame - t.last_seen <= fps:
                        iou, _ = overlaps(t.predict_box, box)
                        if iou >= 0.5 and conf >= 0.4:
                            scores[i, j] = iou
            aa, bb = linear_sum_assignment(1 - scores)
            for i, j in zip(aa, bb):
                if scores[i, j] >= 0.25:
                    matched[pids[i]] = j
                    used_dets.add(j)

        def covered(box):
            return any(
                overlaps(box, b)[0] >= 0.22 or overlaps(box, b)[1] >= 0.75
                for b in boxes.values()
                if b is not None
            )

        # a clipped body detection can contain an existing visible mask; it must not create a duplicate ID
        unexplained = []
        for j, (box, conf) in enumerate(dets):
            if j in used_dets:
                continue
            if not covered(box) and conf >= NEW_CONF:
                unexplained.append((box, conf))
        births = self.candidates.update(unexplained, frame, initial=frame == 1)
        births = [(b, c) for b, c in births if not covered(b)]

        birth_boxes = {}
        if births:
            obj_ids, init_masks = tracker.initialize(
                img, [{"bbox": b.tolist()} for b, c in births], frame_index=frame - 1
            )
            for pid, m, (det, conf) in zip(obj_ids, init_masks, births):
                masks[pid] = m
                box = mask_box(m)
                boxes[pid] = box
                tracks[pid] = MotionTrack(
                    pid, box if box is not None else det, frame, fps
                )
                birth_boxes[pid] = det
                logger.info(f"new person: ID {pid} at frame {frame}")

        frame_rows = []
        for pid, t in tracks.items():
            if pid in self.retired:
                continue
            native = boxes.get(pid)
            m = masks.get(pid)
            if native is not None:
                state = "MASK"
                box = native
                t.observe(box, frame)
            elif pid in matched:
                state = "DETECTION"
                box = dets[matched[pid]][0]
                t.observe(box, frame)
            elif t.first_frame == frame:
                state = "DETECTION"
                box = t.box
                t.observe(box, frame)
            else:
                state = "PRED"
                box = t.missing()
            gap = (frame - t.last_seen) / fps
            if gap > HOLD_SECONDS:
                continue
            x, y, w, h = box
            frame_rows.append(
                dict(
                    id=pid,
                    state=state,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    missing_seconds=gap,
                    mask_pixels=int(m.sum()) if m is not None else 0,
                    yolox_match=pid in matched,
                )
            )

        if not args.no_merge_duplicates:
            supported = {
                pid: dets[j][0] for pid, j in matched.items() if dets[j][1] >= NEW_CONF
            }
            supported.update(birth_boxes)
            merged = self.merger.update(frame, frame_rows, masks, supported)
            apply_merges(tracker, tracks, merged)
            for event in merged:
                self.retired.add(event["retired_id"])
                logger.info(
                    f"merged: ID {event['retired_id']} into ID {event['kept_id']} at frame {frame}"
                )
            frame_rows = [row for row in frame_rows if row["id"] not in self.retired]

        visible_rows, _ = suppress_overlaps(frame_rows, masks)
        return visible_rows, masks


def recognize_from_video(models):
    video_path = args.video if args.video else args.input[0]
    frames, fps = load_video_frames(video_path)
    total = len(frames)
    video_height, video_width = frames[0].shape[:2]

    tracker = D4SMTracker(models, onnx=args.onnx, max_batch_sz=TRACKER_BATCH_SIZE)
    person_tracker = PersonTracker(tracker, models["detector"], fps)

    # saves the result as a video file.
    video_output_path = get_savepath(args.savepath, SAVE_VIDEO_PATH, ext=".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_out = cv2.VideoWriter(
        video_output_path, fourcc, fps, (video_width, video_height)
    )

    for frame, img in enumerate(frames, 1):
        logger.info(f"frame {frame}/{total}")
        rows, masks = person_tracker.update(img)
        histories = {pid: t.history for pid, t in person_tracker.tracks.items()}
        vis = render_frame(img, rows, frame, total, fps, histories, masks)
        video_out.write(vis)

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
    check_and_download_models(WEIGHT_YOLOX_PATH, MODEL_YOLOX_PATH, REMOTE_YOLOX_PATH)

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
        detector = ailia.Net(MODEL_YOLOX_PATH, WEIGHT_YOLOX_PATH, env_id=env_id)
        detector.set_input_shape((1, 3, DETECTION_SIZE, DETECTION_SIZE))
    else:
        import onnx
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

        # the detector model has a fixed input size; it is changed to the detection size
        yolox = onnx.load(WEIGHT_YOLOX_PATH)
        input_dims = yolox.graph.input[0].type.tensor_type.shape.dim
        input_dims[2].dim_value = DETECTION_SIZE
        input_dims[3].dim_value = DETECTION_SIZE
        yolox.graph.output[0].type.tensor_type.shape.dim[1].dim_param = "anchors"
        del yolox.graph.value_info[:]
        detector = onnxruntime.InferenceSession(
            yolox.SerializeToString(), providers=providers
        )
    models["detector"] = detector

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
