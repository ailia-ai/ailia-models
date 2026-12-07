from collections import deque

import cv2
import numpy as np

# ======================
# Parameters
# ======================

# a redundant output region is hidden only for the frame; the tracker keeps its identity and memory
BOX_CONTAINMENT = 0.95
MINIMUM_AREA_RATIO = 0.25
MASK_CONTAINMENT = 0.90

# a duplicate track is retired only after its mask is found contained in another one in this many consecutive frames
MINIMUM_MERGE_OBSERVATIONS = 3


# ======================
# Detection
# ======================


def preproc(img, input_size, swap=(2, 0, 1)):
    padded_img = np.ones((input_size[0], input_size[1], 3), dtype=np.uint8) * 114
    r = min(input_size[0] / img.shape[0], input_size[1] / img.shape[1])
    resized_img = cv2.resize(
        img,
        (int(img.shape[1] * r), int(img.shape[0] * r)),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.uint8)
    padded_img[: int(img.shape[0] * r), : int(img.shape[1] * r)] = resized_img

    padded_img = padded_img.transpose(swap)
    padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
    return padded_img, r


def decode_outputs(outputs, img_size):
    grids = []
    expanded_strides = []
    for stride in [8, 16, 32]:
        hsize, wsize = img_size[0] // stride, img_size[1] // stride
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((*grid.shape[:2], 1), stride))
    grids = np.concatenate(grids, 1)
    expanded_strides = np.concatenate(expanded_strides, 1)

    outputs = outputs.copy()
    outputs[..., :2] = (outputs[..., :2] + grids) * expanded_strides
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * expanded_strides
    return outputs


def nms(boxes, scores, nms_thr):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= nms_thr)[0] + 1]
    return keep


def postprocess_persons(prediction, conf_thre, nms_thre):
    """
    Person boxes (x1, y1, x2, y2) and scores from the decoded YOLOX outputs (N, 85).
    A box belongs to the class with the highest score, and NMS runs within each class.
    """
    box = np.stack(
        [
            prediction[:, 0] - prediction[:, 2] / 2,
            prediction[:, 1] - prediction[:, 3] / 2,
            prediction[:, 0] + prediction[:, 2] / 2,
            prediction[:, 1] + prediction[:, 3] / 2,
        ],
        axis=1,
    )
    class_conf = prediction[:, 5:].max(axis=1)
    class_pred = prediction[:, 5:].argmax(axis=1)
    scores = prediction[:, 4] * class_conf

    is_person = (scores >= conf_thre) & (class_pred == 0)
    box, scores = box[is_person], scores[is_person]
    keep = nms(box, scores, nms_thre)
    return box[keep], scores[keep]


# ======================
# Geometry and motion
# ======================


def overlaps(a, b):
    """IoU and intersection over the smaller area of two (x, y, w, h) boxes."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    left = np.maximum(a[:2], b[:2])
    right = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    inter = float(np.maximum(0, right - left).prod())
    aa = float(a[2:].prod())
    bb = float(b[2:].prod())
    return inter / max(aa + bb - inter, 1e-6), inter / max(min(aa, bb), 1e-6)


def mask_box(mask):
    pixels = np.ascontiguousarray(mask, dtype=np.uint8)
    if cv2.countNonZero(pixels) < 16:
        return None
    return np.asarray(cv2.boundingRect(pixels), float)


class MotionTrack:
    """Constant-velocity Kalman filter on the box center and size of one person."""

    def __init__(self, pid, box, frame, fps=30):
        self.pid = pid
        self.first_frame = frame
        self.last_seen = frame
        self.fps = fps
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = 1 / fps
        self.kf.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        self.kf.processNoiseCov = np.diag(
            [0.03, 0.03, 0.03, 0.03, 5.0, 5.0, 0.01, 0.01]
        ).astype(np.float32)
        self.kf.measurementNoiseCov = np.diag([2.0, 2.0, 4.0, 4.0]).astype(np.float32)
        self.kf.errorCovPost = np.diag(
            [2.0, 2.0, 4.0, 4.0, 100.0, 100.0, 10.0, 10.0]
        ).astype(np.float32)
        self.kf.statePost = (
            np.r_[self.measurement(box), np.zeros(4)].astype(np.float32).reshape(8, 1)
        )
        self.kf.statePre = self.kf.statePost.copy()
        self.kf.errorCovPre = self.kf.errorCovPost.copy()
        self.box = np.asarray(box, float)
        self.history = deque(maxlen=45)
        self.predict_box = self.box.copy()

    @staticmethod
    def measurement(box):
        x, y, w, h = box
        return np.array([x + w / 2, y + h / 2, w, h], np.float32)

    @staticmethod
    def state_box(state):
        cx, cy, w, h = np.asarray(state).reshape(-1)[:4]
        w = max(float(w), 6)
        h = max(float(h), 15)
        return np.array([cx - w / 2, cy - h / 2, w, h], float)

    def predict(self):
        # width and height are held during absence; only the position is extrapolated
        state = self.kf.statePost
        state[6:] = 0
        self.kf.statePost = state
        state = self.kf.predict()
        self.predict_box = self.state_box(state)
        return self.predict_box

    def observe(self, box, frame):
        self.kf.correct(self.measurement(box).reshape(4, 1))
        self.box = np.asarray(box, float)
        self.last_seen = frame
        # limit an implausible speed caused by a partial mask changing its extent
        vmax = max(self.box[3] * 1.5, 30.0)
        state = self.kf.statePost
        state[4:6] = np.clip(state[4:6], -vmax, vmax)
        self.kf.statePost = state
        self.history.append((frame, (int(box[0] + box[2] / 2), int(box[1] + box[3]))))

    def missing(self):
        # the velocity decays exponentially, so the predicted box does not drift away
        state = self.kf.statePost
        state[4:6] *= np.exp(-1 / (self.fps * 1.5))
        self.kf.statePost = state
        return self.predict_box


class BirthCandidates:
    """
    Detections not explained by any track become a new person after they are confirmed over several frames.
    A candidate is confirmed by `min_hits` detections within 6 frames plus movement, or by a high mean confidence.
    """

    def __init__(self, min_hits=3):
        self.items = []
        self.min_hits = min_hits

    def update(self, boxes, frame, initial=False):
        self.items = [c for c in self.items if frame - c["last"] <= 5]
        used = set()
        ready = []
        for box, confidence in boxes:
            options = [
                (overlaps(box, c["box"])[0], i)
                for i, c in enumerate(self.items)
                if i not in used
            ]
            score, index = max(options, default=(0.0, -1))
            if score >= 0.3:
                c = self.items[index]
                c["box"] = np.asarray(box, float)
                c["last"] = frame
                c["hits"].append(frame)
                used.add(index)
            else:
                c = dict(box=np.asarray(box, float), last=frame, hits=deque(maxlen=5))
                c["hits"].append(frame)
                c["centers"] = deque(maxlen=8)
                c["scores"] = deque(maxlen=8)
                self.items.append(c)
                index = len(self.items) - 1
                used.add(index)
            c["centers"].append(np.asarray(box[:2]) + np.asarray(box[2:]) / 2)
            c["scores"].append(confidence)
            recent = [f for f in c["hits"] if frame - f <= 5]
            displacement = float(
                np.linalg.norm(np.ptp(np.asarray(c["centers"]), axis=0))
            )
            moving = displacement >= max(2.0, float(box[3]) * 0.04)
            strong = len(c["scores"]) >= 6 and float(np.mean(c["scores"])) >= 0.80
            if initial or (len(recent) >= self.min_hits and (moving or strong)):
                ready.append((c["box"].copy(), float(confidence)))
                c["last"] = -100000
        self.items = [c for c in self.items if c["last"] >= 0]
        return ready


# ======================
# Duplicate handling
# ======================


def row_box(row):
    return np.array([row[k] for k in ("x", "y", "w", "h")], float)


def crop_region(box, shape):
    x, y, w, h = box
    return (
        slice(max(0, int(np.floor(y))), min(shape[0], int(np.ceil(y + h)))),
        slice(max(0, int(np.floor(x))), min(shape[1], int(np.ceil(x + w)))),
    )


def mask_overlap(a, b, masks):
    """Mask intersection over the smaller mask of two rows."""
    denominator = min(int(a["mask_pixels"]), int(b["mask_pixels"]))
    if denominator <= 0:
        return 0.0
    ia, ib = int(a["id"]), int(b["id"])
    if ia not in masks or ib not in masks:
        return 0.0
    box_a, box_b = row_box(a), row_box(b)
    left = np.maximum(box_a[:2], box_b[:2])
    right = np.minimum(box_a[:2] + box_a[2:], box_b[:2] + box_b[2:])
    region = crop_region(np.r_[left, np.maximum(0, right - left)], masks[ia].shape)
    intersection = np.count_nonzero((masks[ia][region] > 0) & (masks[ib][region] > 0))
    return min(1.0, intersection / denominator)


def suppress_overlaps(rows, masks):
    """
    Split the rows into the visible ones and the redundant ones contained in another row.
    Two observed masks are redundant only when both their boxes and their mask pixels are nearly contained.
    """

    def rank(row):
        # observed before predicted, larger box, detector support, recent observation, lower ID
        return (
            row["state"] != "PRED",
            float(row["w"]) * float(row["h"]),
            bool(row["yolox_match"]),
            -float(row["missing_seconds"]),
            -int(row["id"]),
        )

    kept, suppressed = [], []
    for row in sorted(rows, key=rank, reverse=True):
        box = row_box(row)
        area = box[2] * box[3]
        duplicate = None
        for other in kept:
            other_box = row_box(other)
            other_area = other_box[2] * other_box[3]
            _, containment = overlaps(box, other_box)
            if containment < BOX_CONTAINMENT:
                continue
            if min(area, other_area) / max(area, other_area, 1e-6) < MINIMUM_AREA_RATIO:
                continue
            mask_containment = None
            if row["state"] == other["state"] == "MASK":
                mask_containment = mask_overlap(row, other, masks)
                if mask_containment < MASK_CONTAINMENT:
                    continue
            duplicate = dict(
                suppressed_id=int(row["id"]),
                kept_id=int(other["id"]),
                box_containment=containment,
                mask_containment=mask_containment,
            )
            break
        if duplicate is None:
            kept.append(row)
        else:
            suppressed.append(duplicate)
    return sorted(kept, key=lambda row: int(row["id"])), suppressed


class DuplicateMerger:
    """Retire a partial duplicate track after its mask stays contained in another track's mask."""

    def __init__(self, fps, confirmation_seconds=2.0):
        self.fps = fps
        self.confirmation_seconds = confirmation_seconds
        self.minimum_observations = MINIMUM_MERGE_OBSERVATIONS
        self.pending = {}
        self.aliases = {}

    def update(self, frame, rows, masks, detector_boxes):
        rows = [r for r in rows if int(r["id"]) not in self.aliases]
        by_id = {int(r["id"]): r for r in rows}
        _, candidates = suppress_overlaps(rows, masks)
        pending, events = {}, []
        for candidate in candidates:
            drop, keep = candidate["suppressed_id"], candidate["kept_id"]
            if drop in self.aliases or keep in self.aliases:
                continue
            if by_id[drop]["state"] != "MASK" or by_id[keep]["state"] != "MASK":
                continue
            # a single person may have both a full-body and a clipped detection;
            # only separately located detections show that there are two people
            if drop in detector_boxes and keep in detector_boxes:
                if overlaps(detector_boxes[drop], detector_boxes[keep])[1] < 0.8:
                    continue
            key = (drop, keep)
            previous = self.pending.get(key)
            if previous is None or previous["last_frame"] != frame - 1:
                previous = dict(first_frame=frame, last_frame=frame - 1, observations=0)
            current = dict(
                previous, last_frame=frame, observations=previous["observations"] + 1
            )
            elapsed = (frame - current["first_frame"]) / self.fps
            if (
                current["observations"] >= self.minimum_observations
                and elapsed + 1e-9 >= self.confirmation_seconds
            ):
                self.aliases[drop] = keep
                events.append(dict(frame=frame, kept_id=keep, retired_id=drop))
            else:
                pending[key] = current
        self.pending = {
            key: value
            for key, value in pending.items()
            if key[0] not in self.aliases and key[1] not in self.aliases
        }
        return events


def retire_objects(tracker, object_ids):
    """Remove the given objects from the tracker, keeping the memory of every other object."""
    requested = set(object_ids)
    old_ids = list(tracker.all_obj_ids)
    removed = [pid for pid in old_ids if pid in requested]
    if not removed:
        return []
    # these two lists are indexed by the object's position in all_obj_ids
    keep = [index for index, pid in enumerate(old_ids) if pid not in requested]
    tracker.object_sizes = [tracker.object_sizes[index] for index in keep]
    tracker.last_added = [tracker.last_added[index] for index in keep]
    tracker.all_obj_ids = [old_ids[index] for index in keep]
    for mapping in [
        tracker.per_object_outputs_all,
        tracker.per_object_obj_ptr,
        tracker.add_to_drm_next,
    ]:
        for pid in removed:
            mapping.pop(pid, None)
    return removed


def apply_merges(tracker, tracks, events):
    for event in events:
        retire_objects(tracker, [event["retired_id"]])
        tracks.pop(event["retired_id"], None)


# ======================
# Rendering
# ======================


def color_for(pid):
    hsv = np.uint8([[[(pid * 68.754 + 24) % 180, 210, 255]]])
    return tuple(int(x) for x in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def draw_dashed(image, box, color, thickness=2):
    x, y, w, h = box
    x1, y1, x2, y2 = map(int, [x, y, x + w, y + h])
    x1, x2 = np.clip([x1, x2], 0, image.shape[1] - 1)
    y1, y2 = np.clip([y1, y2], 0, image.shape[0] - 1)
    for a, b in [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]:
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for start in range(0, length, 16):
            stop = min(start + 9, length)
            p = tuple(
                int(a[k] + (b[k] - a[k]) * start / max(length, 1)) for k in [0, 1]
            )
            q = tuple(int(a[k] + (b[k] - a[k]) * stop / max(length, 1)) for k in [0, 1])
            cv2.line(image, p, q, color, thickness, cv2.LINE_AA)


def render_frame(image, rows, frame, total, fps, histories, masks):
    """Draw the masks, boxes, IDs and trajectories of the visible rows on a BGR image."""
    vis = image.copy()
    height, width = vis.shape[:2]
    labelmap = np.zeros((height, width), np.uint16)
    for row in rows:
        if row["state"] == "MASK":
            labelmap[masks[int(row["id"])] > 0] = int(row["id"])

    counts = {"MASK": 0, "DETECTION": 0, "PRED": 0}
    for row in rows:
        pid = int(row["id"])
        state = row["state"]
        color = color_for(pid)
        box = [float(row[k]) for k in ("x", "y", "w", "h")]
        x, y, w, h = box
        counts[state] += 1
        if state == "MASK":
            pixels = labelmap == pid
            vis[pixels] = (vis[pixels] * 0.78 + np.asarray(color) * 0.22).astype(
                np.uint8
            )
        if state == "PRED":
            draw_dashed(vis, box, color)
        else:
            cv2.rectangle(
                vis,
                (int(np.clip(x, 0, width - 1)), int(np.clip(y, 0, height - 1))),
                (int(np.clip(x + w, 0, width - 1)), int(np.clip(y + h, 0, height - 1))),
                color,
                2,
                cv2.LINE_AA,
            )
        history = list(histories.get(pid, ()))
        for (fa, a), (fb, b) in zip(history[:-1], history[1:]):
            if fa >= frame - 45 and fb - fa <= 3:
                cv2.line(vis, a, b, color, 1, cv2.LINE_AA)
        text = f"ID {pid}"
        if state == "PRED":
            text += f" PRED {row['missing_seconds']:.1f}s"
        elif state == "DETECTION":
            text += " DET"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.53, 2)
        tx = int(np.clip(x, 0, max(0, width - 9 - tw)))
        ty = int(np.clip(y - 5, th + 7, max(th + 7, height - 10)))
        cv2.rectangle(vis, (tx, ty - th - 5), (tx + tw + 7, ty + 4), color, -1)
        cv2.putText(
            vis,
            text,
            (tx + 3, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (12, 12, 12),
            2,
            cv2.LINE_AA,
        )

    hx, hy = max(0, width - 530), max(0, height - 142)
    overlay = vis.copy()
    cv2.rectangle(overlay, (hx, hy), (width - 10, height - 12), (15, 20, 25), -1)
    cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)
    lines = [
        ("YOLOX-X + DAM4SAM | all detected people", 0.52),
        (
            f"{(frame - 1) / fps:05.2f} / {total / fps:.2f}s | frame {frame:04d}/{total}",
            0.51,
        ),
        (
            f"Observed {counts['MASK'] + counts['DETECTION']} | predicted {counts['PRED']}",
            0.54,
        ),
        ("Solid: observed | dashed: motion prediction", 0.47),
        ("New people are added automatically", 0.49),
    ]
    for j, (line, size) in enumerate(lines):
        cv2.putText(
            vis,
            line,
            (hx + 10, hy + 21 + j * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return vis
