from pathlib import Path
import cv2, time
import numpy as np
from ultralytics import YOLO

def count_crossings(video_path, model_path, line_y_frac=0.5, start_s=0.0, end_s=None,
                    conf=0.25, iou=0.5, tracker="bytetrack.yaml", imgsz=1280,
                    save_video=None, device=None):
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_y = int(line_y_frac * H)
    start_f = int(start_s * fps) if fps else 0
    end_f = int(end_s * fps) if (end_s is not None and fps) else n_frames
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    prev_side = {}; counted_ids = set(); seen_ids = set()
    writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_video), fourcc, fps, (W, H))
    f = start_f; t0 = time.time()
    while f < end_f:
        ok, frame = cap.read()
        if not ok: break
        kwargs = dict(persist=True, conf=conf, iou=iou, tracker=tracker, imgsz=imgsz, verbose=False)
        if device is not None: kwargs["device"] = device
        results = model.track(frame, **kwargs)
        r = results[0]
        if r.boxes is not None and r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
            xyxy = r.boxes.xyxy.cpu().numpy()
            for tid, box in zip(ids, xyxy):
                seen_ids.add(tid)
                cy = 0.5 * (box[1] + box[3])
                side = 1 if cy > line_y else -1
                if tid in prev_side and prev_side[tid] != side and tid not in counted_ids:
                    counted_ids.add(tid)
                prev_side[tid] = side
        if writer:
            cv2.line(frame, (0, line_y), (W, line_y), (0, 0, 255), 3)
            writer.write(frame)
        f += 1
    cap.release()
    if writer: writer.release()
    elapsed = time.time() - t0
    return dict(predicted_count=len(counted_ids), n_track_ids=len(seen_ids),
                fps=(f - start_f)/elapsed if elapsed > 0 else 0.0,
                frames_processed=f - start_f,
                duration_s=(f - start_f)/fps if fps else None)
