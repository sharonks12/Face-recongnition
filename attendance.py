# attendance.py - SIFT + FLANN face recognition (improved, robust)
import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, date
from PIL import Image
try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:
    mp = None
    MP_AVAILABLE = False

# -------------------- Config --------------------
SRC = "KNOWN_FACES"
OUT = "KNOWN_FACES_CLEANED"
os.makedirs(OUT, exist_ok=True)

KNOWN_FACES_DIR = OUT
ATTENDANCE_CSV = "attendance.csv"

# detection / matching params (tune these if needed)
RATIO_TEST = 0.7           # Lowe's ratio test (0.6-0.8)
# Stricter thresholds to reduce false positives — tune to your environment
MIN_GOOD_MATCHES = 5       # minimal absolute number of good matches to accept
REQUIRED_CONSECUTIVE = 2   # frames required to confirm recognition (legacy)
THRESH_MATCH_RATIO = 0.015  # good_matches / known_kp_count minimum fraction
MARGIN_MIN = 0.03          # minimum margin between best and runner-up match ratios
# ------------------------------------------------

def clean_known_faces(src_dir=SRC, out_dir=OUT):
    """Copy/normalize images from `src_dir` into `out_dir` as JPEGs.
    Returns how many images were processed.
    """
    processed = 0
    if not os.path.exists(src_dir):
        return processed
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        src_path = os.path.join(src_dir, name)
        # if it's a directory, copy its images into a subdir in out_dir
        if os.path.isdir(src_path):
            sub_out = os.path.join(out_dir, name)
            os.makedirs(sub_out, exist_ok=True)
            for fname in os.listdir(src_path):
                fpath = os.path.join(src_path, fname)
                if not os.path.isfile(fpath):
                    continue
                base, ext = os.path.splitext(fname)
                out_name = base.replace(" ", "_") + ".jpg"
                out_path = os.path.join(sub_out, out_name)
                try:
                    with Image.open(fpath) as im:
                        im = im.convert("RGB")
                        im.save(out_path, format="JPEG", quality=90)
                    processed += 1
                    print("[CLEANED]", fpath, "->", out_path)
                except Exception as e:
                    print("[CLEAN FAIL]", fpath, ":", e)
            continue
        if not os.path.isfile(src_path):
            continue
        base, ext = os.path.splitext(name)
        out_name = base.replace(" ", "_") + ".jpg"
        out_path = os.path.join(out_dir, out_name)
        try:
            with Image.open(src_path) as im:
                im = im.convert("RGB")
                im.save(out_path, format="JPEG", quality=90)
            processed += 1
            print("[CLEANED]", src_path, "->", out_path)
        except Exception as e:
            print("[CLEAN FAIL]", src_path, ":", e)
    return processed


def src_files_state(src_dir=SRC):
    """Return a small mapping of filenames->(mtime,size) for files in src_dir.
    Used to detect new/changed files for auto-reload.
    """
    state = {}
    if not os.path.exists(src_dir):
        return state
    for fname in os.listdir(src_dir):
        path = os.path.join(src_dir, fname)
        if not os.path.isfile(path):
            continue
        try:
            st = os.stat(path)
            state[fname] = (st.st_mtime, st.st_size)
        except Exception:
            continue
    return state

# Load Haar Cascade for face detection (fast)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize SIFT
try:
    sift = cv2.SIFT_create()
except AttributeError:
    sift = cv2.xfeatures2d.SIFT_create()

# FLANN matcher (reusable)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)

search_params = dict(checks=50)
flann = cv2.FlannBasedMatcher(index_params, search_params)


def get_sift_descriptors(gray_image, face_region):
    """Return descriptors (np.ndarray shape=(N,128)) for ROI or None."""
    x, y, w, h = face_region
    # ensure non-empty ROI coordinates
    if w <= 0 or h <= 0:
        return None
    roi = gray_image[y:y+h, x:x+w]
    if roi.size == 0:
        return None
    kp, des = sift.detectAndCompute(roi, None)
    return des


def load_known_faces_descriptors():
    """
    For each image in KNOWN_FACES_DIR detect face, compute SIFT descriptors,
    and store a list of dict entries: { 'name': name, 'descriptors': descriptors, 'kp_count': kp_count }
    """
    known = []
    if not os.path.exists(KNOWN_FACES_DIR):
        print("[WARN] Known faces dir not found:", KNOWN_FACES_DIR)
        return known

    # Build a map: person_name -> list of image paths (support subfolders)
    name_map = {}
    for entry in sorted(os.listdir(KNOWN_FACES_DIR)):
        path = os.path.join(KNOWN_FACES_DIR, entry)
        # if directory, treat it as a person folder
        if os.path.isdir(path):
            imgs = [os.path.join(path, f) for f in sorted(os.listdir(path)) if os.path.isfile(os.path.join(path, f))]
            if imgs:
                name_map[entry] = imgs
            continue
        # single files at root become a person entry by filename
        if os.path.isfile(path):
            name = os.path.splitext(entry)[0]
            name_map.setdefault(name, []).append(path)

    for name, paths in name_map.items():
        person_des_list = []
        total_kp = 0
        for path in paths:
            img = cv2.imread(path)
            if img is None:
                print(f"[WARN] Could not read {path}")
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            if len(faces) == 0:
                print(f"[WARN] No face in {path}; skipping")
                continue
            faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
            region = faces[0]
            des = get_sift_descriptors(gray, region)
            if des is None or des.size == 0:
                print(f"[WARN] No descriptors for {path}; skipping")
                continue
            person_des_list.append(des.astype(np.float32))
            total_kp += des.shape[0]
            print(f"[LOADED_IMG] {name}/{os.path.basename(path)} (kp={des.shape[0]})")

        if not person_des_list:
            print(f"[WARN] No valid descriptors for {name}; skipped person")
            continue

        # merge descriptors across images into one array for matching
        try:
            combined = np.vstack(person_des_list)
        except Exception:
            combined = person_des_list[0]
        entry = {"name": name, "descriptors": combined.astype(np.float32), "kp_count": combined.shape[0]}
        known.append(entry)
        print(f"[LOADED] {name} (total_kp={entry['kp_count']}, images={len(person_des_list)})")
    print(f"[INFO] Total known faces loaded: {len(known)}")
    return known


def ensure_csv():
    if not os.path.exists(ATTENDANCE_CSV):
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_csv(ATTENDANCE_CSV, index=False)


def already_marked_today(name):
    if not os.path.exists(ATTENDANCE_CSV):
        return False
    try:
        df = pd.read_csv(ATTENDANCE_CSV)
    except Exception:
        return False
    today = date.today().isoformat()
    return ((df["Name"] == name) & (df["Date"] == today)).any()


def mark_attendance(name):
    now = datetime.now()
    row = {"Name": name, "Date": now.date().isoformat(), "Time": now.strftime("%H:%M:%S")}
    try:
        df = pd.read_csv(ATTENDANCE_CSV)
    except Exception:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(ATTENDANCE_CSV, index=False)
    print(f"[MARKED] {name} at {row['Time']}")


def match_descriptors(known_list, test_des):
    """
    For a test descriptor array, compare with each known entry. Return best match:
    (best_name, best_good_matches, best_match_ratio, best_idx)
    """
    if test_des is None or test_des.size == 0:
        return None, 0, 0.0, -1, 0.0

    test_des = test_des.astype(np.float32)
    best_name = None
    best_good = 0
    best_ratio = 0.0
    best_idx = -1
    second_best_ratio = 0.0

    for idx, entry in enumerate(known_list):
        known_des = entry.get('descriptors')
        if known_des is None or known_des.size == 0:
            continue

        # KNN match: test -> known
        try:
            matches = flann.knnMatch(test_des, known_des, k=2)
        except Exception:
            # If matching fails for any reason, skip this candidate
            continue

        # apply Lowe's ratio test
        good = []
        for m_n in matches:
            if not m_n or len(m_n) < 2:
                continue
            m, n = m_n
            if m.distance < RATIO_TEST * n.distance:
                good.append(m)
        good_count = len(good)
        kp_count = entry.get('kp_count', 1)
        ratio = good_count / float(kp_count) if kp_count > 0 else 0.0

        # pick best by good_count primarily, then ratio
        if good_count > best_good or (good_count == best_good and ratio > best_ratio):
            # shift current best to second-best
            second_best_ratio = best_ratio
            best_good = good_count
            best_ratio = ratio
            best_name = entry['name']
            best_idx = idx
        else:
            # update second best if this entry is the runner-up
            if ratio > second_best_ratio:
                second_best_ratio = ratio

    # margin = difference between best ratio and runner-up ratio
    margin = max(0.0, best_ratio - second_best_ratio)
    return best_name, best_good, best_ratio, best_idx, margin


def iou(boxA, boxB):
    """Compute IoU between two bboxes: (x,y,w,h)"""
    ax, ay, aw, ah = boxA
    bx, by, bw, bh = boxB
    a1x, a1y = ax, ay
    a2x, a2y = ax + aw, ay + ah
    b1x, b1y = bx, by
    b2x, b2y = bx + bw, by + bh
    inter_x1 = max(a1x, b1x)
    inter_y1 = max(a1y, b1y)
    inter_x2 = min(a2x, b2x)
    inter_y2 = min(a2y, b2y)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / float(union)


def main():
    print("=" * 40)
    print("Loading known faces (SIFT descriptors)...")
    # ensure KNOWN_FACES_CLEANED is up to date at startup
    cleaned = clean_known_faces(SRC, OUT)
    if cleaned:
        print(f"[INFO] cleaned {cleaned} new images from {SRC}")
    known_list = load_known_faces_descriptors()
    # prepare source-folder state for auto-reload (watch both SRC and OUT)
    last_src_state = src_files_state(SRC)
    last_out_state = src_files_state(OUT)
    RELOAD_POLL = 120  # check every N frames for changes in SRC
    if len(known_list) == 0:
        print("[ERROR] No known faces loaded. Place images into", KNOWN_FACES_DIR)
        return

    ensure_csv()

    # Simple tracker + voting parameters
    trackers = {}  # id -> {bbox, last_seen, history(list), marked}
    next_tracker_id = 1
    frame_idx = 0
    # tracker tuning
    MAX_TRACKER_DIST = 120  # pixels, max distance to associate detections
    VOTE_WINDOW = 8         # how many recent frames to consider
    VOTE_REQUIRED = 5       # require stronger majority to confirm
    # how many consecutive low-quality/missing frames are allowed before resetting pending
    MISSES_RESET = 3
    # filtering to avoid spurious detections
    MIN_DETECTED_KP = 10   # minimum SIFT keypoints in detected ROI (stricter)
    MIN_FACE_AREA = 3800   # minimum face bbox area (w*h) to consider (filters tiny false positives)
    # immediate marking (when confidence is high)
    IMMEDIATE_MARK = True
    IMMEDIATE_GOOD_CNT = 8   # absolute good matches to mark immediately
    IMMEDIATE_RATIO = 0.06   # relative match ratio to mark immediately
    IMMEDIATE_CONFIRM_FRAMES = 18  # how many consecutive frames of high confidence to confirm (slower but safer)
    # on-screen confirmation display
    CONFIRM_DISPLAY_FRAMES = 60  # frames to show "Marked: NAME" on screen
    video = cv2.VideoCapture(0)
    if not video.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("Starting webcam - press 'q' to quit")
    # Normal run (no interactive verify-capture)
    VERIFY_NAME = None
    # initialize MediaPipe face detector if available
    mp_face_detector = None
    if MP_AVAILABLE:
        try:
            mp_face_detector = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
        except Exception:
            mp_face_detector = None
    while True:
        ret, frame = video.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # selfie view
        display_frame = frame.copy()
        # draw last confirmation message if present
        if 'last_confirm' in locals() and last_confirm is not None:
            name_text, frames_left = last_confirm
            if frames_left > 0:
                cv2.putText(display_frame, f"Marked: {name_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)
                last_confirm = (name_text, frames_left - 1)
            else:
                last_confirm = None
        # show reload info
        if 'reload_msg' in locals() and reload_msg is not None:
            msg, frames_left = reload_msg
            if frames_left > 0:
                cv2.putText(display_frame, msg, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                reload_msg = (msg, frames_left - 1)
            else:
                reload_msg = None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # auto-reload: periodically check source folder for new/changed files and reload
        if frame_idx % RELOAD_POLL == 0:
            try:
                cur_src = src_files_state(SRC)
                cur_out = src_files_state(OUT)
                changed_src = (cur_src != last_src_state)
                changed_out = (cur_out != last_out_state)
                if changed_src or changed_out:
                    # compute diffs for clearer logs
                    prev_keys = set(last_src_state.keys()) if last_src_state else set()
                    cur_keys = set(cur_src.keys()) if cur_src else set()
                    added = sorted(list(cur_keys - prev_keys))
                    removed = sorted(list(prev_keys - cur_keys))
                    changed = [k for k in cur_keys & prev_keys if cur_src.get(k) != last_src_state.get(k)]
                    prev_out_keys = set(last_out_state.keys()) if last_out_state else set()
                    cur_out_keys = set(cur_out.keys()) if cur_out else set()
                    added_out = sorted(list(cur_out_keys - prev_out_keys))
                    removed_out = sorted(list(prev_out_keys - cur_out_keys))
                    changed_out_list = [k for k in cur_out_keys & prev_out_keys if cur_out.get(k) != last_out_state.get(k)]
                    print(f"[AUTO_RELOAD] src changes - added:{added} removed:{removed} changed:{changed}")
                    print(f"[AUTO_RELOAD] out changes - added:{added_out} removed:{removed_out} changed:{changed_out_list}")
                    cleaned = clean_known_faces(SRC, OUT)
                    known_list = load_known_faces_descriptors()
                    last_src_state = cur_src
                    last_out_state = cur_out
                    names = [e.get('name') for e in known_list]
                    reload_msg = (f"Auto-reload: {len(known_list)} names ({', '.join(names[:6])}{'...' if len(names)>6 else ''})", 120)
            except Exception:
                pass

        # prefer MediaPipe detections if available (more robust); fall back to Haar
        faces = []
        if mp_face_detector is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = mp_face_detector.process(rgb)
            if results and getattr(results, 'detections', None):
                h, w = frame.shape[:2]
                for det in results.detections:
                    bboxC = det.location_data.relative_bounding_box
                    score = 0.0
                    try:
                        score = float(det.score[0]) if getattr(det, 'score', None) is not None else 0.0
                    except Exception:
                        score = 0.0
                    if score < 0.35:
                        continue
                    x = int(bboxC.xmin * w)
                    y = int(bboxC.ymin * h)
                    width = int(bboxC.width * w)
                    height = int(bboxC.height * h)
                    x, y = max(0, x), max(0, y)
                    width = min(width, w - x)
                    height = min(height, h - y)
                    faces.append((x, y, width, height))
        # if MediaPipe didn't find any faces, fall back to Haar cascade
        if len(faces) == 0:
            faces = list(face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48)))
        seen_this_frame = set()

        # only process the single largest detected face this frame
        if len(faces) == 0:
            # advance frame index and cleanup later
            frame_idx += 1
            cv2.imshow("Face Attendance System (SIFT+FLANN)", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                # reload known faces at runtime (manual)
                cur = src_files_state(SRC)
                prev_keys = set(last_src_state.keys()) if last_src_state else set()
                cur_keys = set(cur.keys()) if cur else set()
                added = sorted(list(cur_keys - prev_keys))
                removed = sorted(list(prev_keys - cur_keys))
                changed = [k for k in cur_keys & prev_keys if cur.get(k) != last_src_state.get(k)]
                print(f"[MANUAL_RELOAD] changes - added:{added} removed:{removed} changed:{changed}")
                cleaned = clean_known_faces(SRC, OUT)
                known_list = load_known_faces_descriptors()
                last_src_state = cur
                names = [e.get('name') for e in known_list]
                reload_msg = (f"Reloaded {len(known_list)} names ({', '.join(names[:6])}{'...' if len(names)>6 else ''})", 120)
            if key == ord('m'):
                # force-mark the chosen person immediately (if recognized)
                if 'chosen' in locals() and chosen and chosen.get('best_name'):
                    fname = chosen.get('best_name')
                    if not already_marked_today(fname):
                        mark_attendance(fname)
                        last_confirm = (fname, CONFIRM_DISPLAY_FRAMES)
                        # mark tracker if we have an associated id
                        if 'chosen_id' in locals() and chosen_id in trackers:
                            trackers[chosen_id]['marked'] = True
                    else:
                        last_confirm = (fname + ' (already)', CONFIRM_DISPLAY_FRAMES)
            continue
            continue

        # Evaluate all detections and pick the best candidate by match score
        candidates = []  # entries: {bbox, area, des_kp, best_name, good_cnt, ratio, idx, margin, score}
        for (fx, fy, fw, fh) in faces:
            # use slightly larger padding so ROI captures more context for SIFT
            pad = int(0.25 * max(fw, fh))
            frx = max(0, fx - pad)
            fry = max(0, fy - pad)
            frw = min(frame.shape[1] - frx, fw + 2 * pad)
            frh = min(frame.shape[0] - fry, fh + 2 * pad)

            area = fw * fh
            des = get_sift_descriptors(gray, (frx, fry, frw, frh))
            if des is None or des.size == 0:
                # no descriptors; skip
                candidates.append({'bbox': (frx, fry, frw, frh), 'area': area, 'des_kp': 0, 'best_name': None, 'good_cnt': 0, 'ratio': 0.0, 'idx': -1, 'margin': 0.0, 'score': 0.0, 'descriptors': None})
                continue

            best_name_c, good_cnt_c, ratio_c, idx_c, margin_c = match_descriptors(known_list, des)
            detected_kp = des.shape[0]
            # compute simple score: ratio + margin + small weight for good count
            score = ratio_c + margin_c + (good_cnt_c * 0.01)
            # penalize detections far from the image center (prefer center-most face)
            fx_cx = frx + frw // 2
            fx_cy = fry + frh // 2
            center_x = frame.shape[1] // 2
            center_y = frame.shape[0] // 2
            # normalized Manhattan distance (0..1)
            norm = (abs(fx_cx - center_x) + abs(fx_cy - center_y)) / float(frame.shape[0] + frame.shape[1])
            center_penalty = 0.5 * norm
            score = score - center_penalty
            candidates.append({'bbox': (frx, fry, frw, frh), 'area': area, 'des_kp': detected_kp, 'best_name': best_name_c, 'good_cnt': good_cnt_c, 'ratio': ratio_c, 'idx': idx_c, 'margin': margin_c, 'score': score, 'descriptors': des})

        # small non-max suppression: greedily keep high-score candidates and drop overlapping ones
        filtered = []
        overlap_thresh = 0.45
        for c in sorted(candidates, key=lambda c: c['score'], reverse=True):
            keep = True
            for k in filtered:
                if iou(c['bbox'], k['bbox']) > overlap_thresh:
                    keep = False
                    break
            if keep:
                filtered.append(c)
        candidates = filtered

        # pick best candidate by score (prefer recognized names and higher score)
        chosen = None
        if candidates:
            # sort by score desc first, then area desc (tie-breaker)
            candidates = sorted(candidates, key=lambda c: (c['score'], c['area']), reverse=True)
            # choose top candidate only if it meets basic acceptance criteria
            top = candidates[0]
            # require either a name match with stricter QC or some minimal evidence
            if top['best_name'] is not None and (top['good_cnt'] >= MIN_GOOD_MATCHES or top['ratio'] >= THRESH_MATCH_RATIO) and top['margin'] >= MARGIN_MIN:
                chosen = top
            else:
                # if no strong match, try to pick an unknown face with many keypoints as fallback
                fallback = None
                for c in candidates:
                    if c['des_kp'] >= max(8, MIN_DETECTED_KP) and c['area'] >= MIN_FACE_AREA:
                        fallback = c
                        break
                chosen = fallback

        # show top-3 candidates on-screen to help debugging/understanding decisions
        for i, cand in enumerate(candidates[:3]):
            n = cand.get('best_name') or 'Unknown'
            s = cand.get('score', 0.0)
            g = cand.get('good_cnt', 0)
            r = cand.get('ratio', 0.0)
            cv2.putText(display_frame, f"[{i+1}] {n} s:{s:.3f} g:{g} r:{r:.2f}", (10, 20 + i*18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        if not chosen:
            frame_idx += 1
            cv2.imshow("Face Attendance System (SIFT+FLANN)", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                cur = src_files_state(SRC)
                prev_keys = set(last_src_state.keys()) if last_src_state else set()
                cur_keys = set(cur.keys()) if cur else set()
                added = sorted(list(cur_keys - prev_keys))
                removed = sorted(list(prev_keys - cur_keys))
                changed = [k for k in cur_keys & prev_keys if cur.get(k) != last_src_state.get(k)]
                print(f"[MANUAL_RELOAD] changes - added:{added} removed:{removed} changed:{changed}")
                cleaned = clean_known_faces(SRC, OUT)
                known_list = load_known_faces_descriptors()
                last_src_state = cur
                names = [e.get('name') for e in known_list]
                reload_msg = (f"Reloaded {len(known_list)} names ({', '.join(names[:6])}{'...' if len(names)>6 else ''})", 120)
            if key == ord('m'):
                if 'chosen' in locals() and chosen and chosen.get('best_name'):
                    fname = chosen.get('best_name')
                    if not already_marked_today(fname):
                        mark_attendance(fname)
                        last_confirm = (fname, CONFIRM_DISPLAY_FRAMES)
                        if 'chosen_id' in locals() and chosen_id in trackers:
                            trackers[chosen_id]['marked'] = True
                    else:
                        last_confirm = (fname + ' (already)', CONFIRM_DISPLAY_FRAMES)
            continue
            continue

        rx, ry, rw, rh = chosen['bbox']
        best_name = chosen['best_name']
        good_cnt = chosen['good_cnt']
        ratio = chosen['ratio']
        best_idx = chosen['idx']
        margin = chosen['margin']
        detected_kp = chosen['des_kp']

        # basic filters to reduce spurious boxes
        area = rw * rh
        # if detection is tiny and not recognized, skip it
        if area < MIN_FACE_AREA and best_name is None:
            # advance frame index
            frame_idx += 1
            cv2.imshow("Face Attendance System (SIFT+FLANN)", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                cur = src_files_state(SRC)
                prev_keys = set(last_src_state.keys()) if last_src_state else set()
                cur_keys = set(cur.keys()) if cur else set()
                added = sorted(list(cur_keys - prev_keys))
                removed = sorted(list(prev_keys - cur_keys))
                changed = [k for k in cur_keys & prev_keys if cur.get(k) != last_src_state.get(k)]
                print(f"[MANUAL_RELOAD] changes - added:{added} removed:{removed} changed:{changed}")
                cleaned = clean_known_faces(SRC, OUT)
                known_list = load_known_faces_descriptors()
                last_src_state = cur
                names = [e.get('name') for e in known_list]
                reload_msg = (f"Reloaded {len(known_list)} names ({', '.join(names[:6])}{'...' if len(names)>6 else ''})", 120)
            if key == ord('m'):
                if 'chosen' in locals() and chosen and chosen.get('best_name'):
                    fname = chosen.get('best_name')
                    if not already_marked_today(fname):
                        mark_attendance(fname)
                        last_confirm = (fname, CONFIRM_DISPLAY_FRAMES)
                        if 'chosen_id' in locals() and chosen_id in trackers:
                            trackers[chosen_id]['marked'] = True
                    else:
                        last_confirm = (fname + ' (already)', CONFIRM_DISPLAY_FRAMES)
            continue
            continue
        # require some keypoints or matches before creating a tracker for unknown faces
        if detected_kp < MIN_DETECTED_KP and best_name is None and good_cnt < 2:
            frame_idx += 1
            cv2.imshow("Face Attendance System (SIFT+FLANN)", display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        recognized = False
        label = "Unknown"
        color = (0, 0, 255)  # red for unknown

        # Decide acceptance by absolute good matches and ratio, with dynamic relaxation
        if best_name is not None:
            # dynamic minimum relative to known keypoints (allow small kp counts)
            kp_count = known_list[best_idx].get('kp_count', 1)
            dynamic_min = max(2, int(0.01 * kp_count))
            # accept if meets either absolute or relative criteria
            if (good_cnt >= MIN_GOOD_MATCHES and ratio >= THRESH_MATCH_RATIO) or (good_cnt >= dynamic_min and ratio >= (THRESH_MATCH_RATIO / 2)):
                recognized = True
                label = f"{best_name}"
                color = (0, 255, 0)
                # don't mark immediately here; use pending counter per-tracker after association

        # draw box and label
        cv2.rectangle(display_frame, (rx, ry), (rx + rw, ry + rh), color, 2)
        cv2.putText(display_frame, label, (rx, ry - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        # debug overlay: show match counts and ratio
        dbg = f"g:{good_cnt} r:{ratio:.3f} m:{margin:.3f} kp:{detected_kp}"
        cv2.putText(display_frame, dbg, (rx, ry + rh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        # indicator circle
        try:
            cv2.circle(display_frame, (rx + rw - 15, ry + 15), 10, color, -1)
        except Exception:
            pass

        # now associate this detection with an existing tracker (centroid distance)
        cx = rx + rw // 2
        cy = ry + rh // 2
        chosen_id = None
        min_dist = None
        for tid, tr in trackers.items():
            tbx, tby, tbw, tbh = tr['bbox']
            tcx = tbx + tbw // 2
            tcy = tby + tbh // 2
            dist = abs(tcx - cx) + abs(tcy - cy)
            if min_dist is None or dist < min_dist:
                min_dist = dist
                chosen_id = tid
        if min_dist is None or min_dist > MAX_TRACKER_DIST:
            # create new tracker
            tid = next_tracker_id
            next_tracker_id += 1
            trackers[tid] = {'bbox': (rx, ry, rw, rh), 'last_seen': frame_idx, 'history': [], 'marked': False, 'pending': 0, 'pending_name': None, 'misses': 0}
            chosen_id = tid
        else:
            # update bbox and last_seen
            trackers[chosen_id]['bbox'] = (rx, ry, rw, rh)
            trackers[chosen_id]['last_seen'] = frame_idx

        # -- pending confirmation moved after history/voting --

        # record this frame's label & matching stats into tracker's history
        hist = trackers[chosen_id]['history']
        # store tuples so we can inspect label and quality: (label, good_cnt, ratio, margin)
        hist.append((label, good_cnt, ratio, margin))
        # keep history bounded
        if len(hist) > VOTE_WINDOW:
            hist.pop(0)
        # decide based on history majority but only count entries that meet quality
        # We consider an entry high-quality if it has >= MIN_GOOD_MATCHES (absolute) or ratio >= THRESH_MATCH_RATIO
        from collections import Counter
        # only qualify frames that meet quality AND margin threshold
        qualified_labels = [lbl for (lbl, g, r, m) in hist if lbl != 'Unknown' and (g >= MIN_GOOD_MATCHES or r >= THRESH_MATCH_RATIO) and (m >= MARGIN_MIN)]
        maj_name = None
        maj_count = 0
        cnt = Counter(qualified_labels)
        if cnt:
            maj_name, maj_count = cnt.most_common(1)[0]

        if not trackers[chosen_id].get('marked', False):
            # fast path: if THIS FRAME has very strong evidence, boost pending quickly
            if label != 'Unknown' and good_cnt >= IMMEDIATE_GOOD_CNT and ratio >= IMMEDIATE_RATIO and margin >= MARGIN_MIN:
                boost = max(2, IMMEDIATE_CONFIRM_FRAMES // 4)
                if trackers[chosen_id].get('pending_name') == label:
                    trackers[chosen_id]['pending'] += boost
                else:
                    trackers[chosen_id]['pending_name'] = label
                    trackers[chosen_id]['pending'] = boost
                trackers[chosen_id]['misses'] = 0
                print(f"[HIGH_CONF] tid={chosen_id} label={label} boosted pending by {boost} -> {trackers[chosen_id]['pending']}/{IMMEDIATE_CONFIRM_FRAMES}")
            else:
                # if we have a clear majority over the vote window, treat it as candidate
                if maj_count >= VOTE_REQUIRED and maj_name is not None:
                    # initialize pending fields
                    if 'pending' not in trackers[chosen_id]:
                        trackers[chosen_id]['pending'] = 0
                        trackers[chosen_id]['pending_name'] = None
                        trackers[chosen_id]['misses'] = 0
                    # to reduce bad confirmations, ensure the majority entries for maj_name have good average quality
                    maj_entries = [(g, r, m) for (lbl, g, r, m) in hist if lbl == maj_name]
                    avg_good = (sum(g for g, _, _ in maj_entries) / len(maj_entries)) if maj_entries else 0
                    avg_ratio = (sum(r for _, r, _ in maj_entries) / len(maj_entries)) if maj_entries else 0
                    avg_margin = (sum(m for _, _, m in maj_entries) / len(maj_entries)) if maj_entries else 0
                    # require that the avg quality across majority entries is acceptable
                    # require average margin too so the majority is cleanly better than others
                    if (avg_good >= MIN_GOOD_MATCHES or avg_ratio >= THRESH_MATCH_RATIO) and (avg_margin >= MARGIN_MIN):
                        # good: start/increment pending for this majority name
                        if trackers[chosen_id].get('pending_name') == maj_name:
                            trackers[chosen_id]['pending'] += 1
                        else:
                            # new majority label - start pending fresh
                            trackers[chosen_id]['pending_name'] = maj_name
                            trackers[chosen_id]['pending'] = 1
                        trackers[chosen_id]['misses'] = 0
                    else:
                        # majority exists but avg quality is too weak -> increment miss counter
                        trackers[chosen_id]['misses'] = trackers[chosen_id].get('misses', 0) + 1
                        if trackers[chosen_id]['misses'] > MISSES_RESET:
                            if trackers[chosen_id].get('pending', 0) > 0:
                                print(f"[MAJ_QUAL_FAIL] tid={chosen_id} maj_name={maj_name} avg_good={avg_good:.1f} avg_ratio={avg_ratio:.3f} -> resetting pending after {trackers[chosen_id]['misses']} misses")
                            trackers[chosen_id]['pending_name'] = None
                            trackers[chosen_id]['pending'] = 0
                            trackers[chosen_id]['misses'] = 0
                    print(f"[MAJ_PEND] tid={chosen_id} name={maj_name} pending={trackers[chosen_id]['pending']}/{IMMEDIATE_CONFIRM_FRAMES} maj_count={maj_count} avg_good={avg_good:.1f} avg_ratio={avg_ratio:.3f}")
                else:
                    # no clear majority — increment miss counter (don't reset immediately)
                    trackers[chosen_id]['misses'] = trackers[chosen_id].get('misses', 0) + 1
                    if trackers[chosen_id]['misses'] > MISSES_RESET:
                        if trackers[chosen_id].get('pending', 0) > 0:
                            print(f"[MAJ_RESET] tid={chosen_id} reset pending={trackers[chosen_id].get('pending',0)} prev_name={trackers[chosen_id].get('pending_name')} after {trackers[chosen_id]['misses']} misses")
                        trackers[chosen_id]['pending'] = 0
                        trackers[chosen_id]['pending_name'] = None
                        trackers[chosen_id]['misses'] = 0

            # confirm after required consecutive majority frames
            if trackers[chosen_id].get('pending', 0) >= IMMEDIATE_CONFIRM_FRAMES:
                final_name = trackers[chosen_id].get('pending_name')
                if final_name and final_name != 'Unknown':
                    if not already_marked_today(final_name):
                        print(f"[CONFIRM] tid={chosen_id} confirming {final_name} (pending={trackers[chosen_id]['pending']})")
                        mark_attendance(final_name)
                        # set on-screen confirmation message
                        last_confirm = (final_name, CONFIRM_DISPLAY_FRAMES)
                    else:
                        print(f"[ALREADY_MARKED] tid={chosen_id} {final_name} already marked today — skipping write")
                        last_confirm = (final_name + " (already)", CONFIRM_DISPLAY_FRAMES)
                trackers[chosen_id]['marked'] = True
        # show a small pending counter next to the box so user can see progress
        if trackers[chosen_id].get('pending', 0) > 0:
            p = trackers[chosen_id]['pending']
            cv2.putText(display_frame, f"{p}/{IMMEDIATE_CONFIRM_FRAMES}", (rx + rw - 60, ry + rh + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        # show pending_name so user knows which label is being confirmed
        if trackers[chosen_id].get('pending_name'):
            pn = trackers[chosen_id]['pending_name']
            cv2.putText(display_frame, f"-> {pn}", (rx + 4, ry + rh + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        # remove trackers that haven't been seen for a while
        stale = []
        for tid, tr in trackers.items():
            if frame_idx - tr.get('last_seen', 0) > 15:
                stale.append(tid)
        for tid in stale:
            trackers.pop(tid, None)

        # advance frame index
        frame_idx += 1
        cv2.imshow("Face Attendance System (SIFT+FLANN)", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):
            cur = src_files_state(SRC)
            prev_keys = set(last_src_state.keys()) if last_src_state else set()
            cur_keys = set(cur.keys()) if cur else set()
            added = sorted(list(cur_keys - prev_keys))
            removed = sorted(list(prev_keys - cur_keys))
            changed = [k for k in cur_keys & prev_keys if cur.get(k) != last_src_state.get(k)]
            print(f"[MANUAL_RELOAD] changes - added:{added} removed:{removed} changed:{changed}")
            cleaned = clean_known_faces(SRC, OUT)
            known_list = load_known_faces_descriptors()
            last_src_state = cur
            names = [e.get('name') for e in known_list]
            reload_msg = (f"Reloaded {len(known_list)} names ({', '.join(names[:6])}{'...' if len(names)>6 else ''})", 120)
        if key == ord('m'):
            if 'chosen' in locals() and chosen and chosen.get('best_name'):
                fname = chosen.get('best_name')
                if not already_marked_today(fname):
                    mark_attendance(fname)
                    last_confirm = (fname, CONFIRM_DISPLAY_FRAMES)
                    if 'chosen_id' in locals() and chosen_id in trackers:
                        trackers[chosen_id]['marked'] = True
                else:
                    last_confirm = (fname + ' (already)', CONFIRM_DISPLAY_FRAMES)
            if key == ord('l'):
                # list currently loaded known names
                try:
                    names = [e.get('name') for e in known_list]
                except Exception:
                    names = []
                print("[KNOWN] currently loaded:", names)
            if key == ord('l'):
                try:
                    names = [e.get('name') for e in known_list]
                except Exception:
                    names = []
                print("[KNOWN] currently loaded:", names)
            if key == ord('l'):
                try:
                    names = [e.get('name') for e in known_list]
                except Exception:
                    names = []
                print("[KNOWN] currently loaded:", names)
        if key == ord('l'):
            try:
                names = [e.get('name') for e in known_list]
            except Exception:
                names = []
            print("[KNOWN] currently loaded:", names)

    video.release()
    cv2.destroyAllWindows()
    print("Attendance system closed.")


if __name__ == "__main__":
    main()
