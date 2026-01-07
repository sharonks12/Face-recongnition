import cv2, time, json, os
import mediapipe as mp
import numpy as np
from attendance import load_known_faces_descriptors, face_cascade, get_sift_descriptors, match_descriptors

print('Loading known faces...')
known = load_known_faces_descriptors()
print('Known count:', len(known))

mp_detector = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('ERROR: cannot open webcam')
    raise SystemExit(1)

frames = 100
for i in range(frames):
    ret, frame = cap.read()
    if not ret:
        print('Frame read failed at', i)
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_haar = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40,40))
    # medpipe
    faces_mp = []
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = mp_detector.process(rgb)
    if res.detections:
        h, w = frame.shape[:2]
        for d in res.detections:
            bbox = d.location_data.relative_bounding_box
            x = int(bbox.xmin * w); y = int(bbox.ymin * h)
            width = int(bbox.width * w); height = int(bbox.height * h)
            x, y = max(0,x), max(0,y)
            width = min(width, w-x); height = min(height, h-y)
            faces_mp.append((x,y,width,height))

    print(f'Frame {i}: Haar={len(faces_haar)} MP={len(faces_mp)}')

    # For any detected face, run SIFT matching and print best candidate
    for idx, (x,y,w_,h_) in enumerate(list(faces_haar)+list(faces_mp)):
        des = get_sift_descriptors(gray, (x,y,w_,h_))
        name, good, ratio, bi = match_descriptors(known, des)
        print(f'  Face {idx}: bbox=({x},{y},{w_},{h_}) name={name} good={good} ratio={ratio:.3f}')

    time.sleep(0.05)

cap.release()
mp_detector.close()
print('Done')
