import cv2
import json
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
print('cascade_loaded:', not cascade.empty())
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
print('frame_read:', ret)
if ret:
    print('frame_shape:', frame.shape)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40,40))
    print('faces_count:', len(faces))
    if len(faces)>0:
        print('faces_json:', json.dumps(faces.tolist()))
cap.release()
