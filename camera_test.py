import cv2
cap = cv2.VideoCapture(0)
print("Open:", cap.isOpened())
while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame read failed")
        break
    cv2.imshow("cam test - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
