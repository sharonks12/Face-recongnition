# attendance.py - Simple and reliable face recognition
import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, date
from PIL import Image

SRC = "KNOWN_FACES"
OUT = "KNOWN_FACES_CLEANED"
os.makedirs(OUT, exist_ok=True)

# Clean images
for fname in os.listdir(SRC):
    src_path = os.path.join(SRC, fname)
    if not os.path.isfile(src_path):
        continue
    base, ext = os.path.splitext(fname)
    out_name = base.replace(" ", "_") + ".jpg"
    out_path = os.path.join(OUT, out_name)
    try:
        with Image.open(src_path) as im:
            im = im.convert("RGB")
            im.save(out_path, format="JPEG", quality=90)
        print("Cleaned:", fname, "->", out_name)
    except Exception as e:
        print("FAILED to process:", fname, ":", e)

KNOWN_FACES_DIR = "KNOWN_FACES_CLEANED"
ATTENDANCE_CSV = "attendance.csv"

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def get_face_descriptor(image, face_region):
    """Extract SIFT features from face region"""
    x, y, w, h = face_region
    roi = image[y:y+h, x:x+w]
    
    # Create SIFT detector
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(roi, None)
    
    if descriptors is None:
        return None
    
    # Return average of all descriptors
    return descriptors.mean(axis=0)

def load_known_faces():
    """Load known faces and extract features"""
    encodings = []
    names = []
    
    for fname in os.listdir(KNOWN_FACES_DIR):
        path = os.path.join(KNOWN_FACES_DIR, fname)
        if not os.path.isfile(path):
            continue
        
        name = os.path.splitext(fname)[0]
        try:
            image = cv2.imread(path)
            if image is None:
                print(f"Warning: could not load {fname}")
                continue
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) == 0:
                print(f"Warning: no face found in {fname}")
                continue
            
            # Get first face
            face_region = faces[0]
            descriptor = get_face_descriptor(gray, face_region)
            
            if descriptor is not None:
                encodings.append(descriptor)
                names.append(name)
                print(f"Loaded {name}")
            else:
                print(f"Warning: could not extract features from {fname}")
                
        except Exception as e:
            print(f"Error loading {fname}: {e}")
    
    return encodings, names

def ensure_csv():
    """Create CSV if it doesn't exist"""
    if not os.path.exists(ATTENDANCE_CSV):
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_csv(ATTENDANCE_CSV, index=False)
    else:
        # If file exists but is empty/corrupted, recreate headers
        try:
            if os.path.getsize(ATTENDANCE_CSV) == 0:
                df = pd.DataFrame(columns=["Name", "Date", "Time"])
                df.to_csv(ATTENDANCE_CSV, index=False)
        except OSError:
            df = pd.DataFrame(columns=["Name", "Date", "Time"])
            df.to_csv(ATTENDANCE_CSV, index=False)

def already_marked_today(name):
    """Check if already marked"""
    try:
        df = pd.read_csv(ATTENDANCE_CSV)
    except pd.errors.EmptyDataError:
        return False
    today = date.today().isoformat()
    return ((df["Name"] == name) & (df["Date"] == today)).any()

def mark_attendance(name):
    """Mark attendance"""
    now = datetime.now()
    row = {
        "Name": name,
        "Date": now.date().isoformat(),
        "Time": now.strftime("%H:%M:%S")
    }
    try:
        df = pd.read_csv(ATTENDANCE_CSV)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(ATTENDANCE_CSV, index=False)
    print(f"Marked {name} at {row['Time']}")

def find_best_match(known_encodings, test_descriptor):
    """Find best matching face using SIFT descriptors"""
    if test_descriptor is None or not known_encodings:
        return None, 0
    
    min_distance = float('inf')
    best_match_idx = -1
    
    for i, known_descriptor in enumerate(known_encodings):
        # Calculate Euclidean distance
        distance = np.linalg.norm(known_descriptor - test_descriptor)
        if distance < min_distance:
            min_distance = distance
            best_match_idx = i
    
    return best_match_idx, min_distance

def main():
    print("\n" + "="*50)
    print("Loading known faces...")
    known_encodings, known_names = load_known_faces()
    
    if len(known_encodings) == 0:
        print("No known faces found. Add images to KNOWN_FACES folder.")
        return
    
    print(f"Loaded {len(known_names)} faces: {', '.join(known_names)}")
    print("="*50 + "\n")
    
    ensure_csv()
    video_capture = cv2.VideoCapture(0)
    
    if not video_capture.isOpened():
        print("Cannot open webcam.")
        return
    
    print("Starting webcam... Press 'q' to quit\n")
    
    last_marked = {}  # Track last marked person
    
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break
        
        # Flip for selfie view
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Extract features from detected face
            face_descriptor = get_face_descriptor(gray, (x, y, w, h))
            # default indicator color (red = unknown)
            indicator_color = (0, 0, 255)
            
            if face_descriptor is not None:
                # Find best match
                best_idx, distance = find_best_match(known_encodings, face_descriptor)
                
                # Threshold for recognition
                THRESHOLD = 100  # Adjust based on results
                
                if best_idx >= 0 and distance < THRESHOLD:
                    name = known_names[best_idx]
                    confidence = max(0, (THRESHOLD - distance) / THRESHOLD * 100)
                    # Show only the name; use indicator light for status
                    text = f"{name}"
                    color = (0, 255, 0)  # Green
                    indicator_color = (0, 255, 0)
                    
                    # Mark attendance immediately on recognition (green indicator)
                    if not already_marked_today(name):
                        mark_attendance(name)
                else:
                    text = "Unknown"
                    color = (0, 0, 255)  # Red
                    indicator_color = (0, 0, 255)
            else:
                text = "No Face Data"
                color = (0, 165, 255)  # Orange
            
            # Draw rectangle, name text and indicator light (filled circle)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            # draw indicator at top-right of the face rectangle
            try:
                indicator_center = (x + w - 15, y + 15)
                cv2.circle(frame, indicator_center, 10, indicator_color, -1)
            except Exception:
                cv2.circle(frame, (x + 15, y + 15), 10, indicator_color, -1)
        
        # Display frame
        cv2.imshow("Face Attendance System", frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    video_capture.release()
    cv2.destroyAllWindows()
    print("\nAttendance system closed.")

if __name__ == "__main__":
    main()
