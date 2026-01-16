import cv2
import os
import time

# 🔹 CHANGE EMOTION HERE
emotion = "neutral"   # happy, sad, angry, surprise, neutral, fear

# 🔹 Get absolute path of current script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 🔹 Correct dataset path (FIX)
save_dir = os.path.join(BASE_DIR, "dataset", "raw", emotion)
os.makedirs(save_dir, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
count = 0
interval = 0.5
last_capture = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=6,
        minSize=(120, 120)
    )

    if len(faces) == 1:
        x, y, w, h = faces[0]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if time.time() - last_capture >= interval:
            face = frame[y:y + h, x:x + w]
            cv2.imwrite(os.path.join(save_dir, f"{count}.jpg"), face)
            print(f"{emotion} captured:", count)
            count += 1
            last_capture = time.time()

    cv2.imshow("Face Capture", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
