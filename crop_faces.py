import cv2
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
OUT_DIR = os.path.join(BASE_DIR, "dataset", "processed")

emotions = ["happy", "sad", "angry", "surprise", "neutral", "fear"]

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

IMG_SIZE = 224

for emotion in emotions:
    input_path = os.path.join(RAW_DIR, emotion)
    output_path = os.path.join(OUT_DIR, emotion)
    os.makedirs(output_path, exist_ok=True)

    for img_name in os.listdir(input_path):
        img_path = os.path.join(input_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        if len(faces) != 1:
            continue

        x, y, w, h = faces[0]
        face = img[y:y+h, x:x+w]
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

        cv2.imwrite(os.path.join(output_path, img_name), face)

print("✅ Face cleaning & cropping DONE")
