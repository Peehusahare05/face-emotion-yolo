import tkinter as tk
from tkinter import Label, Button
import cv2
from ultralytics import YOLO
import datetime
import database

# Load trained YOLO model
MODEL_PATH = r"C:\Users\peehu\runs\detect\train\weights\best.pt"
model = YOLO(MODEL_PATH)

# Initialize database
database.init_db()

cap = None
running = False

def start_detection():
    global cap, running
    running = True
    cap = cv2.VideoCapture(0)
    update_frame()

def stop_detection():
    global running, cap
    running = False
    if cap:
        cap.release()
    status_label.config(text="Status: Stopped")

def update_frame():
    global running
    if not running:
        return

    ret, frame = cap.read()
    cv2.imshow("Camera Feed", frame)
    cv2.waitKey(1)

    if not ret:
        return

    results = model.predict(frame, conf=0.4, verbose=False)

    emotion = "No face"
    confidence = 0.0

    for r in results:
        if r.boxes is not None and len(r.boxes) > 0:
            cls_id = int(r.boxes.cls[0])
            confidence = float(r.boxes.conf[0])
            emotion = model.names[cls_id]

    # Update UI
    emotion_label.config(text=f"Emotion: {emotion}")
    confidence_label.config(text=f"Confidence: {confidence:.2f}")

    # Save to database (only if face detected)
    if emotion != "No face":
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        database.insert_emotion(timestamp, emotion, confidence)

    status_label.config(text="Status: Running")

    # Refresh after 500 ms (slow & stable)
    root.after(500, update_frame)

# ---------------- UI ----------------
root = tk.Tk()
root.title("Face Emotion Recognition")
root.geometry("400x300")

Label(root, text="YOLO Emotion Detection", font=("Arial", 16)).pack(pady=10)

emotion_label = Label(root, text="Emotion: ---", font=("Arial", 14))
emotion_label.pack(pady=5)

confidence_label = Label(root, text="Confidence: ---", font=("Arial", 12))
confidence_label.pack(pady=5)

status_label = Label(root, text="Status: Idle", font=("Arial", 10))
status_label.pack(pady=5)

Button(root, text="Start Detection", command=start_detection, width=20).pack(pady=10)
Button(root, text="Stop", command=stop_detection, width=20).pack()

root.mainloop()
