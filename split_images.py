import os
import shutil
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "images", "train")
VAL_DIR = os.path.join(BASE_DIR, "dataset", "images", "val")

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

emotions = ["happy", "sad", "angry", "surprise", "neutral", "fear"]

split_ratio = 0.8

for emotion in emotions:
    emotion_path = os.path.join(PROCESSED_DIR, emotion)
    images = os.listdir(emotion_path)
    random.shuffle(images)

    split_index = int(len(images) * split_ratio)

    train_images = images[:split_index]
    val_images = images[split_index:]

    for img in train_images:
        shutil.copy(
            os.path.join(emotion_path, img),
            os.path.join(TRAIN_DIR, f"{emotion}_{img}")
        )

    for img in val_images:
        shutil.copy(
            os.path.join(emotion_path, img),
            os.path.join(VAL_DIR, f"{emotion}_{img}")
        )

print("✅ Images split into train and val")
