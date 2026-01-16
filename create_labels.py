import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_DIRS = {
    "train": os.path.join(BASE_DIR, "dataset", "images", "train"),
    "val": os.path.join(BASE_DIR, "dataset", "images", "val")
}

LABEL_DIRS = {
    "train": os.path.join(BASE_DIR, "dataset", "labels", "train"),
    "val": os.path.join(BASE_DIR, "dataset", "labels", "val")
}

os.makedirs(LABEL_DIRS["train"], exist_ok=True)
os.makedirs(LABEL_DIRS["val"], exist_ok=True)

class_map = {
    "angry": 0,
    "fear": 1,
    "happy": 2,
    "neutral": 3,
    "sad": 4,
    "surprise": 5
}

for split in ["train", "val"]:
    for img_name in os.listdir(IMAGE_DIRS[split]):
        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        for emotion, class_id in class_map.items():
            if img_name.startswith(emotion + "_"):
                label_path = os.path.join(
                    LABEL_DIRS[split],
                    img_name.rsplit(".", 1)[0] + ".txt"
                )

                # YOLO format: class x_center y_center width height
                with open(label_path, "w") as f:
                    f.write(f"{class_id} 0.5 0.5 1.0 1.0")

print("✅ YOLO labels created")
