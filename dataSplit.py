import os
import shutil
import random

# Configuration
DATASET_DIR = "./datset"   # your original dataset folder (with A-Z, 0-9)
OUTPUT_DIR = "./sign_dataset"        # new folder to create (train/val)
VAL_RATIO = 0.2                      # 20% for validation

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def split_dataset():
    classes = sorted(os.listdir(DATASET_DIR))
    print(f"Found {len(classes)} classes:", classes)

    for cls in classes:
        cls_path = os.path.join(DATASET_DIR, cls)
        if not os.path.isdir(cls_path):
            continue

        images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)

        val_count = int(len(images) * VAL_RATIO)
        val_images = images[:val_count]
        train_images = images[val_count:]

        # Create target dirs
        train_dir = os.path.join(OUTPUT_DIR, "train", cls)
        val_dir = os.path.join(OUTPUT_DIR, "val", cls)
        ensure_dir(train_dir)
        ensure_dir(val_dir)

        # Copy images
        for img in train_images:
            shutil.copy(os.path.join(cls_path, img), os.path.join(train_dir, img))
        for img in val_images:
            shutil.copy(os.path.join(cls_path, img), os.path.join(val_dir, img))

        print(f"✅ {cls}: {len(train_images)} train | {len(val_images)} val")

    print("\n🎉 Dataset successfully split!")
    print(f"Train data in: {os.path.join(OUTPUT_DIR, 'train')}")
    print(f"Val data in: {os.path.join(OUTPUT_DIR, 'val')}")

if __name__ == "__main__":
    split_dataset()
