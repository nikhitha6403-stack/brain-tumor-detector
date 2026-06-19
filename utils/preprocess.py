import cv2
import numpy as np

IMG_SIZE = 224

def preprocess_image_path(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0

def preprocess_uploaded(pil_image):
    img = np.array(pil_image.convert("RGB"))
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype(np.float32) / 255.0

def load_dataset(dataset_dir):
    import os
    data, labels = [], []
    class_map = {"no": 0, "yes": 1}
    for class_name, label in class_map.items():
        folder = os.path.join(dataset_dir, class_name)
        if not os.path.exists(folder):
            print(f"[WARNING] Folder not found: {folder}")
            continue
        files = [f for f in os.listdir(folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        print(f"Loading {len(files)} images from '{class_name}/' ...")
        for fname in files:
            try:
                img = preprocess_image_path(os.path.join(folder, fname))
                data.append(img)
                labels.append(label)
            except Exception as e:
                print(f"  Skipping {fname}: {e}")
    if not data:
        raise RuntimeError("No images loaded. Check dataset/yes/ and dataset/no/ folders.")
    X = np.array(data, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    print(f"\nDataset: {X.shape[0]} images | Tumor: {y.sum()} | No tumor: {(y==0).sum()}")
    return X, y