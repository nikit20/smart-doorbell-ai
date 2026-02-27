

import cv2
import os
import numpy as np

# ── CONFIG ────────────────────────────────────────────────────────────────────
TRAINING_FOLDER = "Training_images"   # Folder with your labeled face images
MODEL_OUTPUT    = "model.xml"         # Where the trained model will be saved
CASCADE_PATH    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
# ──────────────────────────────────────────────────────────────────────────────


def load_training_data(folder_path):
    """
    Walks through every image in Training_images/.
    For each image:
      1. Converts it to grayscale  (LBPH needs grayscale)
      2. Detects the face using Haar Cascade
      3. Crops and resizes the face region to 200×200 px
      4. Assigns a numeric ID to the person (based on filename)

    Returns:
        face_samples  – list of grayscale face arrays
        labels        – list of integer IDs matching each face
        label_map     – dict  {int_id: "Person Name"}
    """
    face_cascade  = cv2.CascadeClassifier(CASCADE_PATH)
    face_samples  = []
    labels        = []
    label_map     = {}          # e.g. {0: "Surya K S", 1: "aparna", ...}
    current_label = 0

    # Supported image extensions
    supported = (".jpg", ".jpeg", ".png", ".bmp", ".jfif")

    print(f"\n📂  Scanning '{folder_path}' ...\n")

    for filename in sorted(os.listdir(folder_path)):
        if not filename.lower().endswith(supported):
            print(f"   ⚠  Skipping non-image file: {filename}")
            continue

        # Person name = filename without extension
        person_name = os.path.splitext(filename)[0]
        image_path  = os.path.join(folder_path, filename)

        # --- Step 1: Read image ---
        img_bgr  = cv2.imread(image_path)
        if img_bgr is None:
            print(f"   ⚠  Could not read: {filename} — skipping")
            continue

        # --- Step 2: Convert to grayscale ---
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # --- Step 3: Detect face(s) ---
        faces = face_cascade.detectMultiScale(
            img_gray,
            scaleFactor = 1.1,   # How much the image is shrunk each pass
            minNeighbors= 5,     # Higher = stricter (fewer false positives)
            minSize     = (50, 50)
        )

        if len(faces) == 0:
            print(f"   ⚠  No face found in '{filename}' — skipping")
            continue

        # Use the FIRST (largest) detected face
        (x, y, w, h) = faces[0]
        face_roi = img_gray[y:y+h, x:x+w]

        # --- Step 4: Resize to uniform size (helps LBPH accuracy) ---
        face_roi = cv2.resize(face_roi, (200, 200))

        # --- Assign label ---
        if person_name not in label_map.values():
            label_map[current_label] = person_name
            label_id = current_label
            current_label += 1
        else:
            label_id = [k for k, v in label_map.items() if v == person_name][0]

        face_samples.append(face_roi)
        labels.append(label_id)

        print(f"   ✅  '{filename}'  →  Label {label_id} ({person_name})")

    return face_samples, labels, label_map


def train_and_save(face_samples, labels, label_map, model_path):
    """
    Creates an LBPH recognizer, trains it on the collected
    face samples, and saves both the model and label map.
    """
    if not face_samples:
        print("\n❌  No usable face data found. Check your Training_images folder.")
        return

    # --- Create LBPH recognizer ---
    #   radius      : pixel radius for LBP pattern (default 1)
    #   neighbors   : sampling points on circle (default 8)
    #   grid_x/y    : number of cells to divide face into (default 8×8)
    #   threshold   : built-in reject threshold (we override this in face_detection.py)
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius    = 1,
        neighbors = 8,
        grid_x    = 8,
        grid_y    = 8,
        threshold = 10000   # Set very high so predict() always returns a result;
                            # we apply our own threshold in face_detection.py
    )

    print(f"\n🏋  Training LBPH model on {len(face_samples)} face(s)...")
    recognizer.train(face_samples, np.array(labels))

    # Save the model
    recognizer.save(model_path)
    print(f"💾  Model saved → '{model_path}'")

    # Save label map as a simple text file next to the model
    label_file = model_path.replace(".xml", "_labels.txt")
    with open(label_file, "w") as f:
        for label_id, name in label_map.items():
            f.write(f"{label_id},{name}\n")
    print(f"🏷   Labels saved → '{label_file}'")

    print("\n📋  Registered people:")
    for lid, name in label_map.items():
        print(f"     [{lid}]  {name}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.exists(TRAINING_FOLDER):
        print(f"❌  Folder '{TRAINING_FOLDER}' not found.")
        exit(1)

    faces, labels, label_map = load_training_data(TRAINING_FOLDER)
    train_and_save(faces, labels, label_map, MODEL_OUTPUT)

    print("\n✅  Training complete!  Now run:  python face_detection.py\n")
