
import cv2
import os
import numpy as np
from datetime import datetime
import threading
import queue

# ── CONFIG ────────────────────────────────────────────────────────────────────
TRAINING_FOLDER      = "Training_images"
MODEL_PATH           = "model.xml"
LABEL_FILE           = "model_labels.txt"
CASCADE_PATH         = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
ATTENDANCE_FILE      = "data.csv"

# ── RECOGNITION THRESHOLD ─────────────────────────────────────────────────────
# LBPH confidence is a distance (0 = perfect match, higher = worse match).
# Faces with confidence BELOW this number are accepted as recognized.
# Faces AT or ABOVE this number are labelled "Unknown".
# Recommended starting range: 70–90. Lower = stricter matching.
CONFIDENCE_THRESHOLD = 80

# Serial port config (adjust to your ESP32 port)
SERIAL_PORT = 'COM3'
BAUD_RATE   = 115200
# ──────────────────────────────────────────────────────────────────────────────


# ── HELPERS ───────────────────────────────────────────────────────────────────

def load_label_map(label_file):
    """
    Reads model_labels.txt and returns a dict: {int_id: "Person Name"}
    Example file contents:
        0,Surya K S
        1,aparna
    """
    label_map = {}
    if not os.path.exists(label_file):
        print(f"Warning: Label file '{label_file}' not found. Names will show as IDs.")
        return label_map
    with open(label_file, "r") as f:
        for line in f:
            line = line.strip()
            if "," in line:
                parts = line.split(",", 1)
                label_map[int(parts[0])] = parts[1]
    return label_map


def load_recognizer(model_path):
    """
    Loads the pre-trained LBPH model from disk.
    Must have been created by train_model.py beforehand.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found.\n"
            "Please run:  python train_model.py"
        )
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)
    print(f"LBPH model loaded from '{model_path}'")
    return recognizer


def ensure_csv():
    """Creates attendance CSV with header if it doesn't exist."""
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w") as f:
            f.write("Event,Name,Date,Time,Status\n")
        print(f"Created: {ATTENDANCE_FILE}")


def mark_attendance(event, name=None, status="Recognized"):
    """Appends one row to the attendance CSV."""
    now       = datetime.now()
    date_str  = now.strftime("%Y-%m-%d")
    time_str  = now.strftime("%H:%M:%S")
    name_str  = name if name else ""
    with open(ATTENDANCE_FILE, "a") as f:
        f.write(f"{event},{name_str},{date_str},{time_str},{status}\n")


def draw_label(frame, x, y, w, h, name, color):
    """Draws a bounding box and name label on the video frame."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    label_bg_y1 = y + h - 35
    label_bg_y2 = y + h
    cv2.rectangle(frame, (x, label_bg_y1), (x + w, label_bg_y2), color, cv2.FILLED)
    cv2.putText(frame, name, (x + 6, label_bg_y2 - 6),
                cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 2)


# ── SERIAL LISTENER (unchanged from original) ─────────────────────────────────

log_queue = queue.Queue()

def serial_listener():
    """Listens for BELL_TRIGGERED / PIR_TRIGGERED from ESP32 over serial."""
    try:
        import serial
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"Connected to serial port {SERIAL_PORT}")
        while True:
            if ser.in_waiting > 0:
                line = ser.readline().decode("utf-8").strip()
                if line == "BELL_TRIGGERED":
                    log_queue.put(("BELL", None, "Triggered"))
                elif line == "PIR_TRIGGERED":
                    log_queue.put(("PIR", None, "Triggered"))
    except Exception as e:
        print(f"Serial not available (running without ESP32): {e}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    ensure_csv()

    # --- Load LBPH model and label map ---
    recognizer = load_recognizer(MODEL_PATH)
    label_map  = load_label_map(LABEL_FILE)
    print(f"Known people: {list(label_map.values())}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}  (lower = stricter)\n")

    # --- Load Haar Cascade for face detection ---
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    # --- Start serial listener thread ---
    serial_thread = threading.Thread(target=serial_listener, daemon=True)
    serial_thread.start()

    # --- Start webcam ---
    cap = cv2.VideoCapture(1)       # Change to 0 if this doesn't work
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)   # Fallback to default camera

    print("Camera started. Press 'q' to quit.\n")

    while True:
        success, frame = cap.read()
        if not success:
            continue

        # ── Step 1: Convert frame to grayscale for detection ──────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Step 2: Detect faces using Haar Cascade ───────────────────────────
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor = 1.2,
            minNeighbors= 5,
            minSize     = (60, 60)
        )

        # ── Step 3: For each detected face, run LBPH recognition ──────────────
        for (x, y, w, h) in faces:
            # Crop the face region from the grayscale frame
            face_roi = gray[y:y+h, x:x+w]

            # Resize to same size used during training (200x200)
            face_roi = cv2.resize(face_roi, (200, 200))

            # ── Step 4: Ask LBPH to predict ───────────────────────────────────
            # predict() returns:
            #   label_id   -- integer ID of the closest known person
            #   confidence -- distance score (0 = perfect, higher = worse)
            label_id, confidence = recognizer.predict(face_roi)

            # ── Step 5: Apply threshold decision ──────────────────────────────
            if confidence < CONFIDENCE_THRESHOLD:
                # Good match — person is recognized
                person_name  = label_map.get(label_id, f"ID_{label_id}")
                display_name = person_name.upper()
                box_color    = (0, 200, 0)     # Green for recognized
                mark_attendance("FACE", person_name, status="Recognized")
            else:
                # Confidence too high — not a reliable match
                display_name = "Unknown"
                box_color    = (0, 0, 220)     # Red for unknown
                mark_attendance("FACE", "Unknown", status="Unrecognized")

            # Draw bounding box + name on the frame
            draw_label(frame, x, y, w, h, display_name, box_color)

            # Show confidence score for debugging (remove when done tuning)
            conf_text = f"Conf: {confidence:.1f}"
            cv2.putText(frame, conf_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 1)

        # ── Process any queued serial events (bell / PIR) ─────────────────────
        while not log_queue.empty():
            event, name, status = log_queue.get()
            mark_attendance(event, name, status)
            log_queue.task_done()

        # ── Display frame ─────────────────────────────────────────────────────
        cv2.imshow("Smart Doorbell - Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Exited cleanly.")


if __name__ == "__main__":
    main()
