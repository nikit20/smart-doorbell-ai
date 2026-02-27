# 🔔 Smart Doorbell with AI Face Recognition

A real-time smart doorbell system that uses **computer vision** and **LBPH face recognition** to identify visitors, log attendance, and communicate with an ESP32 microcontroller — all running locally without any cloud dependency.

---

## 📸 Demo

> When someone rings the bell or walks past the PIR sensor, the system activates the camera, detects and identifies the face in real time, and logs the event with a timestamp.

| Recognized Visitor | Unknown Visitor |
|---|---|
| Green bounding box + Name | Red bounding box + "Unknown" |

---

## 🧠 How It Works

```
ESP32 (Bell / PIR trigger)
        ↓  Serial (USB)
face_detection.py
   ├── Haar Cascade  →  Detects face region
   ├── LBPH Model    →  Recognizes the person
   └── data.csv      →  Logs event + name + timestamp
        ↓
   ui.py             →  View logs in a searchable GUI
```

---

## ✨ Features

- **Real-time face detection** using OpenCV Haar Cascade
- **LBPH face recognition** (Local Binary Patterns Histogram) — lightweight, no GPU needed
- **ESP32 integration** via serial — triggers on doorbell press or PIR motion
- **Attendance/event logging** to CSV with date, time, and recognition status
- **Tkinter GUI** (`ui.py`) to browse and search all logged events
- **Modular design** — train, detect, and view are separate scripts
- **No cloud required** — fully offline and privacy-preserving

---

## 🗂️ Project Structure

```
smart-doorbell-ai/
│
├── face_detection.py      # Main script: camera loop + LBPH recognition
├── train_model.py         # One-time training script → produces model.xml
├── ui.py                  # Tkinter GUI to view data.csv logs
├── test.py                # Standalone test script (no serial dependency)
│
├── Training_images/       # Add labeled face images here (one per person)
│   ├── John Doe.jpg
│   └── Jane Smith.jpg
│
├── model.xml              # Generated after running train_model.py
├── model_labels.txt       # Generated after running train_model.py
├── data.csv               # Auto-generated event log
│
├── requirements.txt       # Python dependencies
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/smart-doorbell-ai.git
cd smart-doorbell-ai
```

### 2. Install dependencies
```bash
pip install opencv-contrib-python pyserial pandas
```

> ⚠️ You must install `opencv-contrib-python` (not just `opencv-python`) — the LBPH recognizer is in the `contrib` package.

### 3. Add training images
Place one or more clear face photos inside the `Training_images/` folder.
- **Filename = Person's name** (e.g., `John Doe.jpg`, `aparna.jpg`)
- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.jfif`

### 4. Train the model
```bash
python train_model.py
```
This generates `model.xml` and `model_labels.txt`. Re-run whenever you add new people.

### 5. Run the doorbell system
```bash
python face_detection.py
```
Press **`q`** to quit.

### 6. View the event log (optional)
```bash
python ui.py
```

---

## 🎯 Face Recognition — Confidence Threshold

LBPH recognition returns a **confidence score** (lower = better match):

| Confidence | Meaning |
|---|---|
| `0` | Perfect match |
| `< 50` | High confidence |
| `50–80` | Reasonable match |
| `≥ 80` | Treated as Unknown |

The threshold is set in `face_detection.py`:
```python
CONFIDENCE_THRESHOLD = 80   # Tune this for your lighting conditions
```

---

## 🔌 Hardware Requirements (Optional)

| Component | Purpose |
|---|---|
| ESP32 microcontroller | Sends `BELL_TRIGGERED` / `PIR_TRIGGERED` via serial |
| PIR motion sensor | Detects movement at the door |
| Doorbell button | Triggers the bell event |
| USB webcam | Face capture |

> The software runs fully without the ESP32 — it will fall back gracefully and only use the camera.

---

## 🛠️ Tech Stack

| Technology | Role |
|---|---|
| Python 3.x | Core language |
| OpenCV (`opencv-contrib-python`) | Face detection + LBPH recognition |
| Haar Cascade Classifier | Face region detection |
| LBPH Face Recognizer | Identity prediction |
| PySerial | ESP32 communication |
| Tkinter + Pandas | GUI log viewer |

---

## 🚀 Future Improvements

- [ ] Upgrade to CNN-based recognition (DeepFace / FaceNet) for better accuracy under varied lighting
- [ ] Push-notification to mobile app when an unknown visitor is detected
- [ ] Multi-camera support
- [ ] Face enrollment UI (add new people without editing files)
- [ ] MQTT integration for smart home systems

---

## 📄 License

This project is open for educational and evaluation purposes.

---

## 👤 Author

**[Your Name]**  
[LinkedIn](https://linkedin.com/in/yourprofile) · [GitHub](https://github.com/yourusername) · [Email](mailto:you@example.com)
