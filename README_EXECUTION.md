# How to execute this project

This guide is only about **installing dependencies** and **running** the scripts. For architecture, data formats, and model details, see the main [README.md](README.md).

---

## Prerequisites

- **Python 3.9+** (3.10+ recommended for fewer library warnings).
- **Webcam** (default device index `0`).
- **Microphone** (optional, for voice features in `controlling_drones.py`).
- **Internet** (for Google Speech Recognition, Gemini API, and first-time package installs).

---

## 1. Clone or open the project

```bash
cd /path/to/hand_gesture_recognition-main
```

Use a **virtual environment** so MediaPipe and TensorFlow versions stay consistent:

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

---

## 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Speech (microphone):** the demo uses `speech_recognition`; you usually need **PyAudio**:

```bash
pip install pyaudio
```

On macOS, if `pyaudio` fails: `brew install portaudio` then run `pip install pyaudio` again.

---

## 3. API key (Gemini)

Voice + AI replies need a Google AI key. Create **`api_key.py`** in the project root (same folder as `controlling_drones.py`):

```python
def get_gemini_key():
    return "YOUR_API_KEY_HERE"
```

This file is listed in `.gitignore` — do not commit real keys.

---

## 4. Model file

The live demo expects **`model.h5`** in the project root (next to `controlling_drones.py`).

- If it is already in the repo, you can skip training.
- Otherwise train with **`classifier-hand-gesture.ipynb`**: point the notebook at your CSV (e.g. under `dataset_csv/`), run all cells, then copy the generated **`model.h5`** here.

---

## 5. Run the main application (gestures + drones + optional speech)

Always run from the project root with the venv **activated**:

```bash
source venv/bin/activate
cd /path/to/hand_gesture_recognition-main
python controlling_drones.py
```

| Key / action | Behavior |
|--------------|----------|
| **q** | Quit |
| **m** | Listen once on the microphone → speech-to-text → short Gemini reply on screen |
| Say **“selfie”** (after pressing **m**) | Saves current frame under `photos/selfie_*.jpg` |

**Notes:**

- The window shows hand landmarks, left/right “drone” labels, and a vertical line splitting the frame.
- If another app uses the camera, close it or change `VideoCapture(0)` to `1` in code for a different camera.

---

## 6. Other scripts

### Collect new gesture samples (CSV)

```bash
source venv/bin/activate
python saving_data_in_csv.py
```

Enter a label when prompted; wait for the countdown; perform the gesture; press **q** to stop early. Output: `dataset_csv/<label>.csv`.

### Train the classifier (notebook)

```bash
source venv/bin/activate
jupyter notebook
```

Open **`classifier-hand-gesture.ipynb`**, set the CSV path to your data, run all cells, then place **`model.h5`** in the project root for `controlling_drones.py`.

---

## 7. Common problems

| Problem | What to do |
|---------|------------|
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | You have MediaPipe **0.10.15+** without the old Solutions API. Use the venv and **`pip install -r requirements.txt`** (pins **mediapipe==0.10.14**). |
| `ImportError: cannot import name 'runtime_version' from 'google.protobuf'` | Upgrade protobuf: `pip install "protobuf>=4.23.0,<6"` (already in `requirements.txt`). |
| `ModuleNotFoundError: No module named 'tensorflow'` | Run `pip install -r requirements.txt` inside the **activated** venv. |
| `ImportError` for `api_key` | Add **`api_key.py`** with `get_gemini_key()` as above. |
| Wrong GitHub / wrong Python | Run **`which python`** and **`python -c "import sys; print(sys.executable)"`** — should point inside **`venv/`**. |

---

## Quick reference (copy-paste)

```bash
cd /path/to/hand_gesture_recognition-main
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install pyaudio
# create api_key.py with get_gemini_key()
# ensure model.h5 is present
python controlling_drones.py
```

For full technical documentation, see [README.md](README.md).
