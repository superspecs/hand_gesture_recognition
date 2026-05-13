# Hand Gesture Recognition — Project Documentation

This repository implements an end-to-end pipeline for **collecting hand landmark data**, **training a neural classifier** on those features, and **running real-time inference** combined with **speech input** and optional **generative-AI responses**. The intended demo maps recognized gestures to **two virtual “drones”** based on where the hand appears on screen.

**Quick start (install and run only):** see [README_EXECUTION.md](README_EXECUTION.md).

---

## Table of contents

1. [What this project does](#what-this-project-does)
2. [Repository layout](#repository-layout)
3. [Technology stack](#technology-stack)
4. [Theory: MediaPipe hands and feature vectors](#theory-mediapipe-hands-and-feature-vectors)
5. [Data formats (CSV)](#data-formats-csv)
6. [File-by-file code reference](#file-by-file-code-reference)
7. [Machine learning workflow (notebook)](#machine-learning-workflow-notebook)
8. [Runtime workflow (live application)](#runtime-workflow-live-application)
9. [Innovation and design choices](#innovation-and-design-choices)
10. [Setup and how to run](#setup-and-how-to-run)
11. [Security and secrets](#security-and-secrets)
12. [Known gaps and how to align train vs run](#known-gaps-and-how-to-align-train-vs-run)

---

## What this project does

| Stage | Purpose |
|--------|--------|
| **Capture** | Record **21 hand landmarks** × **(x, y, z)** per frame from the webcam into a labeled CSV (`saving_data_in_csv.py`). |
| **Train** | Build a **fully connected (dense) Keras** classifier on merged gesture CSVs, with **standardized** features and **one-hot** labels (`classifier-hand-gesture.ipynb`). |
| **Deploy / demo** | Load **`model.h5`**, run **MediaPipe** on each frame, **predict** a gesture class, split **left vs right half** of the frame for **“Drone 1” / “Drone 2”**, optionally **listen to speech**, call **Google Gemini** for a short reply, and save a **“selfie”** when the transcript contains “selfie” (`controlling_drones.py` + `prompting.py`). |

---

## Repository layout

| Path | Role |
|------|------|
| `saving_data_in_csv.py` | Interactive script: prompt for a **label**, open camera **index 0**, capture rows into `dataset_csv/<label>.csv`. |
| `dataset_csv/` | Stored training-style CSVs: per-gesture files (`left_back.csv`, …), combined `gestures.csv`, `new_gestures.csv`, and a small `1.csv`. |
| `classifier-hand-gesture.ipynb` | **Kaggle-oriented** notebook: load `gestures.csv`, preprocess, define **MLP**, train, evaluate, **`model.save('model.h5')`**. |
| `model.h5` | Serialized **Keras** model weights + architecture (produced by the notebook). |
| `controlling_drones.py` | **Main demo**: webcam loop, gesture prediction, dual-drone UI text, speech + Gemini, selfie save under `photos/`. |
| `prompting.py` | Thin wrapper: configure **`google.generativeai`** with **`gemini-pro`** and expose `response(prompt)`. |
| `api_key.py` | **Not in repo** (listed in `.gitignore`). Expected to define `get_gemini_key()` returning your API key string. |
| `.gitignore` | Ignores `api_key.py`, `using_CNN`, `photos`. |
| `venv/` | Local virtual environment (if present); **do not commit** large env trees to git in real projects. |

---

## Technology stack

| Area | Library / tool | How it is used here |
|------|----------------|---------------------|
| **Vision I/O** | **OpenCV** (`cv2`) | `VideoCapture(0)`, `read()`, `flip`, `cvtColor` BGR↔RGB, `imshow`, `waitKey`, `putText`, `line`, `imwrite`. |
| **Hand pose** | **MediaPipe** `mp.solutions.hands` | `Hands(...)` processes RGB frames; returns `multi_hand_landmarks` with 21 points per hand. |
| **Drawing** | **MediaPipe** `mp.solutions.drawing_utils` | `draw_landmarks` overlays skeleton on the preview. |
| **Numerics** | **NumPy** | Flatten landmarks to shape `(1, 63)` for `model.predict`. |
| **Deep learning** | **TensorFlow Keras** | `load_model`, `Sequential`, `Dense`, `Input`, `compile`, `fit`, `evaluate`, `save`. |
| **Tabular data (training)** | **Pandas** | `read_csv`, `DataFrame`, column drop, `head`. |
| **ML preprocessing** | **scikit-learn** | `StandardScaler` on all 63 numeric columns; `OneHotEncoder` on string labels; `train_test_split`. |
| **Speech** | **SpeechRecognition** | `Recognizer`, `Microphone`, `listen`, `recognize_google` (Google’s web speech API). |
| **LLM** | **Google Generative AI** (`google.generativeai`) | `GenerativeModel('gemini-pro')`, `generate_content`. |
| **Notebook** | **Jupyter / Kaggle** | Notebook cells reference `/kaggle/input/gestures/gestures.csv`. |
| **Optional** | **Matplotlib** | Imported in the notebook for plotting (no custom plots shown in the saved cell outputs). |

**Python**: The bundled `venv` in this workspace was built with **Python 3.9** (MediaPipe 0.10.14 present). Your own environment should match the versions you install for TensorFlow and MediaPipe compatibility on your OS.

---

## Theory: MediaPipe hands and feature vectors

### Landmarks

MediaPipe Hands estimates **21 3D landmarks** per detected hand in **normalized image coordinates**:

- **`x`, `y`**: roughly in **[0, 1]** relative to image width and height.
- **`z`**: depth relative to the wrist, **smaller magnitude** than x/y; still useful for pose disambiguation.

Indices `0`–`20` follow MediaPipe’s convention (wrist, thumb chain, index chain, …). Connections drawn use `mp_hands.HAND_CONNECTIONS`.

### Feature vector size

For **one hand**, each frame contributes:

\[
21 \text{ landmarks} \times 3 \text{ coordinates} = 63 \text{ features}
\]

The training notebook and `controlling_drones.py` both assume this **63-dimensional** vector (flattened row-major: landmark 0 \((x,y,z)\), landmark 1 \((x,y,z)\), …).

### Single-hand assumption in capture

`saving_data_in_csv.py` sets `max_num_hands=1`, so only one hand is tracked when recording data. The drone script uses default `Hands()` (typically **two** hands possible) but still flattens **each** detected hand independently in a loop.

---

## Data formats (CSV)

### Header (capture script and merged datasets)

First column:

- **`Label`**: string class name (e.g. `left_thumbs_up`, or whatever you typed at the prompt).

Then **63 numeric columns** named in this **repeating pattern** (see `saving_data_in_csv.py`):

```text
x_0, y_0, z_0, x_1, y_1, z_1, …, x_20, y_20, z_20
```

So column order is: for landmark index `i`, columns are **`x_i`, `y_i`, `z_i`** (not `i_x`).

### Row semantics

Each row is **one sampled instant** where a hand was visible and the sampling interval elapsed (in the capture script). Values are **raw MediaPipe outputs** (not scaled in the CSV).

### Bundled datasets

- **`gestures.csv`**: Large merged file used in the notebook example (~12k rows in the notebook output).
- **`new_gestures.csv`**: Another merged collection (different size).
- **Per-class files** (`left_back.csv`, `left_forward.csv`, …): Same schema; useful for incremental collection before merging.

---

## File-by-file code reference

### `saving_data_in_csv.py`

| Piece | Detail |
|--------|--------|
| **Imports** | `cv2`, `mediapipe`, `os`, `time`, `csv`. |
| **`capture_gestures_to_csv(label, save_dir="dataset_csv", interval=0.1, max_images=1000)`** | Main capture routine. |
| **`os.makedirs(save_dir, exist_ok=True)`** | Ensures output folder exists. |
| **CSV path** | `dataset_csv/<label>.csv` where `<label>` is the user-provided string (sanitation is **not** applied—avoid special characters if you care about filenames). |
| **CSV writer** | Writes header row once, then one row per captured sample. |
| **`VideoCapture(0)`** | Default **first** camera device. |
| **`time.sleep(5)`** | **5 second** delay before processing starts—gives you time to position your hand after the script starts. |
| **`mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)`** | Single-hand tracking; require **≥ 0.5** confidence for initial detection. |
| **Main loop** | Until `cap` closes, `q` pressed, or `max_images` reached. |
| **`cv2.flip(frame, 1)`** | **Horizontal mirror** so the feed feels like a mirror to the user. |
| **`cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`** | MediaPipe expects **RGB**; OpenCV uses **BGR** by default. |
| **`hands.process(rgb_frame)`** | Runs the hand landmark model. |
| **Drawing** | If landmarks exist, draws skeleton with `draw_landmarks`. |
| **Rate limiting** | Only appends a row if `current_time - last_capture_time >= interval` (default **0.1 s** → up to ~10 samples/sec per visible hand). |
| **Row content** | `[label] + [each landmark’s x, y, z in order]`. |
| **On-screen HUD** | Red label name; green capture count `captured_count/max_images`. |
| **Exit** | `q` key **or** reaching `max_images`. |
| **Cleanup** | `cap.release()`, `destroyAllWindows()`. |
| **Script entry** | `label = input(...)` then `capture_gestures_to_csv(label)` — **runs immediately** when you execute the file. |

### `classifier-hand-gesture.ipynb` (logical specification)

The notebook is the **training recipe**. Important cells:

| Step | Code idea | Technical detail |
|------|-----------|------------------|
| **Environment** | Walks `/kaggle/input` | Confirms **`gestures.csv`** path on **Kaggle**; locally you would `read_csv("dataset_csv/gestures.csv")` (or equivalent). |
| **Imports** | `tensorflow`, `keras.layers` (`Dense`, `Input`), `Sequential`, `sklearn` split/scaler/encoder, `csv` (imported but not central to shown logic). |
| **Load X** | `pd.read_csv(...)` | Full table including `Label`. |
| **Split y** | `y = X['Label']`; `X.drop('Label', axis=1, inplace=True)` | Features-only `X`; labels in `y`. |
| **`StandardScaler`** | `fit_transform` on all feature columns | **Zero mean, unit variance** per column across the dataset. Result stored back in `X` as a `DataFrame` with same column names. |
| **Class list** | 12 strings: `left_back`, `right_back`, `left_forward`, `right_forward`, `left_thumbs_down`, `right_thumbs_down`, `left_thumbs_left`, `right_thumbs_left`, `left_thumbs_right`, `right_thumbs_right`, `left_thumbs_up`, `right_thumbs_up` | Defines **fixed label universe** for `OneHotEncoder(categories=[labels], ...)`. |
| **`OneHotEncoder`** | `sparse=False` (legacy sklearn API in the notebook) | Produces dense 12-wide binary vectors. |
| **`train_test_split`** | `test_size=0.2`, `random_state=1` | **80/20** holdout; reproducible shuffle. |
| **Architecture** | `Sequential` MLP | `Input(63)` → `Dense(128, relu)` → `Dense(64, relu)` → `Dense(128, relu)` → `Dense(64, relu)` → `Dense(32, relu)` → `Dense(12, softmax)` |
| **Parameter count** | Shown in `model.summary()` | About **35.5k** trainable parameters (all in dense layers). |
| **Compile** | `optimizer='adam'`, `loss='categorical_crossentropy'`, `metrics=['accuracy']` | Standard multi-class setup; softmax + categorical CE. |
| **Train** | `epochs=10`, `batch_size=40`, `validation_split=0.2` | Of the **training** split, **20%** is used as **validation** during each epoch (not the same as the final `X_test`). |
| **Evaluate** | `model.evaluate(X_test, y_test)` | Reports `test_loss`, `test_accuracy`. |
| **Save** | `model.save('model.h5')` | HDF5 format containing graph + weights. |

**Note on model type:** Despite `.gitignore` mentioning `using_CNN`, the **checked-in training path is an MLP on tabular landmarks**, not a convolutional neural network on pixels.

### `prompting.py`

| Piece | Detail |
|--------|--------|
| **`from api_key import get_gemini_key`** | Loads your key from a **local** module (you must create it). |
| **`IPython.display` imports** | Present but **`response()` does not use them`** — they are only useful if you run snippets in Jupyter. |
| **`os.environ['GOOGLE_API_KEY']`** | Sets env var then `genai.configure(api_key=...)`. |
| **`GenerativeModel('gemini-pro', generation_config={...})`** | **`temperature` 0.7** (stochasticity), **`max_output_tokens` 50** (short replies). |
| **`response(prompt)`** | `generate_content` → `str(response.text)` returned to caller. |

### `controlling_drones.py`

| Piece | Detail |
|--------|--------|
| **Model load** | `load_model('model.h5')` from working directory. |
| **MediaPipe** | `hands = mp_hands.Hands()` — **default** parameters (differs from capture script’s explicit confidence / `max_num_hands`). |
| **`photos/`** | Created if missing; used for selfie JPEGs. |
| **`labels = ['back', 'forward', 'down', 'left', 'right', 'up']`** | **Six** human-readable command names used in on-screen strings. |
| **Speech** | Global `recognizer = sr.Recognizer()`; `listen_for_speech()` uses default microphone. |
| **Screen geometry** | Reads `CAP_PROP_FRAME_WIDTH/HEIGHT` once for wrist-based splitting. |
| **Loop** | Mirror flip each frame; poll keys each iteration. |
| **`m` key** | Sets `listening_for_speech = True` for **one** pass: blocks on `listen()`, then calls `response(transcribed_text)`, then clears flag. |
| **Gemini + selfie branch** | If `"selfie"` appears in **lowercased** transcript, writes `photos/selfie_<n>.jpg` using **current BGR frame** (mirrored) and forces `output_text = "selfie clicked"`. |
| **Hand branch** | For each `hand_landmarks`: draw landmarks; read `landmarks[0]` as **wrist**; scale wrist **x** by `screen_width`; build `data` as `np.array([[x,y,z] for each landmark]]).flatten()` → length **63**. |
| **Prediction** | `model.predict(np.expand_dims(data, axis=0))` — **no `StandardScaler` applied here** in code. |
| **`gesture = np.argmax(prediction)`** | Integer class index. |
| **Drone assignment** | If `wrist_x < screen_width/2` → text uses **“Drone 1”**, else **“Drone 2”**. Vertical blue line at `screen_width // 2` visualizes the split. |
| **HUD strings** | Red: drone commands and transcript; green: Gemini `output_text`. |
| **`q`** | Quit. |

---

## Machine learning workflow (notebook)

```mermaid
flowchart LR
  A[gestures.csv] --> B[Split Label / features]
  B --> C[StandardScaler fit_transform]
  B --> D[OneHotEncoder on labels]
  C --> E[train_test_split 80/20]
  D --> E
  E --> F[Keras MLP fit]
  F --> G[Evaluate on test split]
  F --> H[model.h5]
```

1. **Ingest** merged CSV with many rows per class.  
2. **Separate** `Label` from numeric landmark columns.  
3. **Normalize** features globally with `StandardScaler` (per-column mean/variance).  
4. **Encode** labels as **12-dimensional** one-hot vectors with a **fixed category order**.  
5. **Split** rows into train and test.  
6. **Train** MLP with Adam + categorical cross-entropy.  
7. **Persist** `model.h5` for offline inference.

---

## Runtime workflow (live application)

```mermaid
flowchart TD
  W[Webcam frame BGR] --> M[Mirror flip]
  M --> K{Key m?}
  K -->|yes| S[Listen microphone]
  S --> G[Google Speech to text]
  G --> L[Gemini response]
  L --> P{selfie in text?}
  P -->|yes| J[Save JPEG in photos/]
  M --> H[RGB + MediaPipe Hands]
  H --> N{Landmarks?}
  N -->|yes| R[Flatten 63D vector]
  R --> T[Keras predict softmax]
  T --> U[argmax class index]
  U --> V[Map wrist x to Drone 1 or 2]
  V --> D[Draw HUD + line]
  N -->|no| D
  D --> O[imshow until q]
```

**Per frame:** mirror → (optional speech branch on `m`) → RGB → MediaPipe → optional predict → draw text/line → show.

---

## Innovation and design choices

| Idea | Why it matters |
|------|----------------|
| **Landmark-based classification** | Lightweight: **no pixel CNN** required for a first prototype; works at low resolution if landmarks are stable. |
| **Mirrored webcam** | Improves usability for **ego-centric** interaction (user sees themselves intuitively). |
| **Temporal subsampling in capture** | `interval=0.1` avoids writing **duplicate** near-identical poses when the hand is static. |
| **Dual “drone” mapping by screen half** | Simple **spatial multiplexing**: one inferred command stream **per side** of the frame from a **single** camera—useful for demos without a second tracker. |
| **Speech + LLM layer** | Extends pure gesture UX with **natural language** queries and short **Gemini** answers; **“selfie”** is a special multimodal hook (voice trigger + vision save). |
| **Kaggle-ready notebook** | Training is reproducible in a cloud notebook with **read-only input** and **writable working** directory. |

---

## Setup and how to run

### 1. Python environment

Create a virtual environment (recommended), then install packages implied by the code, for example:

```bash
pip install opencv-python mediapipe numpy tensorflow pandas scikit-learn matplotlib speechrecognition pyaudio google-generativeai jupyter
```

**Notes:**

- **`pyaudio`** is often required for `speech_recognition` microphone access (platform-specific install steps apply on macOS/Linux/Windows).
- Match **TensorFlow** to your Python version and CPU/GPU per [official TensorFlow install docs](https://www.tensorflow.org/install).

### 2. API key module

Create **`api_key.py`** in the project root (it is gitignored) with something like:

```python
def get_gemini_key():
    return "YOUR_KEY_HERE"
```

Never commit real keys.

### 3. Collect data (optional)

```bash
python saving_data_in_csv.py
```

Enter a label when prompted; perform the gesture after the **5 s** countdown; press **`q`** to stop early.

### 4. Train or refresh the model

Open **`classifier-hand-gesture.ipynb`**, point `read_csv` to your **`dataset_csv/gestures.csv`** (or merge your CSVs first), run all cells, then copy the produced **`model.h5`** next to `controlling_drones.py`.

### 5. Run the demo

From the directory containing `model.h5`:

```bash
python controlling_drones.py
```

- Press **`q`** to exit.  
- Press **`m`** to trigger **one** speech listen + Gemini response cycle.

---

## Security and secrets

- **`api_key.py`** must stay private; `.gitignore` already excludes it.  
- **SpeechRecognition** using **`recognize_google`** sends audio to **Google’s speech service**; review compliance for your use case.  
- **Gemini** calls send **prompt text** to Google’s generative API.  
- **`photos/`** may contain identifiable images; it is gitignored in this repo’s `.gitignore`.

---

## Known gaps and how to align train vs run

This section documents **mismatches between the training notebook and `controlling_drones.py`** so you can fix them deliberately.

| Topic | Training (`classifier-hand-gesture.ipynb`) | Inference (`controlling_drones.py`) |
|--------|---------------------------------------------|-------------------------------------|
| **Number of classes** | **12** one-hot outputs (`Dense(12, softmax)`). | **`labels` has 6 names**; `argmax` still picks an index **0–11** if the model has 12 outputs, so the **string** shown may not match the classes the model was trained on. |
| **Label semantics** | Fine-grained: **left/right** × **back/forward/thumb directions**. | Coarse names: `back`, `forward`, `down`, `left`, `right`, `up`. |
| **Feature scaling** | **`StandardScaler`** fit on the training matrix. | Raw landmarks passed to **`model.predict`** — **distribution shift** vs training unless the model was retrained without scaling or you apply the **same** scaler. |

**Recommended fixes (pick one strategy):**

1. **Retrain** a **6-class** model on data labeled exactly `back` … `up`, save `model.h5`, and keep inference as-is **with** the same preprocessing as training.  
2. **Keep 12 classes** and change `labels` in `controlling_drones.py` to the **same 12 strings in the same order** as `OneHotEncoder(categories=[labels], ...)`.  
3. **Persist preprocessing**: `import joblib; joblib.dump(scaler, "scaler.gz")` after `fit_transform`, then in inference load and `transform` before `predict`.

---

## Summary

You now have a **single document** describing **what each artifact does**, **which libraries implement it**, **how CSVs and tensors are shaped**, **how training differs from the live demo**, and **how speech + Gemini + selfie** integrate on top of **MediaPipe + Keras**. Aligning **class count**, **label order**, and **scaling** between training and `controlling_drones.py` is the main engineering follow-up for a production-consistent system.
