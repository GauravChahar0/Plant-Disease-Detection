# 🌿 PlantGuard AI — Plant Disease Detection

An AI-powered full-stack web application that analyzes plant leaf images using a PyTorch **MobileNetV2** deep learning model and a **FastAPI** backend, delivering instant plant/disease classification, confidence scores, severity indicators, and treatment guidance.

> Live Demo: https://plant-disease-detection-z7mt.onrender.com/

---

## ✨ Features

- **AI Leaf Classification:** Uses a PyTorch **MobileNetV2** architecture (`224×224` RGB input with ImageNet normalization) to return the **Top 5 predictions** with softmax confidence scores.
- **Actionable Diagnostics:** Displays condition descriptions, severity badges (`Healthy`, `Moderate`, `High Risk`, `Critical`), and recommended treatment/management steps.
- **Drag-and-Drop Web UI:** Clean, responsive interface with image preview, animated confidence ring, and probability comparison bars.
- **Light & Dark Mode:** Automatic system-theme detection with manual toggle saved in `localStorage`.
- **Interactive FAQ & Crop Coverage Guide:** Filterable FAQ accordion covering model details, photo capture tips, bio-remedies, and privacy.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.11, FastAPI, Uvicorn, `python-multipart` |
| **Deep Learning** | PyTorch, `torchvision` (MobileNetV2), NumPy, Pillow (PIL) |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Training** | Jupyter Notebook (`project_notebook.ipynb`) with Transfer Learning |
| **Deployment** | Render Web Service (`render.yaml`) |

---

## 📁 Project Structure

```text
Plant-Disease-Detection-main/
├── app.py                              # FastAPI backend, model loader, disease DB, & static UI server
├── requirements.txt                    # Python dependencies (configured with PyTorch CPU index)
├── render.yaml                         # Render Web Service deployment blueprint
├── project_notebook.ipynb              # Colab/Jupyter training notebook (Default vs Fine-Tuned MobileNetV2)
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
├── .vscode/
│   └── settings.json                   # VS Code Live Server port configuration (5501)
├── frontend/
│   ├── index.html                      # Web UI markup, FAQ accordion, and theme/modal scripts
│   ├── style.css                       # Light/Dark themes, responsive layout, animations
│   └── app.js                          # Upload handling, environment-aware API routing, result rendering
└── model/
    └── plant_disease_mobilenetv2.pth   # Saved PyTorch MobileNetV2 checkpoint
```

---

## 🧠 Model & Dataset Notes

- **Architecture:** `torchvision.models.mobilenet_v2` with a custom linear classification head (`1280 → num_classes`).
- **Preprocessing Pipeline:**
  1. Resize shorter edge to `256`
  2. Center crop to `224 × 224`
  3. Convert to tensor & normalize with ImageNet stats (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Training Notebook (`project_notebook.ipynb`):**
  - Uses the Kaggle **New Plant Diseases Dataset (Augmented)**.
  - Compares **Model A (Frozen Backbone)** vs. **Model B (Fine-Tuned)** MobileNetV2 and exports evaluation plots and weights.
- **Included Checkpoint (`model/plant_disease_mobilenetv2.pth`):**
  - Embeds **9 crop classes**: `Apple`, `Cherry`, `Corn`, `Grape`, `Peach`, `Pepper`, `Potato`, `Strawberry`, `Tomato`.
  - `app.py` (`DISEASE_INFO`) also includes full metadata for **27 specific `Plant___Condition` classes** (e.g., `Apple___Apple_Scab`, `Potato___Late_Blight`, `Tomato___Early_Blight`) in addition to the 9 crop-level classes, so dropping in a 38-class checkpoint works out of the box (with `class_names` read from the checkpoint or `model/class_names.json`).

---

## 🚀 Local Setup & Running

### 1. Clone the Repository
```bash
git clone https://github.com/GauravChahar0/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
> **Note:** `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` to keep installs lightweight and cloud-friendly. If you have an NVIDIA GPU locally and want CUDA acceleration, install the CUDA build of `torch` and `torchvision` from [pytorch.org](https://pytorch.org/get-started/locally/).

### 4. Start the Application
```bash
python app.py
```
Or run Uvicorn directly:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open in Browser
Visit **http://localhost:8000**

---

## 💻 Using with VS Code Live Server (Optional)

If you prefer editing the frontend with **VS Code Live Server** (configured on port `5501` in `.vscode/settings.json`):
1. Start the FastAPI backend in a terminal:
   ```bash
   python app.py
   ```
2. Right-click `frontend/index.html` in VS Code and select **Open with Live Server** (`http://127.0.0.1:5501/frontend/index.html`).
3. `frontend/app.js` automatically detects localhost Live Server ports and forwards prediction requests to `http://127.0.0.1:8000/api/predict`.

---

## ☁️ Deploying on Render

This repository includes a [`render.yaml`](render.yaml) blueprint configured for Render's **Web Service**.

> ⚠️ **Important:** Deploy as a **Web Service**, **not** a *Static Site*. Static Sites cannot run Python, FastAPI, or PyTorch, which causes `/api/predict` to return `404`.

### Manual Render Setup
1. Open the [Render Dashboard](https://dashboard.render.com/) and click **New +** → **Web Service**.
2. Connect the GitHub repository.
3. Use the following settings:
   - **Runtime / Environment:** `Python` (`PYTHON_VERSION=3.11.0`)
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Click **Deploy Web Service**.

> **Free Tier Note:** Render Free instances sleep after inactivity. The first request after sleep may take ~30–50 seconds while the container starts and PyTorch loads the model weights.

---

## 📡 API Reference

### `GET /`
Serves the PlantGuard AI web application (`frontend/index.html`).

### `GET /api/health` *(alias: `GET /health`)*
Checks API status, loaded model state, number of classes, and active PyTorch device (`cpu` or `cuda`).

**Example Response (`200 OK`):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "classes_loaded": true,
  "num_classes": 9,
  "device": "cpu"
}
```

### `POST /api/predict` *(alias: `POST /predict`)*
Accepts a `multipart/form-data` image upload under the `file` field (`JPG`, `PNG`, `BMP`, `WebP`; max **10 MB**).

**Example Request:**
```bash
curl -X POST -F "file=@leaf.jpg" http://localhost:8000/api/predict
```

**Example Response (`200 OK`):**
```json
{
  "success": true,
  "predictions": [
    {
      "class_name": "Tomato",
      "plant": "Tomato",
      "disease": "Plant Foliage",
      "confidence": 54.26,
      "description": "Identified as Tomato (Solanum lycopersicum) leaf.",
      "treatment": "Inspect for early/late blight, stake plants for airflow, and water directly at the root zone.",
      "severity": "none"
    }
  ],
  "top_prediction": {
    "class_name": "Tomato",
    "plant": "Tomato",
    "disease": "Plant Foliage",
    "confidence": 54.26,
    "description": "Identified as Tomato (Solanum lycopersicum) leaf.",
    "treatment": "Inspect for early/late blight, stake plants for airflow, and water directly at the root zone.",
    "severity": "none"
  }
}
```

**Error Status Codes:**
- `400 Bad Request` — Missing/non-image `Content-Type` or corrupted/unsupported image file
- `413 Content Too Large` — Uploaded file exceeds 10 MB (`MAX_UPLOAD_BYTES`)
- `503 Service Unavailable` — Model checkpoint or class names failed to load
- `500 Internal Server Error` — Unexpected inference error

---

## ⚠️ Disclaimer

Predictions and confidence scores generated by the AI model are for informational and educational guidance only and do not replace professional agricultural or plant pathology diagnostics.
