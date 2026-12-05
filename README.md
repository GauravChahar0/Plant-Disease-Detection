# 🌿 PlantGuard AI — Plant Disease Detection

An AI-powered full-stack web application that analyzes plant leaf images using a PyTorch **MobileNetV2** deep learning model and a **FastAPI** backend, delivering plant classification, Top 5 predictions, confidence scores, severity indicators, and treatment guidance.

> **Live Demo:** https://plant-disease-detection-z7mt.onrender.com/

---

## ✨ Features

- **AI Leaf Classification:** Uses a PyTorch **MobileNetV2** architecture (`224×224` RGB input with ImageNet normalization) to classify leaf images into **14 plant/crop categories** and return the Top 5 predictions with softmax confidence scores.
- **14 Plant Categories:** Supports Apple, Cherry, Corn, Grape, Peach, Pepper, Potato, Strawberry, Tomato, BlueBerry, Orange, Raspberry, Soybean, and Squash.
- **Actionable Diagnostics:** Displays plant information, condition descriptions, severity indicators (`Healthy`, `Moderate`, `High Risk`, `Critical`), and recommended treatment or management steps.
- **Drag-and-Drop Web UI:** Clean, responsive interface with image preview, animated confidence ring, and probability comparison bars.
- **Light & Dark Mode:** Automatic system-theme detection with manual toggle saved in `localStorage`.
- **Interactive FAQ & Crop Coverage Guide:** Filterable FAQ accordion covering model details, photo capture tips, bio-remedies, supported crops, and privacy.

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
├── app.py                              # FastAPI backend, model loader, plant information database, and static UI server
├── requirements.txt                    # Python dependencies (configured with PyTorch CPU index)
├── render.yaml                         # Render Web Service deployment blueprint
├── project_notebook.ipynb              # Jupyter training notebook (Default vs Fine-Tuned MobileNetV2)
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
├── .vscode/
│   └── settings.json                   # VS Code Live Server port configuration (5501)
├── frontend/
│   ├── index.html                      # Web UI markup, FAQ accordion, and theme/modal scripts
│   ├── style.css                       # Light/Dark themes, responsive layout, animations
│   └── app.js                          # Upload handling, API routing, and result rendering
└── model/
    └── plant_disease_mobilenetv2.pth   # Saved PyTorch MobileNetV2 checkpoint
```

---

## 🧠 Model & Dataset Notes

- **Architecture:** `torchvision.models.mobilenet_v2` with a custom linear classification head (`1280 → num_classes`).
- **Model Type:** Transfer learning and fine-tuning using the MobileNetV2 architecture.
- **Input Image Size:** `224 × 224` RGB.
- **Preprocessing Pipeline:**
  1. Resize shorter edge to `256`.
  2. Center crop to `224 × 224`.
  3. Convert image to tensor.
  4. Normalize using ImageNet statistics:
     - Mean: `[0.485, 0.456, 0.406]`
     - Standard Deviation: `[0.229, 0.224, 0.225]`

### Training Notebook (`project_notebook.ipynb`)

- Implements MobileNetV2 transfer learning.
- Compares default and fine-tuned MobileNetV2 configurations.
- Trains the model on the supported plant/crop categories.
- Exports trained model weights and evaluation plots.

### Included Checkpoint (`model/plant_disease_mobilenetv2.pth`)

The included checkpoint supports **14 plant/crop classes**:

| No. | Plant/Crop Class |
| :---: | :--- |
| 1 | Apple |
| 2 | Cherry |
| 3 | Corn |
| 4 | Grape |
| 5 | Peach |
| 6 | Pepper |
| 7 | Potato |
| 8 | Strawberry |
| 9 | Tomato |
| 10 | BlueBerry |
| 11 | Orange |
| 12 | Raspberry |
| 13 | Soybean |
| 14 | Squash |

- The model predicts the plant category from an uploaded leaf image.
- The application returns the Top 5 predictions with softmax confidence scores.
- `app.py` contains plant information, descriptions, severity indicators, and recommended management steps for supported categories.
- Class names are loaded from the checkpoint or `model/class_names.json`, ensuring consistency between model outputs and frontend results.

**Note:** The included checkpoint is a 14-class plant/crop classifier. It does not automatically provide 14-crop disease-specific classification. Identifying individual diseases requires a separately trained disease-level model with matching class names and output dimensions.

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
```

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` to keep installations lightweight and cloud-friendly.

If you have an NVIDIA GPU locally and want CUDA acceleration, install the compatible CUDA builds of `torch` and `torchvision` from [PyTorch Official Installation Guide](https://pytorch.org/get-started/locally/).

### 4. Start the Application

```bash
python app.py
```

Or run Uvicorn directly:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open in Browser

Visit:

```text
http://localhost:8000
```

---

## 💻 Using with VS Code Live Server (Optional)

If you prefer editing the frontend with **VS Code Live Server** (configured on port `5501` in `.vscode/settings.json`):

1. Start the FastAPI backend in a terminal:

   ```bash
   python app.py
   ```

2. Right-click `frontend/index.html` in VS Code and select **Open with Live Server**.

3. Open:

   ```text
   http://127.0.0.1:5501/frontend/index.html
   ```

4. `frontend/app.js` automatically detects localhost Live Server ports and forwards prediction requests to:

   ```text
   http://127.0.0.1:8000/api/predict
   ```

---

## ☁️ Deploying on Render

This repository includes a `render.yaml` blueprint configured for Render's **Web Service**.

> ⚠️ **Important:** Deploy as a **Web Service**, not a Static Site. Static Sites cannot run Python, FastAPI, or PyTorch, which causes `/api/predict` to return `404`.

### Manual Render Setup

1. Open the [Render Dashboard](https://dashboard.render.com/).
2. Click **New + → Web Service**.
3. Connect your GitHub repository.
4. Configure the following settings:

| Setting | Value |
| :--- | :--- |
| **Runtime / Environment** | Python |
| **Python Version** | `3.11.0` |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `uvicorn app:app --host 0.0.0.0 --port $PORT` |

5. Click **Deploy Web Service**.

> **Free Tier Note:** Render Free instances sleep after inactivity. The first request after sleep may take approximately 30–50 seconds while the container starts and PyTorch loads the model weights.

---

## 📡 API Reference

### 1. `GET /`

Serves the PlantGuard AI web application (`frontend/index.html`).

### 2. `GET /api/health`

**Alias:** `GET /health`

Checks:
- API status.
- Model loading state.
- Class names loading state.
- Number of supported plant/crop classes.
- Active PyTorch device (`cpu` or `cuda`).

**Example Response (`200 OK`):**

```json
{
  "status": "healthy",
  "model_loaded": true,
  "classes_loaded": true,
  "num_classes": 14,
  "device": "cpu"
}
```

### 3. `POST /api/predict`

**Alias:** `POST /predict`

Accepts an image upload using `multipart/form-data` under the `file` field.

**Supported Image Formats:**
- JPG / JPEG
- PNG
- BMP
- WebP

**Maximum Upload Size:** 10 MB.

**Example Request:**

```bash
curl -X POST \
  -F "file=@leaf.jpg" \
  http://localhost:8000/api/predict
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
      "description": "Identified as Tomato leaf.",
      "treatment": "Inspect the plant for visible signs of disease, maintain proper airflow, and water directly at the root zone.",
      "severity": "none"
    },
    {
      "class_name": "Potato",
      "plant": "Potato",
      "disease": "Plant Foliage",
      "confidence": 18.42,
      "description": "Possible Potato leaf classification.",
      "treatment": "Inspect leaves regularly and maintain appropriate growing conditions.",
      "severity": "none"
    }
  ],
  "top_prediction": {
    "class_name": "Tomato",
    "plant": "Tomato",
    "disease": "Plant Foliage",
    "confidence": 54.26,
    "description": "Identified as Tomato leaf.",
    "treatment": "Inspect the plant for visible signs of disease, maintain proper airflow, and water directly at the root zone.",
    "severity": "none"
  }
}
```

*Note: This is an illustrative response. Actual predictions, confidence scores, and the number of returned results depend on the model output and backend implementation.*

### Error Status Codes

| Status Code | Description |
| :--- | :--- |
| `400 Bad Request` | Missing/non-image content type or corrupted/unsupported image file |
| `413 Content Too Large` | Uploaded image exceeds 10 MB (`MAX_UPLOAD_BYTES`) |
| `503 Service Unavailable` | Model checkpoint or class names failed to load |
| `500 Internal Server Error` | Unexpected inference error |

---

## 🔒 Privacy & Security

- Uploaded images are processed by the backend for prediction.
- Only supported image formats are accepted.
- Upload size is limited to 10 MB.
- Avoid uploading images containing personal or sensitive information.
- Refer to the application's deployment and backend configuration for actual image storage and retention behavior.

---

## 🌱 Future Improvements

- Add disease-specific classification for all 14 supported plant categories.
- Expand the training dataset with additional plant varieties and disease conditions.
- Improve prediction accuracy through additional fine-tuning and data augmentation.
- Introduce multilingual support for treatment recommendations.
- Add downloadable prediction reports.
- Improve model performance and inference speed.

---

## ⚠️ Disclaimer

Predictions and confidence scores generated by PlantGuard AI are intended for informational and educational guidance only. They do not replace professional agricultural advice or plant pathology diagnostics.

For accurate disease identification and treatment decisions, consult a qualified agricultural expert or plant pathologist.

---

## 👨‍💻 Author

**Gaurav Chahar**

GitHub: https://github.com/GauravChahar0

---
