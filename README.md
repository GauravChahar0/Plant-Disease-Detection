# PlantGuard AI — Plant Disease Detection

An AI-powered web application that detects plant diseases from leaf photos using a deep learning MobileNetV2 model.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Backend Server
```bash
python app.py
```
Or with uvicorn directly:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Open in Browser
Open **http://localhost:8000** in your web browser.

---

## Using with VS Code Live Server
If you prefer opening `frontend/index.html` using VS Code Live Server (port `5501` or `5500`), the frontend automatically connects to the backend running at `http://localhost:8000`. Just make sure `python app.py` is running in your terminal.

---

## API Endpoints

- `GET /` — Serves the web interface
- `POST /api/predict` (or `POST /predict`) — Upload leaf image for disease classification
- `GET /api/health` (or `GET /health`) — API and model health status
