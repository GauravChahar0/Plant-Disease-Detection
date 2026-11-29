# PlantGuard AI — Plant Disease Detection

An AI-powered web application that detects plant diseases from leaf photos using a deep learning MobileNetV2 model.

## Quick Start (Local)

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

## Deploying on Render

To deploy this project on Render:

1. In Render Dashboard, click **New +** and select **Web Service** (⚠️ **Do NOT select "Static Site"** because the app requires the Python/PyTorch backend).
2. Connect your GitHub repository.
3. Configure the settings:
   - **Environment:** `Python`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Click **Deploy Web Service**.

> **Note for Render Free Tier:**
> Free tier instances spin down after inactivity. The first request after a period of idle time may take 30–50 seconds to wake up the server.

---

## Using with VS Code Live Server
If you prefer opening `frontend/index.html` using VS Code Live Server (port `5501` or `5500`), the frontend automatically connects to the backend running at `http://localhost:8000`. Just make sure `python app.py` is running in your terminal.

---

## API Endpoints

- `GET /` — Serves the web interface
- `POST /api/predict` (or `POST /predict`) — Upload leaf image for disease classification
- `GET /api/health` (or `GET /health`) — API and model health status
