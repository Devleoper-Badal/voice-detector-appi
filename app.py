from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Depends
from fastapi.responses import JSONResponse
import torch
import io
import os
from dotenv import load_dotenv
from model_utils import VoiceClassifier, predict_audio

# ---------- LOAD ENV ----------
load_dotenv()
API_KEY = os.getenv("API_KEY")

app = FastAPI(
    title="Human vs AI Voice Detector API",
    description="Detect whether a voice sample is Human or AI-generated",
    version="1.0.0"
)

# ---------- SECURITY ----------
def verify_api_key(x_api_key: str = Header(None)):
    if API_KEY is None:
        raise HTTPException(status_code=500, detail="API key not configured on server")
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")

# ---------- MODEL LOAD ----------
MODEL_PATH = "models/voice_detector_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    model = VoiceClassifier()  # IMPORTANT: input dim must match training (240)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)
    model = None

# ---------- ROUTES ----------
@app.get("/")
def root():
    return {
        "status": "API Running",
        "message": "Human vs AI Voice Detector"
    }

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    api_key: str = Depends(verify_api_key)
):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    if not file.filename.lower().endswith((".wav", ".mp3")):
        raise HTTPException(status_code=400, detail="Only .wav or .mp3 files allowed")

    try:
        audio_bytes = await file.read()
        audio_buffer = io.BytesIO(audio_bytes)

        label, confidence = predict_audio(audio_buffer, model, DEVICE)

        return JSONResponse(content={
            "prediction": label,  # HUMAN or AI_GENERATED
            "confidence": round(float(confidence), 4)
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
