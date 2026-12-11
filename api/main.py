from fastapi.middleware.cors import CORSMiddleware
from fastapi import Depends
from sqlalchemy.orm import Session
from api.database import engine, get_db, Base
from api.db_models import PredictionRecord

# Create tables automatically on startup
Base.metadata.create_all(bind=engine)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np

app = FastAPI(
    title="InsightML - Laptop Price Prediction API",
    description="Machine Learning API to predict laptop prices using trained XGBoost pipeline",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (e.g. http://localhost:5173)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load the trained pipeline at startup
MODEL_PATH = "models/laptop_price_model.joblib"
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

# 2. Define Input Data Schema with Pydantic
class LaptopInput(BaseModel):
    ram_gb: int = Field(..., example=16, description="RAM in GB")
    rom_gb: int = Field(..., example=512, description="Storage in GB")
    display_size: float = Field(..., example=15.6, description="Screen size in inches")
    resolution_width: int = Field(..., example=1920, description="Display width in pixels")
    resolution_height: int = Field(..., example=1080, description="Display height in pixels")
    warranty: int = Field(..., example=1, description="Warranty in years")
    brand: str = Field(..., example="Asus")
    processor_tier: str = Field(..., example="Intel Core i5")
    Ram_type: str = Field(..., example="DDR4")
    ROM_type: str = Field(..., example="SSD")
    OS: str = Field(..., example="Windows 11 OS")
    is_dedicated_gpu: bool = Field(..., example=True)

# 3. Health Check Endpoint
@app.get("/")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

# 4. Prediction Endpoint
@app.post("/predict")
def predict_price(laptop: LaptopInput, db: Session = Depends(get_db)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
    
    total_pixels = laptop.resolution_width * laptop.resolution_height
    
    input_df = pd.DataFrame([{
        'ram_gb': laptop.ram_gb,
        'rom_gb': laptop.rom_gb,
        'display_size': laptop.display_size,
        'total_pixels': total_pixels,
        'warranty': laptop.warranty,
        'brand': laptop.brand,
        'processor_tier': laptop.processor_tier,
        'Ram_type': laptop.Ram_type,
        'ROM_type': laptop.ROM_type,
        'OS': laptop.OS,
        'is_dedicated_gpu': laptop.is_dedicated_gpu
    }])
    
    log_pred = model.predict(input_df)[0]
    predicted_price = float(np.expm1(log_pred))
    
    # Save prediction to Database
    record = PredictionRecord(
        brand=laptop.brand,
        processor_tier=laptop.processor_tier,
        ram_gb=laptop.ram_gb,
        rom_gb=laptop.rom_gb,
        display_size=laptop.display_size,
        is_dedicated_gpu=laptop.is_dedicated_gpu,
        predicted_price=round(predicted_price, 2)
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    
    return {
        "prediction_id": record.id,
        "predicted_price_inr": round(predicted_price, 2),
        "status": "success"
    }

# New endpoint: Get prediction history
@app.get("/history")
def get_history(limit: int = 10, db: Session = Depends(get_db)):
    records = db.query(PredictionRecord).order_by(PredictionRecord.timestamp.desc()).limit(limit).all()
    return records