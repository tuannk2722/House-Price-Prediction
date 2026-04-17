# ============================================================
# INSTALL DEPENDENCIES (chạy lệnh này trước khi start server)
# pip install fastapi uvicorn joblib scikit-learn pandas numpy
# ============================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import pandas as pd
import numpy as np
import os

# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────
MODEL_PATH = "house_price_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file '{MODEL_PATH}' not found. "
        "Please export your trained model first:\n"
        "  import joblib\n"
        "  joblib.dump(hgb_best, 'house_price_model.pkl')"
    )

model = joblib.load(MODEL_PATH)

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────
app = FastAPI(
    title="House Price Prediction API",
    description="Predict California median house value using HistGradientBoostingRegressor",
    version="1.0.0",
)

# CORS — cho phép frontend (React/HTML) gọi API từ domain khác
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # production: thay bằng domain cụ thể, vd: ["https://yoursite.com"]
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────
OCEAN_PROXIMITY_OPTIONS = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]

class HouseFeatures(BaseModel):
    longitude: float = Field(..., example=-122.26, description="Kinh độ (càng nhỏ càng về phía Tây)")
    latitude: float = Field(..., example=37.84, description="Vĩ độ (càng lớn càng về phía Bắc)")
    housing_median_age: float = Field(..., example=50.0, ge=1, description="Tuổi trung vị của nhà trong block")
    total_rooms: float = Field(..., example=2239.0, ge=1, description="Tổng số phòng trong block")
    total_bedrooms: Optional[float] = Field(None, example=455.0, description="Tổng số phòng ngủ (để trống nếu không biết)")
    population: float = Field(..., example=990.0, ge=1, description="Dân số trong block")
    households: float = Field(..., example=419.0, ge=1, description="Số hộ gia đình trong block")
    median_income: float = Field(..., example=1.9911, ge=0, description="Thu nhập trung vị (đơn vị: chục nghìn USD)")
    ocean_proximity: str = Field(..., example="NEAR BAY", description=f"Vị trí so với biển. Các giá trị hợp lệ: {OCEAN_PROXIMITY_OPTIONS}")

class PredictionResponse(BaseModel):
    predicted_price: float
    predicted_price_formatted: str
    input_summary: dict

# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "House Price Prediction API is running",
        "docs": "/docs",        # Swagger UI
        "redoc": "/redoc",      # ReDoc UI
        "predict_endpoint": "POST /predict"
    }


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/ocean-proximity-options")
def get_ocean_proximity_options():
    """Trả về danh sách các giá trị hợp lệ cho ocean_proximity."""
    return {"options": OCEAN_PROXIMITY_OPTIONS}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: HouseFeatures):
    """
    Dự đoán giá nhà dựa trên các đặc trưng đầu vào.
    - total_bedrooms có thể để trống (None), pipeline sẽ tự impute.
    - ocean_proximity phải là một trong: <1H OCEAN, INLAND, ISLAND, NEAR BAY, NEAR OCEAN
    """
    # Validate ocean_proximity
    if data.ocean_proximity not in OCEAN_PROXIMITY_OPTIONS:
        raise HTTPException(
            status_code=422,
            detail=f"ocean_proximity không hợp lệ. Chọn một trong: {OCEAN_PROXIMITY_OPTIONS}"
        )

    # Tạo DataFrame đúng thứ tự cột như lúc train
    input_df = pd.DataFrame([{
        "longitude": data.longitude,
        "latitude": data.latitude,
        "housing_median_age": data.housing_median_age,
        "total_rooms": data.total_rooms,
        "total_bedrooms": data.total_bedrooms if data.total_bedrooms is not None else np.nan,
        "population": data.population,
        "households": data.households,
        "median_income": data.median_income,
        "ocean_proximity": data.ocean_proximity,
    }])

    try:
        prediction = float(model.predict(input_df)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi khi predict: {str(e)}")

    return PredictionResponse(
        predicted_price=round(prediction, 2),
        predicted_price_formatted=f"${prediction:,.0f}",
        input_summary=data.model_dump()
    )


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
# Chạy bằng lệnh:  uvicorn app:app --reload
# Hoặc chạy trực tiếp file này:
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
