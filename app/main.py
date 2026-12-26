from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import onnxruntime as ort
import joblib
import time
from typing import List

app = FastAPI(title="TCN Anomaly Detection API", version="1.0")

# Загрузка модели и scaler при старте
ort_session = ort.InferenceSession("tcn_anomaly_v2.onnx", providers=["CPUExecutionProvider"])
scaler = joblib.load("scaler.pkl")

class WindowInput(BaseModel):
    values: List[float] = Field(..., min_items=24, max_items=24,
                                description="24 почасовых значения потребления, кВт")

class PredictionOutput(BaseModel):
    prediction: int
    label: str
    probability_anomaly: float
    latency_ms: float
    model_version: str

@app.get("/health")
def health():
    return {"status": "ok", "model": "tcn_anomaly.onnx"}

@app.post("/predict", response_model=PredictionOutput)
def predict(inp: WindowInput):
    if len(inp.values) != 24:
        raise HTTPException(status_code=422, detail="Окно должно содержать ровно 24 значения")
    x = np.array(inp.values, dtype=np.float32).reshape(1, 24, 1)  # под ONNX: (batch, 24, 1)? см. ниже
    # ВНИМАНИЕ: в ONNX вход имеет форму (batch_size, 1, 24). Проверьте по модели!
    x = x.reshape(1, 1, 24)
    x_scaled = scaler.transform(x.reshape(-1, 1)).reshape(1, 1, 24).astype(np.float32)

    start = time.perf_counter()
    ort_inputs = {ort_session.get_inputs()[0].name: x_scaled}
    ort_out = ort_session.run(None, ort_inputs)[0]
    latency = (time.perf_counter() - start) * 1000

    probs = ort_out[0]  # [p_norm, p_anom]
    pred = int(np.argmax(probs))
    label = "Аномалия" if pred == 1 else "Норма"
    return PredictionOutput(
        prediction=pred,
        label=label,
        probability_anomaly=float(probs[1]),
        latency_ms=round(latency, 2),
        model_version="tcn_anomaly_v2.onnx (opset 17)"
    )