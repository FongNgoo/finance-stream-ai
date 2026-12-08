"""AI service: chấm điểm bất thường cho hóa đơn bằng Isolation Forest.

Demo: model được train lúc khởi động trên dữ liệu "bình thường" giả lập,
cùng phân phối với bộ sinh dữ liệu trong backend Go.
Sau này: thay bằng model train trên dữ liệu thật, hoặc gọi LLM/AI API ở đây.
"""
import math

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.ensemble import IsolationForest

app = FastAPI(title="finance-stream ai-service")


class Invoice(BaseModel):
    lines: int
    quantity: int
    unit_price: float
    total: float


def features(lines, quantity, unit_price, total):
    return [lines, math.log1p(quantity), math.log1p(unit_price), math.log1p(total)]


def train():
    # Dữ liệu train có "đuôi" (lognormal/poisson) như dữ liệu thật, để model
    # phân biệt được giá trị cực đoan với giá trị chỉ nằm ở rìa vùng bình thường.
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(8000):
        lines = int(rng.integers(1, 9))
        quantity = lines + int(rng.poisson(8))
        unit_price = float(np.clip(rng.lognormal(2.2, 0.55), 0.5, None))
        rows.append(features(lines, quantity, unit_price, quantity * unit_price))
    X = np.array(rows)
    model = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    model.fit(X)
    # Hiệu chỉnh: ngưỡng = phân vị 99.5 của dữ liệu bình thường
    threshold = float(np.percentile(-model.score_samples(X), 99.5))
    return model, threshold


MODEL, THRESHOLD = train()


def to_score(raw: float) -> float:
    # Đúng ngưỡng -> ~0.6 (bằng ngưỡng cảnh báo của backend)
    return 1 / (1 + math.exp(-((raw - THRESHOLD) * 40 + 0.4)))


@app.get("/health")
def health():
    return {"status": "ok", "model": "isolation_forest"}


@app.post("/score")
def score(inv: Invoice):
    x = np.array([features(inv.lines, inv.quantity, inv.unit_price, inv.total)])
    raw = float(-MODEL.score_samples(x)[0])
    return {"score": round(to_score(raw), 4)}
