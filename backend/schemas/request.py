from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

MAX_URL_LEN = 2048


def _clean(v: str) -> str:
    v = (v or "").strip()
    if not v:
        raise ValueError("URL must not be empty")
    if len(v) > MAX_URL_LEN:
        raise ValueError(f"URL longer than {MAX_URL_LEN} characters")
    if any(ord(c) < 32 for c in v):
        raise ValueError("URL contains control characters")
    return v


class PredictRequest(BaseModel):
    url: str = Field(..., examples=["https://www.wikipedia.org"])
    explain: bool = True

    @field_validator("url")
    @classmethod
    def _v(cls, v):
        return _clean(v)


class BatchRequest(BaseModel):
    urls: List[str] = Field(..., min_length=1, max_length=500)

    @field_validator("urls")
    @classmethod
    def _v(cls, v):
        return [_clean(u) for u in v]


class Factor(BaseModel):
    feature: str
    label: str
    value: float
    shap: float
    direction: str


class Explanation(BaseModel):
    base_value: float
    factors: List[Factor]


class ModelScores(BaseModel):
    cnn: float
    lightgbm: float
    agree: bool


class PredictResponse(BaseModel):
    url: str
    normalized_url: str
    verdict: str                 # "malicious" | "legitimate"
    probability: float           # P(malicious) from the verdict model (LightGBM)
    risk_level: str              # low | uncertain | high
    models: ModelScores
    features: dict
    explanation: Optional[Explanation] = None
    notes: List[str] = []


class BatchItem(BaseModel):
    url: str
    verdict: str
    probability: float
    cnn_probability: float
    risk_level: str


class BatchResponse(BaseModel):
    count: int
    malicious: int
    results: List[BatchItem]
