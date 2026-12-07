from fastapi import APIRouter, HTTPException, Response

from backend.schemas.request import BatchRequest, BatchResponse, PredictRequest, PredictResponse
from backend.services.batch_service import dedupe_keep_order, to_csv
from backend.services.prediction_service import get_service

router = APIRouter(prefix="/api", tags=["prediction"])


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        return get_service().predict(req.url, explain=req.explain)
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"prediction failed: {e}")


@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    return get_service().predict_batch(dedupe_keep_order(req.urls))


@router.post("/predict/batch.csv")
def predict_batch_csv(req: BatchRequest):
    out = get_service().predict_batch(dedupe_keep_order(req.urls))
    return Response(to_csv(out["results"]), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=phishguard_results.csv"})
