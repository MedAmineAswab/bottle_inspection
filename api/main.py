
from fastapi import FastAPI, File, UploadFile, HTTPException

from api.image_utils import process_image, ImageValidationError
from api.predictor import predict
from api.schemas import PredictionResponse


app = FastAPI(
    title="Bottle Inspection API",
    description="API de detection des defauts sur les bouteilles",
    version="1.0.0"
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Bottle Inspection API is running"
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(image: UploadFile = File(...)):

    try:
        image_bytes = await image.read()

        processed_image, _, _ = process_image(image_bytes)

        result = predict(processed_image)

        return PredictionResponse(**result)

    except ImageValidationError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Une erreur interne est survenue pendant la prediction."
        )
