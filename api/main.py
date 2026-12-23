
from fastapi import FastAPI, File, UploadFile, HTTPException
from api.image_utils import ImageValidationError
from api.predictor import predict, predict_test
from api.schemas import PredictionResponse

import logging

logger = logging.getLogger(__name__)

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
        # Lire le contenu de l'image
        image_bytes = await image.read()

        # Envoyer les bytes au modèle PatchCore
        result = predict(image_bytes)

        return PredictionResponse(**result)

    except ImageValidationError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(image: UploadFile = File(...)):
    try:
        # Lire le contenu de l'image
        image_bytes = await image.read()

        # Envoyer les bytes au modèle PatchCore
        result = predict(image_bytes)

        return PredictionResponse(**result)

    except ImageValidationError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.post("/predict", response_model=PredictionResponse)
async def predict_endpoint(image: UploadFile = File(...)):
    try:
        # Lire le contenu de l'image
        image_bytes = await image.read()

        # Envoyer les bytes au modèle PatchCore
        result = predict(image_bytes)

        return PredictionResponse(**result)

    except ImageValidationError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

@app.post("/predict_test", response_model=PredictionResponse)
async def predict_endpoint(image: UploadFile = File(...)):
    try:
        # Lire le contenu de l'image
        image_bytes = await image.read()

        # Envoyer les bytes au modèle PatchCore
        result = predict_test(image_bytes)

        return PredictionResponse(**result)

    except ValueError as error:
        if str(error).startswith("Fichier invalide"):
            raise HTTPException(
                status_code=400,
                detail="Image invalide ou format non supporté"
            ) from error

        logger.exception("Erreur interne")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne du serveur"
        ) from error

    except Exception as error:
        logger.exception("Erreur interne")
        raise HTTPException(
            status_code=500,
            detail="Erreur interne du serveur"
        ) from error