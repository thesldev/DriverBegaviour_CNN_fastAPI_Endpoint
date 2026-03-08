from io import BytesIO
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from app.predictor import predictor
from app.utils import normalize_output_label


app = FastAPI(
    title="Driver Behavior Classification API",
    description="FastAPI service for classifying driver behavior from uploaded images.",
    version="2.0.0",
)


@app.get("/")
def root():
    return {
        "message": "Driver Behavior Classification API is running.",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": True,
        "classes": predictor.class_names,
    }


@app.post("/predict")
async def predict_single(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))

        result = predictor.predict(image)
        result["predicted_class"] = normalize_output_label(result["predicted_class"])
        result["filename"] = file.filename

        normalized_predictions = {
            normalize_output_label(k): v for k, v in result["all_predictions"].items()
        }
        result["all_predictions"] = normalized_predictions

        return JSONResponse(content=result)

    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}") from exc


@app.post("/predict-batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    if len(files) != 12:
        raise HTTPException(status_code=400, detail="Exactly 12 images are required.")

    results = []

    for file in files:
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail=f"File '{file.filename}' is not a valid image."
            )

        try:
            contents = await file.read()
            image = Image.open(BytesIO(contents))

            result = predictor.predict(image)
            result["predicted_class"] = normalize_output_label(result["predicted_class"])
            result["filename"] = file.filename

            normalized_predictions = {
                normalize_output_label(k): v for k, v in result["all_predictions"].items()
            }
            result["all_predictions"] = normalized_predictions

            results.append(result)

        except UnidentifiedImageError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image file: {file.filename}"
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Prediction failed for {file.filename}: {str(exc)}"
            ) from exc

    return JSONResponse(content={
        "total_images": len(results),
        "results": results
    })