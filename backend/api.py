import json
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from backend.predictor import get_predictor
from backend.history import (
    init_db, save_prediction, get_predictions,
    get_prediction_count, update_feedback
)
from backend.file_scanner import scan_file, MAX_FILE_SIZE
from backend.gan.service import (
    generate_samples,
    generate_samples_csv,
    get_gan_metadata,
    generate_feature_matrix_for_classification
)

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="MalCL API",
    description="Malware Classification and Continual Learning Research API",
    version="1.0.0"
)

frontend_urls = os.getenv("FRONTEND_URL", "")

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

allowed_origins.extend(
    url.strip().rstrip("/")
    for url in frontend_urls.split(",")
    if url.strip()
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionRequest(BaseModel):
    features: list[float] = Field(..., min_length=2381, max_length=2381)

class HistoryFeedbackRequest(BaseModel):
    feedback_label: str = Field(..., min_length=1, max_length=32)
    notes: str | None = Field(default=None, max_length=2000)


class GANGenerationRequest(BaseModel):
    class_id: int = Field(..., ge=0, le=56)
    count: int = Field(default=5, ge=1, le=500)
    seed: int | None = Field(default=None, ge=0, le=2147483647)

@app.get("/")
def root():
    return {"project": "MalCL", "message": "MalCL API is running", "docs": "/docs"}

@app.get("/api/health")
def health():
    return {"status": "online", "project": "MalCL", "api_version": "1.0.0"}

@app.get("/api/metadata")
def metadata():
    with open(ROOT / "data/metadata/family_mapping.json") as f:
        mapping = json.load(f)

    return {
        "project": "MalCL",
        "family_classes": len(mapping),
        "binary_classes": 2,
        "feature_dimensions": 2381,
        "families": [
            {"class_id": int(class_id), "family": family}
            for family, class_id in mapping.items()
        ]
    }

@app.post("/api/predict/family")
def predict_family(request: PredictionRequest):
    try:
        result = get_predictor().predict_family(
            np.asarray(request.features, dtype=np.float32)
        )
        save_prediction(
            model_type="family",
            prediction=result[0],
            source="feature_input",
            model_version="cnn_best.pth"
        )
        return {"model": "Family CNN", "prediction": result[0]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/api/predict/binary")
def predict_binary(request: PredictionRequest):
    try:
        result = get_predictor().predict_binary(
            np.asarray(request.features, dtype=np.float32)
        )
        save_prediction(
            model_type="binary",
            prediction=result[0],
            source="feature_input",
            model_version="binary_cnn_best.pth"
        )
        return {
            "model": "Binary CNN",
            "prediction": result[0],
            "class_semantics": "Class labels not yet verified"
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/samples/summary")
def samples_summary():
    data_dir = ROOT / "data" / "processed"

    try:
        family_x = np.load(data_dir / "X_test.npy", mmap_mode="r")
        binary_x = np.load(data_dir / "X_binary_test.npy", mmap_mode="r")

        return {
            "family_test_samples": int(family_x.shape[0]),
            "binary_test_samples": int(binary_x.shape[0]),
            "feature_dimensions": int(family_x.shape[1])
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/predict/sample/{index}")
def predict_dataset_sample(index: int, model: str = "family"):
    data_dir = ROOT / "data" / "processed"

    try:
        if model == "family":
            x = np.load(data_dir / "X_test.npy", mmap_mode="r")
            y = np.load(data_dir / "y_test.npy", mmap_mode="r")
        elif model == "binary":
            x = np.load(data_dir / "X_binary_test.npy", mmap_mode="r")
            y = np.load(data_dir / "y_binary_test.npy", mmap_mode="r")
        else:
            raise HTTPException(
                status_code=400,
                detail="Model must be family or binary"
            )

        if index < 0 or index >= len(x):
            raise HTTPException(
                status_code=404,
                detail="Sample index is outside the dataset"
            )

        features = np.asarray(x[index], dtype=np.float32)
        predictor = get_predictor()

        if model == "family":
            prediction = predictor.predict_family(features)[0]
            model_version = "cnn_best.pth"
        else:
            prediction = predictor.predict_binary(features)[0]
            model_version = "binary_cnn_best.pth"

        save_prediction(
            model_type=model,
            prediction=prediction,
            source="test_dataset",
            sample_index=index,
            true_label=int(y[index]),
            model_version=model_version
        )

        return {
            "sample_index": index,
            "model": model,
            "prediction": prediction,
            "true_label": int(y[index])
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))



@app.get("/api/performance")
def model_performance():
    data_dir = ROOT / "data" / "processed"
    checkpoint_dir = ROOT / "models" / "checkpoints"

    try:
        with open(ROOT / "data" / "metadata" / "family_mapping.json") as f:
            family_mapping = json.load(f)

        def evaluate(model_name, prediction_file, label_file, class_names):
            y_true = np.load(data_dir / label_file)
            y_pred = np.load(checkpoint_dir / prediction_file)

            if y_pred.ndim == 2:
                y_pred = np.argmax(y_pred, axis=1)

            if len(y_true) != len(y_pred):
                raise ValueError(
                    f"{model_name}: prediction and label counts differ"
                )

            labels = list(range(len(class_names)))

            precision, recall, f1, support = (
                precision_recall_fscore_support(
                    y_true,
                    y_pred,
                    labels=labels,
                    average=None,
                    zero_division=0
                )
            )

            matrix = confusion_matrix(
                y_true, y_pred, labels=labels
            )

            saved_matrix = np.load(
                checkpoint_dir / (
                    "cnn_confusion_matrix.npy"
                    if model_name == "family"
                    else "binary_confusion_matrix.npy"
                )
            )

            return {
                "model": model_name,
                "test_samples": int(len(y_true)),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "macro_precision": float(np.mean(precision)),
                "macro_recall": float(np.mean(recall)),
                "macro_f1": float(np.mean(f1)),
                "confusion_matrix": matrix.tolist(),
                "saved_matrix_matches": bool(
                    np.array_equal(matrix, saved_matrix)
                ),
                "classes": [
                    {
                        "class_id": int(i),
                        "name": str(class_names[i]),
                        "precision": float(precision[i]),
                        "recall": float(recall[i]),
                        "f1": float(f1[i]),
                        "support": int(support[i])
                    }
                    for i in labels
                ]
            }

        family_names = [
            name for name, class_id in sorted(
                family_mapping.items(), key=lambda item: item[1]
            )
        ]

        family = evaluate(
            "family", "cnn_predictions.npy", "y_test.npy",
            family_names
        )

        binary = evaluate(
            "binary", "binary_predictions.npy", "y_binary_test.npy",
            ["Class 0", "Class 1"]
        )

        return {
            "project": "MalCL",
            "evaluation_source": "Saved held-out test predictions",
            "family": family,
            "binary": binary,
            "binary_class_semantics": "Unverified; class IDs only"
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/gan/metadata")
def gan_metadata():
    try:
        return get_gan_metadata()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/gan/generate")
def gan_generate(request: GANGenerationRequest):
    try:
        return generate_samples(
            class_id=request.class_id,
            count=request.count,
            seed=request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))




@app.post("/api/gan/classify")
def gan_classify_generated_samples(request: GANGenerationRequest):
    try:
        features, requested_family = generate_feature_matrix_for_classification(
            class_id=request.class_id,
            count=request.count,
            seed=request.seed
        )

        predictions = get_predictor().predict_family(features)
        records = []

        for index, prediction in enumerate(predictions):
            record_id = save_prediction(
                model_type="family",
                prediction=prediction,
                source="generative_replay",
                sample_index=index,
                model_version="GAN_v2 + cnn_best.pth"
            )

            records.append({
                "prediction_id": record_id,
                "sample_index": index,
                "predicted_class_id": prediction["class_id"],
                "predicted_family": prediction["family"],
                "confidence": prediction["confidence"]
            })

        return {
            "status": "success",
            "source": "generative_replay",
            "requested_family": requested_family,
            "generated_samples": len(records),
            "classified_samples": len(records),
            "predictions": records,
            "research_note": (
                "Exploratory predictions on synthetic GAN samples. "
                "These results do not establish synthetic-data realism."
            )
        }

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/api/gan/export")
def gan_export(request: GANGenerationRequest):
    try:
        rows, family = generate_samples_csv(
            class_id=request.class_id,
            count=request.count,
            seed=request.seed
        )

        filename = f"malcl_{family}_{request.count}_samples.csv"

        return StreamingResponse(
            rows,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"'
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/scan/file")
async def scan_uploaded_file(file: UploadFile = File(...)):
    try:
        content = await file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the 25 MB upload limit."
            )

        return scan_file(file.filename or "uploaded_file", content)

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail="File analysis failed.")
    finally:
        await file.close()



@app.get("/api/history")
def prediction_history(
    limit: int = 50,
    offset: int = 0,
    model_type: str | None = None
):
    if limit < 1 or limit > 200 or offset < 0:
        raise HTTPException(status_code=400, detail="Invalid pagination values")
    if model_type not in (None, "family", "binary"):
        raise HTTPException(status_code=400, detail="Invalid model_type")

    init_db()
    return {
        "total": get_prediction_count(),
        "items": get_predictions(limit, offset, model_type)
    }


@app.post("/api/history/{prediction_id}/feedback")
def prediction_feedback(
    prediction_id: int,
    request: HistoryFeedbackRequest
):
    if prediction_id < 1:
        raise HTTPException(status_code=400, detail="Invalid prediction ID")

    updated = update_feedback(
        prediction_id,
        request.feedback_label.strip(),
        request.notes
    )

    if not updated:
        raise HTTPException(status_code=404, detail="Prediction record not found")

    return {"success": True, "prediction_id": prediction_id}
