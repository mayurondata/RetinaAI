"""Local research API. Run from the RetinaAI repository root."""
from functools import lru_cache
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

LIMIT = 15 * 1024 * 1024
app = FastAPI(title="RetinaAI research API", version="1.0.0",
              description="Local OD/OC segmentation measurements for authorized, "
                          "de-identified research images only. No diagnostic classification.")
gate = Lock()


def registry():
    from retinaai import model_loader
    return model_loader


def decode(data):
    from retinaai.quality_checks import decode_image
    return decode_image(data)


@lru_cache(maxsize=2)
def analyzer(name):
    return registry().create_analyzer(model_name=name, device="cpu")


Ratio = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Measurement(BaseModel):
    model: str
    status: Literal["success", "needs_review"]
    vertical_cdr: Ratio | None
    horizontal_cdr: Ratio | None
    area_ratio: Ratio | None
    processing_time_ms: float = Field(ge=0, allow_inf_nan=False)
    warnings: list[str]
    research_only: Literal[True] = True


@app.middleware("http")
async def no_store(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
def health():
    """Process liveness only. Use /models to discover checkpoints."""
    return {"status": "ok", "research_only": True}


@app.get("/models")
def models():
    """Local file availability. Integrity is checked when a model is loaded."""
    loader = registry()
    available = loader.get_available_models()
    return {"default": loader.DEFAULT_MODEL,
            "models": [{"name": name, "available": name in available,
                        "parameters": entry["parameters"]}
                       for name, entry in loader.MODEL_REGISTRY.items()]}


def run(file, names, authorized):
    if not authorized:
        raise HTTPException(403, "Confirm authorization for de-identified research use.")
    loader = registry()
    if len(set(names)) != len(names) or any(n not in loader.MODEL_REGISTRY for n in names):
        raise HTTPException(422, "Use distinct model names from /models.")
    if not set(names).issubset(loader.get_available_models()):
        raise HTTPException(503, "Selected checkpoint unavailable. Check /models.")
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "Select a JPEG or PNG image.")
    data = file.file.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise HTTPException(413, "File exceeds 15 MiB.")
    if not data:
        raise HTTPException(422, "Empty upload.")
    with gate:
        try:
            image = decode(data)
        except ValueError:
            raise HTTPException(422, "Image did not pass RetinaAI input checks.") from None
        rows = []
        for name in names:
            try:
                engine = analyzer(name)
            except Exception:
                raise HTTPException(503, "Model loading failed. Verify the frozen checkpoint.") from None
            try:
                result = engine.predict(image.copy())
                if result["model"] != name:
                    raise ValueError("Wrong model")
                ok = result["status"] == "success"
                ratios = {key: result[key] if ok else None for key in
                          ("vertical_cdr", "horizontal_cdr", "area_ratio")}
                if ok and None in ratios.values():
                    raise ValueError("Missing measurement")
                rows.append(Measurement(model=name, status=result["status"],
                                        warnings=result["warnings"],
                                        processing_time_ms=result["processing_time_ms"], **ratios))
            except Exception:
                raise HTTPException(500, "Inference failed. Check the input and local setup.") from None
        return rows


@app.post("/predict", response_model=Measurement)
def predict(file: Annotated[UploadFile, File()],
            authorized: Annotated[bool, Form()],
            model: Annotated[str, Form()] = "MobileNetV2 U-Net"):
    """Return one model's measurements. Use an exact name from /models."""
    return run(file, [model], authorized)[0]


@app.post("/compare", response_model=list[Measurement])
def compare(file: Annotated[UploadFile, File()],
            authorized: Annotated[bool, Form()],
            models: Annotated[list[str], Form()]):
    """Send 2 to 4 distinct names as repeated models fields. Returns results in request order."""
    if not 2 <= len(models) <= 4:
        raise HTTPException(422, "Choose two to four models.")
    return run(file, models, authorized)
