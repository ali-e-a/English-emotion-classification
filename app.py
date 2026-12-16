from pathlib import Path
from typing import Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

AVAILABLE_MODELS: Dict[str, Path] = {
    "albert_base": MODELS_DIR / "albert_base",
    "roberta_base": MODELS_DIR / "roberta_base",
    "distilbert": MODELS_DIR / "distilbert",
    "bert_base": MODELS_DIR / "bert_base",
    "deberta_v3_small": MODELS_DIR / "deberta_v3_small",
}

ID2LABEL = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
MAX_LEN = 128

app = FastAPI(
    title="English Emotion Classification API",
    description="FastAPI service for 6-class English emotion classification.",
    version="1.0.0",
)

_state = {
    "model_name": None,
    "model": None,
    "tokenizer": None,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Input English text")


class TopEmotion(BaseModel):
    label: str
    score: float


class PredictResponse(BaseModel):
    model: str
    label: str
    confidence: float
    top_3: List[TopEmotion]
    probabilities: Dict[str, float]


class SelectModelRequest(BaseModel):
    model_name: str = Field(..., description="One of: albert_base, roberta_base, distilbert, bert_base, deberta_v3_small")


def load_model_by_name(model_name: str) -> None:
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(AVAILABLE_MODELS.keys())}")
    model_dir = AVAILABLE_MODELS[model_name]
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(_state["device"])
    model.eval()

    _state["model_name"] = model_name
    _state["model"] = model
    _state["tokenizer"] = tokenizer


@app.on_event("startup")
def startup_event():
    # Default to ALBERT-base-v2 (best Macro F1 + smallest footprint), fallback to first available
    for candidate in ["albert_base", "roberta_base", "distilbert", "bert_base", "deberta_v3_small"]:
        if AVAILABLE_MODELS[candidate].exists():
            try:
                load_model_by_name(candidate)
                return
            except Exception:
                continue


@app.get("/health")
def health():
    return {
        "status": "ok",
        "loaded_model": _state["model_name"],
        "device": str(_state["device"]),
        "available_models": [k for k, p in AVAILABLE_MODELS.items() if p.exists()],
    }


@app.post("/select_model")
def select_model(req: SelectModelRequest):
    try:
        load_model_by_name(req.model_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")
    return {"status": "switched", "loaded_model": _state["model_name"]}


@app.post("/predict", response_model=PredictResponse)
@torch.no_grad()
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Input text must not be empty or whitespace-only.")
    if _state["model"] is None or _state["tokenizer"] is None:
        raise HTTPException(status_code=503, detail="No model is currently loaded.")

    enc = _state["tokenizer"](
        text,
        max_length=MAX_LEN,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(_state["device"])

    logits = _state["model"](**enc).logits
    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

    prob_map = {ID2LABEL[i]: round(float(probs[i]), 4) for i in range(len(probs))}
    sorted_items = sorted(prob_map.items(), key=lambda x: x[1], reverse=True)
    top_label, top_conf = sorted_items[0]

    return PredictResponse(
        model=_state["model_name"],
        label=top_label,
        confidence=top_conf,
        top_3=[TopEmotion(label=k, score=v) for k, v in sorted_items[:3]],
        probabilities=prob_map,
    )
