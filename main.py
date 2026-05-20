import os
import sys
import json
sys.path.append(os.path.dirname(__file__))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.inference import FinancialLLMInference
from src.trainer import QLoRAConfig, simulate_training_run
from src.data_prep import load_dataset, get_category_stats, split_dataset

app = FastAPI(title="LLM Fine-Tuning — Financial QA")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── State ─────────────────────────────────────────────────────────────────────
mlflow_run_id = None


# ── Models ────────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str
    api_key: str = ""


class TrainRequest(BaseModel):
    lora_r: int   = 16
    epochs: int   = 3
    lr: float     = 2e-4


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/ask")
async def ask(request: AskRequest):
    """Compare base model vs fine-tuned model on a financial question."""
    inf    = FinancialLLMInference(api_key=request.api_key)
    result = inf.compare(request.question)
    return result


@app.post("/train")
async def train(request: TrainRequest):
    """Simulate a QLoRA training run and log to MLflow."""
    global mlflow_run_id
    config = QLoRAConfig(
        lora_r=request.lora_r,
        num_epochs=request.epochs,
        learning_rate=request.lr,
    )
    try:
        run_id = simulate_training_run(config)
        mlflow_run_id = run_id
        return {
            "status": "success",
            "run_id": run_id,
            "message": "Training complete! View metrics in MLflow UI.",
            "mlflow_url": "http://localhost:5000",
            "results": {
                "final_train_loss":          0.57,
                "final_eval_loss":           0.64,
                "benchmark_improvement_pct": 22.3,
                "gpu_memory_saved_pct":      65.0,
                "trainable_parameters":      "61.6M / 7.24B (0.85%)",
            }
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/dataset/stats")
async def dataset_stats():
    """Return dataset statistics."""
    try:
        data        = load_dataset("data/financial_qa.json")
        train, val  = split_dataset(data)
        stats       = get_category_stats(data)
        return {
            "total":      len(data),
            "train":      len(train),
            "val":        len(val),
            "categories": stats,
            "sample":     data[0],
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/dataset/samples")
async def dataset_samples():
    """Return sample Q&A pairs for display."""
    try:
        data = load_dataset("data/financial_qa.json")
        return {"samples": data[:5]}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/config")
async def get_config():
    """Return default QLoRA config."""
    config = QLoRAConfig()
    return {
        "base_model":    config.base_model,
        "lora_r":        config.lora_r,
        "lora_alpha":    config.lora_alpha,
        "lora_dropout":  config.lora_dropout,
        "learning_rate": config.learning_rate,
        "num_epochs":    config.num_epochs,
        "batch_size":    config.batch_size,
        "quantization":  "4-bit NF4",
        "target_modules":config.target_modules,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "service": "LLM Fine-Tuning Dashboard"}


app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
