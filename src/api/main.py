from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI, Request
from src.core.config import load_config, ConfigParseError, ConfigValidationError
from src.core.processes.builders import build_model
from pathlib import Path
from src.api.config import settings
from src.api.routers import patients, inference

CONFIG_PATH = Path(settings.config_path)
WEIGHTS_PATH = Path(settings.weights_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        cfg = load_config(CONFIG_PATH)
        print("Config loaded successfully")
    except ConfigParseError as e:
        print("Parse error:", e)
        raise
    except ConfigValidationError as e:
        print("Validation error:", e)
        raise

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(model_config=cfg.model, activation_config=cfg.activations)
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
        model = model.to(device)
        model.eval()
        app.state.model = model
        app.state.device = device
        app.state.cfg = cfg.test_transforms  # transformy dla inferencji
    except Exception as e:
        print("Startup error:", e)
        raise

    yield


app = FastAPI(
    title="Brain MRI Segmentation API",
    description="U-Net semantic segmentation demo",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(patients.router)
app.include_router(inference.router)


@app.get("/health")
def health_check(request: Request):
    return {
        "status": "ok",
        "device": request.app.state.device.type,
        "model_loaded": request.app.state.model is not None,
    }
