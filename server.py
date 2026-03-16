# server.py
import asyncio
import io
import struct
import threading
from pathlib import Path
import torch
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from image_nca.model import NCA
from image_nca.trainer import Trainer, TrainerConfig, TOTAL_STEPS
from image_nca.utils import make_seed, GRID, CHANNEL_N

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# --- Global training state ---
_trainer: Trainer | None = None
_train_thread: threading.Thread | None = None
_train_lock = threading.Lock()

# --- Global interactive NCA state ---
_nca_model: NCA | None = None
_nca_state: torch.Tensor | None = None
_nca_lock = threading.Lock()


@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(Path("static/index.html").read_text())


@app.get("/train/status")
async def train_status():
    with _train_lock:
        if _trainer is None:
            return {"step": 0, "total_steps": TOTAL_STEPS, "loss": None, "running": False}
        return {
            "step": len(_trainer.loss_history),
            "total_steps": _trainer.cfg.steps,
            "loss": _trainer.loss_history[-1] if _trainer.loss_history else None,
            "running": _train_thread is not None and _train_thread.is_alive(),
        }


@app.get("/checkpoints")
async def list_checkpoints():
    ckpt_dir = Path("checkpoints")
    if not ckpt_dir.exists():
        return []
    return sorted([p.name for p in ckpt_dir.glob("*.pt")])


@app.post("/train")
async def start_training(
    experiment: int = Form(1),
    rotate: bool = Form(False),
    steps: int = Form(TOTAL_STEPS),
    image: UploadFile | None = File(None),
):
    global _trainer, _train_thread
    if image is not None:
        img = Image.open(io.BytesIO(await image.read()))
    else:
        img = Image.open("targets/lizard.png")

    cfg = TrainerConfig(image=img, experiment=experiment, rotate=rotate, steps=steps)

    with _train_lock:
        if _train_thread is not None and _train_thread.is_alive():
            _trainer.stop()
            _train_thread.join(timeout=2)
        _trainer = Trainer(cfg)

    def _run():
        _trainer.train()

    _train_thread = threading.Thread(target=_run, daemon=True)
    _train_thread.start()
    return {"status": "started"}


@app.post("/model/load")
async def load_model(checkpoint: str = Form(...)):
    global _nca_model, _nca_state
    path = Path("checkpoints") / checkpoint
    model = NCA()
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    with _nca_lock:
        _nca_model = model
        _nca_state = make_seed(1)
    return {"status": "loaded", "checkpoint": checkpoint}


def _state_to_rgba_bytes(state: torch.Tensor) -> bytes:
    """Convert [1, 16, H, W] state to raw RGBA bytes."""
    rgba = state[0, :4].detach().clamp(0, 1).permute(1, 2, 0).numpy()
    rgba = (rgba * 255).astype(np.uint8)
    return rgba.tobytes()


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global _nca_model, _nca_state
    await ws.accept()
    fps = 10
    try:
        while True:
            # non-blocking: check for incoming messages
            try:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=0.001)
                with _nca_lock:
                    if msg["type"] == "reset":
                        _nca_state = make_seed(1)
                    elif msg["type"] == "damage" and _nca_state is not None:
                        x, y, r = msg["x"], msg["y"], msg.get("radius", 5)
                        ys, xs = torch.meshgrid(
                            torch.arange(GRID), torch.arange(GRID), indexing="ij"
                        )
                        mask = ((xs - x) ** 2 + (ys - y) ** 2) < r ** 2
                        _nca_state[0, :, mask] = 0.0
                    elif msg["type"] == "pause":
                        fps = 0
                    elif msg["type"] == "resume":
                        fps = 10
                    elif msg["type"] == "speed":
                        fps = msg.get("fps", 10)
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass

            with _nca_lock:
                if _nca_model is not None and _nca_state is not None and fps > 0:
                    with torch.no_grad():
                        _nca_state = _nca_model(_nca_state)
                    frame = _state_to_rgba_bytes(_nca_state)
                    await ws.send_bytes(frame)

            await asyncio.sleep(1.0 / fps if fps > 0 else 0.1)

    except WebSocketDisconnect:
        pass
