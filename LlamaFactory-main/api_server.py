import json, os, re, shutil, signal, subprocess, threading
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DS_FILE = DATA_DIR / "dataset_master.jsonl"
INFO_FILE = DATA_DIR / "dataset_info.json"
LOG_FILE = BASE_DIR / "train_live.log"
CFG_FILE = BASE_DIR / "train_run.yaml"
SAVES_DIR = BASE_DIR / "saves"
API_TOKEN = os.environ.get("STUDIO_API_TOKEN", "").strip()

app = FastAPI(title="LLaMA Studio API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

lock = threading.Lock()
proc = None
last_output = "my_14b_lora"


def check_auth(x_api_key: Optional[str]):
    if API_TOKEN and (x_api_key or "").strip() != API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid API Key")


def ensure_registered():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DS_FILE.exists():
        DS_FILE.write_text("", encoding="utf-8")
    info = json.loads(INFO_FILE.read_text(encoding="utf-8")) if INFO_FILE.exists() else {}
    info["my_master_40"] = {
        "file_name": "dataset_master.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }
    INFO_FILE.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def read_rows():
    if not DS_FILE.exists():
        return []
    rows = []
    for ln in DS_FILE.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            msgs = obj.get("messages", [])
            if len(msgs) >= 2:
                rows.append(obj)
        except Exception:
            continue
    return rows


def write_rows(rows):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DS_FILE.exists():
        shutil.copy(DS_FILE, DATA_DIR / "dataset_master.bak")
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    DS_FILE.write_text((content + "\n") if content else "", encoding="utf-8")
    ensure_registered()


def get_gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {"name": first[0].strip(), "used_mib": int(first[1]), "total_mib": int(first[2])}
    except Exception:
        return {"name": "No GPU detected", "used_mib": 0, "total_mib": 0}


class ExampleIn(BaseModel):
    user: str = Field(min_length=1)
    assistant: str = Field(min_length=1)


class TrainReq(BaseModel):
    model_name: str = "Qwen/Qwen2.5-Coder-14B-Instruct"
    template: str = "qwen"
    quantization_bit: int = 4
    compute_type: str = "fp16"
    epochs: float = 3.0
    cutoff_len: int = 512
    batch_size: int = 1
    grad_accum: int = 4
    learning_rate: float = 1e-4
    lora_rank: int = 16
    output_name: str = "my_14b_lora"


@app.get("/api/health")
def health(x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    running = proc is not None and proc.poll() is None
    return {
        "ok": True,
        "running": running,
        "dataset_count": len(read_rows()),
        "last_output": last_output,
        "gpu": get_gpu_info(),
    }


@app.get("/api/dataset")
def list_dataset(x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    rows = read_rows()
    items = [
        {"id": i, "user": r["messages"][0]["content"], "assistant": r["messages"][1]["content"]}
        for i, r in enumerate(rows)
    ]
    return {"count": len(items), "items": items}


@app.post("/api/dataset/add")
def add_example(item: ExampleIn, x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    with lock:
        rows = read_rows()
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": item.user.strip()},
                    {"role": "assistant", "content": item.assistant.strip()},
                ]
            }
        )
        write_rows(rows)
        return {"ok": True, "count": len(rows)}


@app.delete("/api/dataset/{idx}")
def delete_example(idx: int, x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    with lock:
        rows = read_rows()
        if idx < 0 or idx >= len(rows):
            raise HTTPException(status_code=404, detail="Index not found")
        rows.pop(idx)
        write_rows(rows)
        return {"ok": True, "count": len(rows)}


@app.post("/api/train/start")
def start_train(req: TrainReq, x_api_key: Optional[str] = Header(default=None)):
    global proc, last_output
    check_auth(x_api_key)
    with lock:
        if proc is not None and proc.poll() is None:
            raise HTTPException(status_code=409, detail="Training already running")
        if not read_rows():
            raise HTTPException(status_code=400, detail="Dataset is empty")
        ensure_registered()
        safe_out = re.sub(r"[^a-zA-Z0-9_-]", "", req.output_name) or "my_14b_lora"
        last_output = safe_out
        out_dir = SAVES_DIR / safe_out
        SAVES_DIR.mkdir(parents=True, exist_ok=True)
        lines = [
            f"model_name_or_path: {json.dumps(req.model_name)}",
            "stage: sft",
            "do_train: true",
            "finetuning_type: lora",
            f"lora_rank: {req.lora_rank}",
            "lora_target: q_proj,k_proj,v_proj,o_proj",
            "dataset: my_master_40",
            "dataset_dir: data",
            f"template: {json.dumps(req.template)}",
            f"cutoff_len: {req.cutoff_len}",
            "overwrite_cache: true",
            f"output_dir: {json.dumps(str(out_dir))}",
            "logging_steps: 1",
            'save_strategy: "no"',
            "overwrite_output_dir: true",
            f"per_device_train_batch_size: {req.batch_size}",
            f"gradient_accumulation_steps: {req.grad_accum}",
            f"learning_rate: {req.learning_rate}",
            f"num_train_epochs: {req.epochs}",
            f"{'bf16' if req.compute_type == 'bf16' else 'fp16'}: true",
        ]
        if req.quantization_bit in (4, 8):
            lines.append(f"quantization_bit: {req.quantization_bit}")
            lines.append("quantization_method: bnb")
        CFG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        lf = open(LOG_FILE, "w", encoding="utf-8")
        proc = subprocess.Popen(
            ["llamafactory-cli", "train", str(CFG_FILE)],
            cwd=str(BASE_DIR),
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        lf.close()
        return {"ok": True, "pid": proc.pid, "output_name": safe_out}


@app.post("/api/train/stop")
def stop_train(x_api_key: Optional[str] = Header(default=None)):
    global proc
    check_auth(x_api_key)
    with lock:
        if proc is None or proc.poll() is not None:
            return {"ok": True, "message": "Not running"}
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        return {"ok": True, "message": "Stop signal sent"}


@app.get("/api/train/logs")
def get_logs(tail: int = 80, x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    running = proc is not None and proc.poll() is None
    code = None if proc is None else proc.poll()
    text = LOG_FILE.read_text(encoding="utf-8", errors="ignore") if LOG_FILE.exists() else ""
    lines = text.splitlines()[-max(1, min(tail, 300)):]
    losses = re.findall(r"'loss':\s*([0-9.]+)", text)
    return {
        "running": running,
        "returncode": code,
        "last_loss": float(losses[-1]) if losses else None,
        "logs": "\n".join(lines),
    }


@app.get("/api/download")
def download_adapter(name: Optional[str] = None, x_api_key: Optional[str] = Header(default=None)):
    check_auth(x_api_key)
    safe_out = re.sub(r"[^a-zA-Z0-9_-]", "", name or last_output) or last_output
    target = SAVES_DIR / safe_out
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Adapter folder not found yet")
    zip_base = SAVES_DIR / safe_out
    zip_path = Path(shutil.make_archive(str(zip_base), "zip", str(SAVES_DIR), safe_out))
    return FileResponse(str(zip_path), filename=f"{safe_out}.zip", media_type="application/zip")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
