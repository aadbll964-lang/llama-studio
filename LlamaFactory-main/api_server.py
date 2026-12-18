import os, json, re, subprocess, threading, urllib.request
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="LLaMA Studio API v2 (Mobile CPU)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "dataset_master.jsonl"
DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
if not DATA_FILE.exists():
    DATA_FILE.write_text("", encoding="utf-8")

API_TOKEN = os.getenv("STUDIO_API_TOKEN", "").strip()
train_proc = None
train_logs = []
train_lock = threading.Lock()

def check_auth(x_studio_token: Optional[str]):
    if API_TOKEN and x_studio_token != API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid token")

def get_device_info():
    cores = os.cpu_count() or 1
    ram_used, ram_total = 0, 0
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                mem[parts[0].rstrip(":")] = int(parts[1])
        ram_total = mem.get("MemTotal", 0) // 1024
        ram_avail = mem.get("MemAvailable", mem.get("MemFree", 0)) // 1024
        ram_used = max(0, ram_total - ram_avail)
    except Exception:
        pass
    return {"device": f"Mobile CPU ({cores} Cores)", "ram_used": ram_used, "ram_total": ram_total}

def read_dataset():
    items = []
    if DATA_FILE.exists():
        for line in DATA_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    items.append(json.loads(line))
                except Exception:
                    pass
    return items

def write_dataset(items):
    DATA_FILE.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + ("\n" if items else ""), encoding="utf-8")

class ExampleIn(BaseModel):
    user: str
    assistant: str

class TrainReq(BaseModel):
    model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    template: str = "default"
    epochs: float = 1.0
    lr: str = "3e-4"
    lora_rank: int = 8
    output_dir: str = "saves/mobile_lora"

class ChatReq(BaseModel):
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b"
    prompt: str

@app.get("/api/status")
def status(x_studio_token: Optional[str] = Header(default=None)):
    check_auth(x_studio_token)
    info = get_device_info()
    info["dataset_count"] = len(read_dataset())
    info["training"] = train_proc is not None and train_proc.poll() is None
    return info

@app.get("/api/dataset")
def list_dataset(x_studio_token: Optional[str] = Header(default=None)):
    check_auth(x_studio_token)
    return {"items": read_dataset()}

@app.post("/api/dataset")
def add_example(ex: ExampleIn, x_studio_token: Optional[str] = Header(default=None)):
    check_auth(x_studio_token)
    items = read_dataset()
    items.append({"conversations": [{"from": "human", "value": ex.user}, {"from": "gpt", "value": ex.assistant}]})
    write_dataset(items)
    return {"ok": True, "count": len(items)}

@app.delete("/api/dataset/{idx}")
def delete_example(idx: int, x_studio_token: Optional[str] = Header(default=None)):
    check_auth(x_studio_token)
    items = read_dataset()
    if 0 <= idx < len(items):
        items.pop(idx)
        write_dataset(items)
    return {"ok": True, "count": len(items)}

@app.post("/api/train/start")
def start_train(req: TrainReq, x_studio_token: Optional[str] = Header(default=None)):
    global train_proc, train_logs
    check_auth(x_studio_token)
    if train_proc is not None and train_proc.poll() is None:
        return {"ok": False, "error": "التدريب شغّال بالفعل"}
    train_logs = [f"[CPU Mode] Model={req.model} | Epochs={req.epochs} | LR={req.lr} | Rank={req.lora_rank}"]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        "llamafactory-cli", "train",
        "--stage", "sft", "--do_train", "true",
        "--model_name_or_path", req.model,
        "--dataset", "my_master_40", "--template", req.template,
        "--finetuning_type", "lora", "--lora_rank", str(req.lora_rank),
        "--learning_rate", req.lr, "--num_train_epochs", str(req.epochs),
        "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "2",
        "--cutoff_len", "256", "--output_dir", req.output_dir,
        "--overwrite_output_dir", "true", "--use_cpu", "true"
    ]
    def runner():
        global train_proc
        try:
            train_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(BASE_DIR), env=env)
            for line in train_proc.stdout:
                with train_lock:
                    train_logs.append(line.rstrip())
                    if len(train_logs) > 400:
                        train_logs.pop(0)
        except Exception as e:
            with train_lock:
                train_logs.append(f"[Error] {e}")
    threading.Thread(target=runner, daemon=True).start()
    return {"ok": True}

@app.post("/api/train/stop")
def stop_train(x_studio_token: Optional[str] = Header(default=None)):
    global train_proc
    check_auth(x_studio_token)
    if train_proc and train_proc.poll() is None:
        train_proc.terminate()
        train_logs.append("[Stopped] تم إيقاف التدريب يدوياً")
    return {"ok": True}

@app.get("/api/logs")
def get_logs(x_studio_token: Optional[str] = Header(default=None)):
    check_auth(x_studio_token)
    with train_lock:
        text = "\n".join(train_logs[-120:])
        losses = [float(m) for m in re.findall(r"'loss':\s*([0-9.]+)", text)]
    return {"logs": text, "losses": losses, "running": train_proc is not None and train_proc.poll() is None}

@app.post("/api/chat")
def proxy_chat(req: ChatReq, x_studio_token: Optional[str] = Header(default=None)):
    check_auth(x_studio_token)
    payload = json.dumps({"model": req.model, "prompt": req.prompt, "stream": False}).encode("utf-8")
    r = urllib.request.Request(f"{req.ollama_url.rstrip('/')}/api/generate", data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return {"ok": True, "reply": data.get("response", "")}
    except Exception as e:
        return {"ok": False, "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
