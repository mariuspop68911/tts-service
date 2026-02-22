from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import os
import shutil
import subprocess
import tempfile

app = FastAPI()
BASE_DIR = Path(__file__).resolve().parent


@app.get("/health")
def health():
    return {"ok": True}


class TTSRequest(BaseModel):
    text: str


PIPER_EXE = os.getenv("PIPER_EXE", "piper")
PIPER_MODEL = os.getenv("PIPER_MODEL", "models/en_US-lessac-medium.onnx")
PIPER_CONFIG = os.getenv("PIPER_CONFIG", "models/en_US-lessac-medium.onnx.json")
PIPER_SAMPLE_RATE = int(os.getenv("PIPER_SAMPLE_RATE", "22050"))


def _resolve_path(path_str: str) -> str:
    path = Path(path_str)
    if not path.is_absolute():
        path = BASE_DIR / path
    return str(path)


def _validate_piper(model_path: str, config_path: str) -> None:
    if shutil.which(PIPER_EXE) is None and not os.path.exists(PIPER_EXE):
        raise HTTPException(status_code=500, detail=f"Piper executable not found: {PIPER_EXE}")

    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=500,
            detail=f"Piper model not found: {model_path}. Download voices with: python -m piper.download_voices",
        )

    if not os.path.exists(config_path):
        raise HTTPException(status_code=500, detail=f"Piper config not found: {config_path}")


def _iter_file_and_delete(file_path: str):
    try:
        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(8192)
                if not chunk:
                    break
                yield chunk
    finally:
        try:
            os.remove(file_path)
        except OSError:
            pass


def _synthesize_wav_file(text: str, model_path: str, config_path: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        wav_path = tmp.name

    cmd = [
        PIPER_EXE,
        "--model",
        model_path,
        "--config",
        config_path,
        "--output_file",
        wav_path,
    ]

    proc = subprocess.run(
        cmd,
        input=text.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if proc.returncode != 0:
        try:
            os.remove(wav_path)
        except OSError:
            pass
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise HTTPException(status_code=500, detail=f"Piper failed: {err or 'unknown error'}")

    return wav_path


def _iter_piper_pcm(text: str, model_path: str, config_path: str):
    cmd = [
        PIPER_EXE,
        "--model",
        model_path,
        "--config",
        config_path,
        "--output-raw",
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Piper executable not found: {PIPER_EXE}") from e

    assert proc.stdin is not None
    assert proc.stdout is not None

    proc.stdin.write(text.encode("utf-8"))
    proc.stdin.close()

    while True:
        chunk = proc.stdout.read(4096)
        if not chunk:
            break
        yield chunk

    return_code = proc.wait()
    stderr_text = ""
    if proc.stderr is not None:
        stderr_text = proc.stderr.read().decode("utf-8", errors="ignore").strip()

    if return_code != 0:
        raise RuntimeError(f"Piper failed: {stderr_text or 'unknown error'}")


@app.post("/tts/stream")
def tts_stream(body: TTSRequest):
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    model_path = _resolve_path(PIPER_MODEL)
    config_path = _resolve_path(PIPER_CONFIG)
    _validate_piper(model_path, config_path)

    # Browser-friendly endpoint: valid WAV container.
    wav_path = _synthesize_wav_file(text, model_path, config_path)
    return StreamingResponse(
        _iter_file_and_delete(wav_path),
        media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="tts.wav"'},
    )


@app.post("/tts/wav")
def tts_wav(body: TTSRequest):
    return tts_stream(body)


@app.post("/tts/stream-pcm")
def tts_stream_pcm(body: TTSRequest):
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    model_path = _resolve_path(PIPER_MODEL)
    config_path = _resolve_path(PIPER_CONFIG)
    _validate_piper(model_path, config_path)

    headers = {
        "X-Audio-Format": f"pcm_s16le;rate={PIPER_SAMPLE_RATE};channels=1",
    }

    return StreamingResponse(
        _iter_piper_pcm(text, model_path, config_path),
        media_type=f"audio/L16; rate={PIPER_SAMPLE_RATE}; channels=1",
        headers=headers,
    )
    