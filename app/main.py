from fastapi import FastAPI, HTTPException, Request
import time
from rich import print
from typing import List
import os
import requests
import httpx
import subprocess
from .schemas import (
    TextRequest,
    EmbedResponse,
    ScoreResponse,
    GenerateRequest,
    GenerateResponse,
    ReasoningRequest,
    ReasoningResponse,
)
from .inference import (
    create_model_resources,
    close_model_resources,
    embed_async,
    get_ppl_async,
    generate_async,
    TOKENIZER,
)

HTTPX_CLIENT: httpx.AsyncClient | None = None
LMDEPLOY_URL = os.getenv("LMDEPLOY_API", "http://127.0.0.1:23333")  # change if needed
REASON_MODEL = os.getenv(
    "REASON_MODEL",
    "/home/christian/dev/server/lmdeploy_server/llm_models/Deepseek-R1-1.5B",
)
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "/home/christian/dev/server/lmdeploy_server/llm_models/Deepseek-R1-1.5B",
)
EXECUTOR_MAX_WORKERS = int(os.getenv("EXECUTOR_MAX_WORKERS", "4"))

app = FastAPI(title="LMDeploy FastAPI Inference")


@app.on_event("startup")
async def startup_event():
    # Load model, tokenizer, executor
    global lmdeploy_process
    lmdeploy_process = subprocess.Popen(
        [
            "lmdeploy",
            "serve",
            "api_server",
            "/home/christian/dev/server/lmdeploy_server/llm_models/Deepseek-R1-1.5B",
            "--reasoning-parser",
            "deepseek-r1",
        ]
    )
    print("Started lmdeploy server")
    create_model_resources(MODEL_PATH, executor_max_workers=EXECUTOR_MAX_WORKERS)
    # create and store async HTTP client for LMDeploy calls
    global HTTPX_CLIENT
    HTTPX_CLIENT = httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0))


@app.on_event("shutdown")
async def shutdown_event():
    close_model_resources()

    global lmdeploy_process
    if lmdeploy_process:
        lmdeploy_process.terminate()
        lmdeploy_process.wait()
        print("Terminated lmdeploy server")
    # close httpx client
    global HTTPX_CLIENT
    if HTTPX_CLIENT:
        await HTTPX_CLIENT.aclose()
        HTTPX_CLIENT = None


@app.middleware("http")
async def log_request_time(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = time.perf_counter() - start_time
    print(
        f"Request [bold green]{request.url.path}[/bold green] took [bold blue]{process_time:.4f}s[/bold blue]"
    )
    return response


#############
# ENDPOINTS #
#############


# Health Check
@app.get("/health")
async def health():
    return {"status": "ok"}


# Embedding endpoint
@app.post("/embed", response_model=EmbedResponse)
async def embed(req: TextRequest):
    try:
        embeddings = embed_async(req.texts)
        # dimensions = [len(e) for e in embeddings]
        # print(f"Embeddings dimensions: {dimensions}")
        return {"embeddings": embeddings}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Scoring endpoint
@app.post("/score", response_model=ScoreResponse)
async def score(req: TextRequest):
    try:
        # use tokenizer to convert texts -> input_ids (List[List[int]])
        # We use tokenizer from inference module
        from .inference import TOKENIZER as TK

        if TK is None:
            raise RuntimeError("Tokenizer not initialized")
        encoding = TK(req.texts, return_tensors=None, padding=True, truncation=True)
        input_ids = encoding["input_ids"]
        ppl = await get_ppl_async(input_ids)
        return {"ppl": ppl}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Generation endpoint
@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    try:
        gen_kwargs = {
            "max_new_tokens": req.max_new_tokens,
            "temperature": req.temperature,
        }
        if req.top_k is not None:
            gen_kwargs["top_k"] = req.top_k
        if req.top_p is not None:
            gen_kwargs["top_p"] = req.top_p
        text = await generate_async(req.prompt, gen_kwargs)
        return {"generated_text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Reasoning endpoint
@app.post("/reason", response_model=ReasoningResponse)
async def reason(req: ReasoningRequest):
    """
    Send messages to the LMDeploy OpenAI-compatible chat/completions endpoint
    and return the model content plus reasoning_content (if present).
    """
    start = time.perf_counter()
    client = HTTPX_CLIENT
    if client is None:
        raise HTTPException(status_code=500, detail="HTTP client not initialized")

    payload = {
        "model": REASON_MODEL,
        "messages": req.messages,
        "stream": False,  # toggle if you want streaming handling
        # you can add generation params here (temperature, max_tokens, etc.)
    }

    try:
        resp = await client.post(f"{LMDEPLOY_URL}/v1/chat/completions", json=payload)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        # LMDeploy returned an HTTP error
        raise HTTPException(
            status_code=exc.response.status_code, detail=exc.response.text
        )
    except Exception as exc:
        # network/timeout/etc
        raise HTTPException(status_code=500, detail=str(exc))

    data = resp.json()
    # defensive parsing: LMDeploy's OpenAI-compatible response typically:
    # { "choices":[ {"message": {"content":"...","reasoning_content": "..."} } ] }
    choice = data.get("choices", [{}])[0].get("message", {})
    content = choice.get("content", "")
    reasoning_content = choice.get("reasoning_content") or choice.get("reasoning", None)

    elapsed = time.perf_counter() - start
    print(f"[reason] request took {elapsed:.4f}s")
    return {"content": content, "reasoning_content": reasoning_content}
