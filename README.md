# LMDeploy Server

A FastAPI-based inference server for large language models (LLMs), built to work with LMDeploy and HuggingFace models. This project provides REST endpoints for embedding, scoring, text generation, and reasoning.

## Features

- **FastAPI REST API** for LLM inference: embedding, scoring (perplexity), generation, and reasoning.
- **Automatic startup/shutdown of LMDeploy API server** as a subprocess.
- **Async and thread-safe model calls** using Python's `concurrent.futures` and `httpx`.
- **Extensible model and endpoint schemas** using Pydantic.

## Project Structure

```
lmdeploy_server/
├── app/
│   ├── main.py          # FastAPI app, endpoints, LMDeploy server management
│   ├── inference.py     # Model resource management, async wrappers for inference
│   ├── schemas.py       # Pydantic models for API requests/responses
│   ├── utils.py         # (Utility functions, if any)
│   ├── __init__.py
│   └── ...
├── scripts/
│   └── run_local_calib.py   # Script for local calibration/quantization
├── llm_models/
│   └── ...                  # Model directories (Deepseek, Qwen, etc.)
├── README.md
├── pyproject.toml
├── uv.lock
└── ...
```

## API Endpoints

### Health Check

- `GET /health`  
  Returns `{"status": "ok"}`.

### Embedding

- `POST /embed`  
  Request:
  ```json
  { "texts": ["sentence 1", "sentence 2"] }
  ```
  Response:
  ```json
  { "embeddings": [[[...], ...], ...] }
  ```

### Scoring (Perplexity)

- `POST /score`  
  Request:
  ```json
  { "texts": ["sentence 1", "sentence 2"] }
  ```
  Response:
  ```json
  { "ppl": [float, ...] }
  ```

### Generation

- `POST /generate`  
  Request:
  ```json
  {
    "prompt": "Your prompt",
    "max_new_tokens": 64,
    "temperature": 0.7,
    "top_k": 50,
    "top_p": 0.95
  }
  ```
  Response:
  ```json
  { "generated_text": "..." }
  ```

### Reasoning

- `POST /reason`  
  Request:
  ```json
  {
    "messages": [{ "role": "user", "content": "Why is the sky blue?" }]
  }
  ```
  Response:
  ```json
  {
    "content": "...",
    "reasoning_content": "..."
  }
  ```

## Setup

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare models:**

   - Place your models in the `llm_models/` directory.

3. **Run the server:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

## Environment Variables

- `LMDEPLOY_API`: URL for LMDeploy API (default: `http://127.0.0.1:23333`)
- `MODEL_PATH`: Path to model directory
- `REASON_MODEL`: Path to reasoning model
- `EXECUTOR_MAX_WORKERS`: Number of worker threads for inference

## Notes

- The server automatically manages the LMDeploy API subprocess.
- All endpoints are async and thread-safe.

## License

See individual model directories for license information.
