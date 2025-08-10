import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import List, Any

import torch
from lmdeploy import pipeline, GenerationConfig
from transformers import AutoTokenizer

# These will be set by create_model_resources() at startup
PIPE = None
TOKENIZER = None
EXECUTOR: ThreadPoolExecutor | None = None

# configure executor size (tune for your CPU). Keep it small to avoid too many concurrent GPU calls.
DEFAULT_EXECUTOR_MAX_WORKERS = 4


def create_model_resources(
    model_path: str, executor_max_workers: int = DEFAULT_EXECUTOR_MAX_WORKERS
):
    global PIPE, TOKENIZER, EXECUTOR
    # load lmdeploy pipeline -> keeps model in GPU memory
    PIPE = pipeline(model_path)
    # load tokenizer for tokenization-based ops (get_ppl)
    TOKENIZER = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    # ThreadPoolExecutor for blocking GPU calls
    EXECUTOR = ThreadPoolExecutor(max_workers=executor_max_workers)
    return PIPE, TOKENIZER, EXECUTOR


def close_model_resources():
    global PIPE, TOKENIZER, EXECUTOR
    try:
        # If lmdeploy exposes a close/free method, call it. Otherwise let GC handle it.
        if PIPE is not None:
            try:
                PIPE.close()  # safe if supported
            except Exception:
                pass
        if EXECUTOR is not None:
            EXECUTOR.shutdown(wait=False)
    finally:
        PIPE = None
        TOKENIZER = None
        EXECUTOR = None


# --- Blocking wrappers for actual model calls (to run in executor) ---


def _blocking_embed(texts: List[str]):
    """Blocking: call lmdeploy pipeline to produce hidden states"""
    # GenerationConfig: ask for last hidden states, max_new_tokens=0 (no generation)
    gen_cfg = GenerationConfig(output_last_hidden_state="generation", max_new_tokens=0)
    if PIPE is None:
        raise RuntimeError(
            "PIPE is not initialized. Call create_model_resources() before using this function."
        )
    resp = PIPE(texts, gen_config=gen_cfg)
    # resp is a list (one per input). Each element has .last_hidden_state (tensor)
    outs = []
    dims = []
    for out in resp:
        tensor = out.last_hidden_state  # torch.Tensor [seq_len, hidden] or [hidden]
        dims.append(tensor.shape)
        outs.append(tensor.detach().cpu().tolist())
        print(f"Embedding tensor shapes: {dims}")
    return outs


def _blocking_get_ppl(input_ids: List[List[int]]):
    """Blocking: call lmdeploy's get_ppl which expects token ids."""
    if PIPE is None:
        raise RuntimeError(
            "PIPE is not initialized. Call create_model_resources() before using this function."
        )
    ppl = PIPE.get_ppl(input_ids)
    # ensure float serializable
    return [float(x) for x in ppl]


def _blocking_generate(prompt: str, gen_kwargs: dict[str, Any]):
    gen_cfg = GenerationConfig(**gen_kwargs)
    if PIPE is None:
        raise RuntimeError(
            "PIPE is not initialized. Call create_model_resources() before using this function."
        )
    resp = PIPE([prompt], gen_config=gen_cfg)
    return resp[0].text


# --- Async helpers to run blocking functions safely ---
async def embed_async(texts: List[str]):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(EXECUTOR, _blocking_embed, texts)


async def get_ppl_async(input_ids: List[List[int]]):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(EXECUTOR, _blocking_get_ppl, input_ids)


async def generate_async(prompt: str, gen_kwargs: dict):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(EXECUTOR, _blocking_generate, prompt, gen_kwargs)
