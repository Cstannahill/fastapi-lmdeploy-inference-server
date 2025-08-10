from pydantic import BaseModel
from typing import List, Optional


class TextRequest(BaseModel):
    texts: List[str]


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 64
    temperature: float = 0.7
    top_k: Optional[int] = None
    top_p: Optional[float] = None


class EmbedResponse(BaseModel):
    embeddings: List[List[List[float]]]  # batch x seq_len x hidden


class ScoreResponse(BaseModel):
    ppl: List[float]


class GenerateResponse(BaseModel):
    generated_text: str


class ReasoningRequest(BaseModel):
    messages: List[dict]  # e.g. [{"role":"user","content":"..."}]


class ReasoningResponse(BaseModel):
    content: str
    reasoning_content: str | None = None
