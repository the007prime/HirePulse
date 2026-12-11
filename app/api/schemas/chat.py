from typing import Optional
from pydantic import BaseModel


class ChatRequest(BaseModel):
    thread_id: Optional[str] = None
    message: str


class RegenerateRequest(BaseModel):
    thread_id: str
    message_index: Optional[int] = None
