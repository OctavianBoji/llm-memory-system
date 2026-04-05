from dataclasses import dataclass, field
from typing import Optional
import time
import uuid


@dataclass
class Memory:
    summary_text: str
    embedding: list[float]
    memory_type: str                          # "fact" | "decision" | "preference" | "goal"
    source_chat_id: str
    importance_score: float = 1.0
    tags: list[str] = field(default_factory=list)
    memory_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
