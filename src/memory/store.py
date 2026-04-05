import json
import os
from src.memory.schema import Memory

MEMORY_DIR = "data/memories"


def save_memory(memory: Memory) -> None:
    os.makedirs(MEMORY_DIR, exist_ok=True)
    path = os.path.join(MEMORY_DIR, f"{memory.memory_id}.json")
    with open(path, "w") as f:
        json.dump(memory.__dict__, f, indent=2)


def load_all_memories() -> list[Memory]:
    if not os.path.exists(MEMORY_DIR):
        return []
    memories = []
    for filename in os.listdir(MEMORY_DIR):
        if filename.endswith(".json"):
            with open(os.path.join(MEMORY_DIR, filename)) as f:
                data = json.load(f)
                memories.append(Memory(**data))
    return memories
