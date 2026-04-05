import json
import os
import time
import uuid

from src.inference.loader import load_model_and_tokenizer
from src.inference.streamer import generate_streaming, KVCacheState
from src.memory.embedder import load_embedder, embed
from src.memory.retriever import retrieve_relevant_memories
from src.memory.summarizer import summarize_conversation
from src.memory.schema import Memory
from src.memory.store import save_memory, load_all_memories

CHAT_DIR = "data/chats"
INACTIVITY_THRESHOLD = 30 * 60  # 30 minutes in seconds
MAX_CONTEXT_TOKENS = 2048 - 200  # reserve 200 tokens for the response


# ── Chat persistence ──────────────────────────────────────────────────────────

def list_chats() -> list[dict]:
    if not os.path.exists(CHAT_DIR):
        return []
    chats = []
    for filename in os.listdir(CHAT_DIR):
        if filename.endswith(".json"):
            with open(os.path.join(CHAT_DIR, filename)) as f:
                chats.append(json.load(f))
    chats.sort(key=lambda c: c["last_active"], reverse=True)
    return chats


def load_chat(chat_id: str) -> dict:
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    with open(path) as f:
        return json.load(f)


def save_chat(chat: dict) -> None:
    os.makedirs(CHAT_DIR, exist_ok=True)
    path = os.path.join(CHAT_DIR, f"{chat['chat_id']}.json")
    with open(path, "w") as f:
        json.dump(chat, f, indent=2)


def new_chat() -> dict:
    return {
        "chat_id": str(uuid.uuid4())[:8],
        "created_at": time.time(),
        "last_active": time.time(),
        "messages": [],
        "last_summarized_index": 0,
    }


# ── Context window management ────────────────────────────────────────────────

def count_tokens(tokenizer, messages: list[dict]) -> int:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return len(tokenizer.encode(prompt))


def trim_context(tokenizer, messages: list[dict]) -> list[dict]:
    system = [messages[0]]    # system prompt — always kept
    current = [messages[-1]]  # current user turn — always kept
    history = messages[1:-1]  # previous turns — trimmable

    fixed = count_tokens(tokenizer, system + current)
    budget = MAX_CONTEXT_TOKENS - fixed

    kept = []
    for msg in reversed(history):  # newest first
        cost = count_tokens(tokenizer, [msg])
        if budget - cost < 0:
            break
        kept.insert(0, msg)
        budget -= cost

    return system + kept + current


# ── Memory injection ──────────────────────────────────────────────────────────

def build_system_prompt(memories: list[Memory]) -> str:
    if not memories:
        return "You are a helpful assistant."
    memory_lines = "\n".join(f"- {m.summary_text}" for m in memories)
    return (
        "You are a helpful assistant. "
        "Here is what you remember about the user from past conversations:\n"
        f"{memory_lines}\n"
        "Use this context naturally when relevant."
    )


# ── Inactivity summarization ──────────────────────────────────────────────────

def maybe_summarize(chat: dict, model, tokenizer, embedder) -> None:
    gap = time.time() - chat["last_active"]
    unsummarized = chat["messages"][chat["last_summarized_index"]:]

    if gap < INACTIVITY_THRESHOLD or len(unsummarized) < 2:
        return

    print("\n[Summarizing previous session block...]\n")
    summary = summarize_conversation(model, tokenizer, unsummarized)
    vector = embed(embedder, summary)
    memory = Memory(
        summary_text=summary,
        embedding=vector,
        memory_type="fact",
        source_chat_id=chat["chat_id"],
    )
    save_memory(memory)
    chat["last_summarized_index"] = len(chat["messages"])
    print(f"[Memory saved: {summary}]\n")


# ── View memories ────────────────────────────────────────────────────────────

def show_memories() -> None:
    memories = load_all_memories()
    if not memories:
        print("\n  No memories saved yet.\n")
        return
    print(f"\nSaved memories ({len(memories)}):")
    for i, m in enumerate(memories):
        ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(m.timestamp))
        print(f"  [{i+1}] ({m.memory_type}) {m.summary_text}")
        print(f"       from chat {m.source_chat_id}  |  {ts}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def pick_or_create_chat() -> dict | None:
    chats = list_chats()
    print("\n--- Main Menu ---")
    if chats:
        print("Existing chats:")
        for i, c in enumerate(chats):
            ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(c["last_active"]))
            preview = c["messages"][-1]["content"][:60] if c["messages"] else "(empty)"
            print(f"  [{i+1}] {c['chat_id']}  {ts}  — {preview}")
    print("  [n] New chat")
    print("  [m] View saved memories")
    print("  [q] Quit")
    choice = input("\nPick an option: ").strip().lower()
    if choice == "q":
        return None
    if choice == "m":
        show_memories()
        return pick_or_create_chat()  # show menu again after viewing
    if choice != "n" and choice.isdigit() and chats:
        idx = int(choice) - 1
        if 0 <= idx < len(chats):
            return load_chat(chats[idx]["chat_id"])
    return new_chat()


def end_chat(chat: dict, model, tokenizer, embedder) -> None:
    unsummarized = chat["messages"][chat["last_summarized_index"]:]
    if len(unsummarized) >= 2:
        print("\n[Saving memory from this session...]\n")
        summary = summarize_conversation(model, tokenizer, unsummarized)
        vector = embed(embedder, summary)
        memory = Memory(
            summary_text=summary,
            embedding=vector,
            memory_type="fact",
            source_chat_id=chat["chat_id"],
        )
        save_memory(memory)
        chat["last_summarized_index"] = len(chat["messages"])
        save_chat(chat)
        print(f"[Memory saved: {summary}]")


def chat_loop(chat: dict, model, tokenizer, embedder) -> None:
    maybe_summarize(chat, model, tokenizer, embedder)
    cache_state = KVCacheState()

    print(f"\nChat {chat['chat_id']}")
    print("Commands: 'back' to return to menu  |  'quit' to exit  |  'help' for this message\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            end_chat(chat, model, tokenizer, embedder)
            raise SystemExit
        if user_input.lower() == "back":
            end_chat(chat, model, tokenizer, embedder)
            return
        if user_input.lower() == "help":
            print("Commands: 'back' to return to menu  |  'quit' to exit  |  'help' for this message\n")
            continue
        if not user_input:
            continue

        memories = retrieve_relevant_memories(embedder, user_input)
        system_prompt = build_system_prompt(memories)

        context = [{"role": "system", "content": system_prompt}] + chat["messages"]
        context.append({"role": "user", "content": user_input})
        context = trim_context(tokenizer, context)

        print("\nAssistant: ", end="", flush=True)
        response = generate_streaming(model, tokenizer, context, max_new_tokens=200, cache_state=cache_state)
        print()

        chat["messages"].append({"role": "user", "content": user_input})
        chat["messages"].append({"role": "assistant", "content": response})
        chat["last_active"] = time.time()
        save_chat(chat)


def main():
    print("Loading models...")
    model, tokenizer = load_model_and_tokenizer()
    embedder = load_embedder()

    while True:
        chat = pick_or_create_chat()
        if chat is None:
            break
        chat_loop(chat, model, tokenizer, embedder)

    print("\nGoodbye.")


if __name__ == "__main__":
    main()
