# I Built a Local LLM That Actually Remembers You — Here's How It Works

Most LLMs forget everything the moment your session ends. You close the tab, and every preference, every fact you shared, every decision you made — gone. The model starts fresh every time.

I wanted to fix that. So I built a local conversational AI system that extracts memories from your conversations, stores them as semantic embeddings, and retrieves the relevant ones at the start of every new chat. No cloud. No API calls. Everything runs on a single GPU.

Here's how I designed it and what I learned.

---

## The Problem

Large language models are stateless. They process a fixed context window — a sliding window of recent messages — and have no mechanism to carry knowledge across sessions. Commercial products like ChatGPT solve this with server-side memory systems, but those are opaque, cloud-dependent, and not something you can inspect or control.

I wanted to understand what it would take to build that memory layer myself, from scratch, on local hardware.

## The Architecture

The system has three core layers working together:

### 1. Inference (TinyLlama-1.1B + KV-Cache Optimization)

I used TinyLlama-1.1B-Chat as the base model, running in float16 on my GPU. The interesting part is the KV-cache reuse I implemented for streaming. During a conversation, each new message means the model needs to process the entire conversation history again — system prompt, all prior messages, plus the new input. That's wasteful.

My solution stores the key-value attention tensors from the previous generation call. When the next message comes in, the system checks if the new input is a strict continuation of what's already cached (using a token-level prefix comparison). If it is, only the new delta tokens get processed — the cached attention states are passed through directly. This avoids recomputing self-attention over the full history on every turn.

This is the kind of optimization that inference servers like vLLM handle automatically, but implementing it by hand taught me exactly *why* it works: the key-value pairs in transformer attention are position-independent once computed, so you can reuse them as long as the prefix hasn't changed.

### 2. Memory (Extraction → Embedding → Retrieval)

When a conversation ends, the system runs a memory extraction pipeline:

- **Summarization**: The same TinyLlama model gets a zero-shot prompt asking it to distill the conversation into a single key fact about the user. This runs as a separate synchronous generation call (no streaming, greedy decoding).
- **Embedding**: The extracted fact gets encoded by `all-MiniLM-L6-v2`, a lightweight sentence transformer that produces 384-dimensional normalized vectors.
- **Storage**: The memory (text + embedding + metadata) is saved as a JSON file on disk.

On every new user message, the system embeds that message, scans all stored memories, computes cosine similarity (which simplifies to a dot product since the vectors are pre-normalized), and injects the top 3 most relevant memories into the system prompt.

The result: the model "remembers" things like your name, your preferences, or decisions you made in past sessions — without any of that being hardcoded.

### 3. Context Management (Sliding Window + Memory Injection)

TinyLlama has a 2048-token context window. That's tiny. My context manager reserves 200 tokens for the response and fills the remaining 1848 tokens using a recency-biased strategy: the system prompt (with injected memories) always stays, the current message always stays, and then older messages are added from newest to oldest until the budget runs out. Oldest messages get dropped first.

This means the model always has the most recent context plus the most relevant long-term memories — a combination of short-term and long-term "attention."

## Project Structure

```
llm-memory-system/
├── src/
│   ├── main.py              # UI loop, orchestration, context management
│   ├── inference/
│   │   ├── loader.py        # Model loading (float16, CUDA)
│   │   ├── generator.py     # Synchronous generation (for summarization)
│   │   └── streamer.py      # Streaming generation with KV-cache reuse
│   └── memory/
│       ├── schema.py        # Memory dataclass (text, embedding, metadata)
│       ├── store.py         # JSON file persistence
│       ├── embedder.py      # Sentence-transformer encoding
│       ├── retriever.py     # Cosine similarity search
│       └── summarizer.py    # LLM-powered memory extraction
└── data/
    ├── chats/               # Conversation history (JSON per session)
    └── memories/            # Extracted memories (JSON per memory)
```

The design is intentionally simple — no databases, no vector indices, no web frameworks. Every component is a plain Python module. This was a deliberate choice: I wanted to understand each piece without layers of abstraction hiding the mechanics.

## What I Learned

**KV-cache reuse is more subtle than it sounds.** The prefix-matching logic has to be exact — if even one token differs (say, because the injected memories changed the system prompt), the entire cache is invalidated and you fall back to a full recompute. Getting this right required understanding how transformer attention actually flows through the layers.

**Small models are bad at extraction tasks.** TinyLlama can hold a decent conversation, but when asked to extract structured memories, it sometimes hallucinates or garbles content. For example, when I typed "green fn" (referring to a function), the model stored a memory about "green fennel." This taught me that memory extraction is a harder task than conversation — it requires following precise instructions, which is where small models struggle.

**Cosine similarity with normalized embeddings is elegant.** Pre-normalizing the embedding vectors means cosine similarity reduces to a simple dot product. No division, no norms at runtime. It's a small optimization, but understanding *why* it works — because normalizing maps all vectors onto the unit sphere — made the math click.

**Stateless retrieval is fine at small scale.** Loading every memory from disk and scanning linearly on every message sounds inefficient, and it is — at scale. But with dozens of memories, it's instant. This was a useful lesson in knowing when to optimize: if the system works and the bottleneck isn't here, don't add a FAISS index just because you can.

## What's Next

This project gave me a working understanding of the full pipeline: inference optimization, embedding-based retrieval, and memory persistence. The natural next steps are:

- **Upgrading the memory extraction** — using a larger model or a structured extraction prompt to get cleaner, categorized memories (the schema supports types like "preference," "decision," and "goal," but they're not used yet)
- **Adding importance scoring** — so memories can decay over time or be weighted by how often they're retrieved
- **Scaling retrieval** — replacing the linear scan with a proper vector index (FAISS or Annoy) to handle thousands of memories
- **Exploring RAG patterns** — this system is essentially a hand-built RAG pipeline; understanding how it connects to production RAG architectures is the logical progression

Building this from scratch taught me more about how LLM systems actually work than any tutorial or API wrapper ever could. When you strip away the abstractions, what's left is surprisingly approachable — and that's the whole point of a replicate.

## Setup

### Requirements
- Python 3.10+
- NVIDIA GPU with CUDA support
- ~2GB VRAM (TinyLlama float16 + sentence-transformers)

### Installation
```bash
pip install torch transformers accelerate sentence-transformers
```

### Run
```bash
python src/main.py
```
