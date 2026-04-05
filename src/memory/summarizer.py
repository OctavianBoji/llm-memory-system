from transformers import AutoTokenizer, AutoModelForCausalLM

from src.inference.generator import generate


SUMMARIZE_PROMPT = """You are a memory extraction system. Given a conversation, extract one key fact, decision, preference, or goal worth remembering about the user. Be concise — one sentence only. Do not explain. Just output the memory.

Conversation:
{conversation}

Memory:"""


def conversation_to_text(messages: list[dict]) -> str:
    lines = []
    for msg in messages:
        role = msg["role"].capitalize()
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def summarize_conversation(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages: list[dict],
) -> str:
    conversation_text = conversation_to_text(messages)
    prompt = SUMMARIZE_PROMPT.format(conversation=conversation_text)
    summarize_messages = [{"role": "user", "content": prompt}]
    summary = generate(model, tokenizer, summarize_messages, max_new_tokens=60)
    return summary.strip()
