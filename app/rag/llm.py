import asyncio
from typing import Optional


async def generate_answer(prompt: str) -> str:
    """Generate an answer for the assembled prompt using configured LLM.

    Minimal wrapper supporting OpenAI ChatCompletion or Ollama HTTP.
    """
    from app.core.config import settings

    try:
        import openai
    except Exception as e:
        raise RuntimeError("openai package required for LLM calls") from e

    # Enforce OpenRouter as the sole provider
    if not settings.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not configured. OpenRouter is required.")
        
    from openai import OpenAI
    client = OpenAI(
        api_key=settings.OPENROUTER_API_KEY,
        base_url=settings.OPENROUTER_URL,
    )

    loop = asyncio.get_running_loop()

    def _call():
        resp = client.chat.completions.create(
            model=settings.MODEL_CHAT,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        return resp.choices[0].message.content.strip()

    return await loop.run_in_executor(None, _call)
