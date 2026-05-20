from abc import ABC, abstractmethod
import asyncio


class ILLMService(ABC):
    """Abstract interface for interacting with LLM models."""

    @abstractmethod
    async def generate_answer(self, prompt: str) -> str:
        """Generate a response text based on the prompt."""
        pass


class OpenRouterLLMService(ILLMService):
    """OpenRouter-compatible client implementing ILLMService using OpenAI library."""

    def __init__(self, api_key: str, base_url: str, model_name: str):
        if not api_key:
            raise RuntimeError("LLM API key not configured.")
        
        from openai import OpenAI
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self.model_name = model_name

    async def generate_answer(self, prompt: str) -> str:
        """Generate an answer for the prompt. Runs blocking API call on standard executor."""
        loop = asyncio.get_running_loop()

        def _call():
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512,
            )
            return resp.choices[0].message.content.strip()

        return await loop.run_in_executor(None, _call)
