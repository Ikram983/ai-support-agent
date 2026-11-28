from __future__ import annotations

from .llm import LLM, AnthropicLLM
from .llm_openai import OpenAICompatLLM


def make_llm(provider: str, api_key: str | None, model: str, base_url: str = "https://api.deepseek.com") -> LLM:
    if not api_key:
        env = "DEEPSEEK_API_KEY" if provider == "deepseek" else "ANTHROPIC_API_KEY"
        raise RuntimeError(f"{env} is not set (LLM_PROVIDER={provider})")
    if provider == "deepseek":
        return OpenAICompatLLM(api_key, model, base_url=base_url)
    if provider == "anthropic":
        return AnthropicLLM(api_key, model)
    raise RuntimeError(f"Unknown LLM_PROVIDER {provider!r} (use 'deepseek' or 'anthropic')")
