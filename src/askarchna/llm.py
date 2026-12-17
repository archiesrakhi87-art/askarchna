"""Chat model factory. Provider packages are imported lazily so you only install what you use."""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings

DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "groq": "openai/gpt-oss-120b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "ollama": "llama3.2",
}


# A hard stop on how much one reply may generate, thinking included. A normal answer uses a few hundred
# tokens; the cap only matters when a model starts repeating itself, so the reply can't run on for ages.
MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "1000"))


def get_llm(settings: Settings | None = None, temperature: float = 0.1) -> BaseChatModel:
    settings = settings or Settings()
    provider = settings.llm_provider
    model = settings.llm_model or DEFAULT_MODELS.get(provider, "")
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=temperature)
    if provider == "groq":
        from langchain_groq import ChatGroq

        # gpt-oss models think before answering; "low" keeps a short RAG answer quick (voice needs that).
        effort = os.environ.get("LLM_REASONING_EFFORT", "").strip() or ("low" if "gpt-oss" in model else "")
        return ChatGroq(model=model, temperature=temperature, max_tokens=MAX_TOKENS, **({"reasoning_effort": effort} if effort else {}))
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, max_tokens=MAX_TOKENS)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, max_tokens=MAX_TOKENS)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, temperature=temperature)
    if provider == "fake":
        return EchoSourcesLLM()
    raise ValueError(f"Unknown LLM_PROVIDER={provider!r}.")


class EchoSourcesLLM(BaseChatModel):
    """Keyless stand-in: answers with the first retrieved source, cited as [1].

    Lets the whole pipeline (retrieval, memory, UI, citation checks) run without an API key.
    It is not a language model and makes no attempt to understand the question.
    """

    @property
    def _llm_type(self) -> str:
        return "echo-sources"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        last = str(messages[-1].content) if messages else ""
        prompt = "\n".join(str(m.content) for m in messages)
        if "Standalone question:" in last:
            text = last.split("Follow-up question:", 1)[-1].split("Standalone question:", 1)[0].strip()
        else:
            marker = "\n[1] "
            start = prompt.find(marker)
            if start == -1:
                text = "I can't answer that from the app's help content."
            else:
                body = prompt[start + len(marker):].split("\n\n[2]", 1)[0].split("\n\nEarlier in this", 1)[0]
                lines = [ln for ln in body.splitlines()[1:] if ln.strip()]
                text = (" ".join(lines)[:400] + " [1]") if lines else "I can't answer that from the app's help content."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
