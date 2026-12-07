"""Model transport selection, independent of detection algorithms."""

import os


def create_backend(
    model, backend="hf", *, device=None, api_base=None, api_key_env="OPENAI_API_KEY"
):
    if not isinstance(backend, str):
        return backend
    if not model:
        raise ValueError("model is required when a backend object is not supplied")
    if backend == "hf":
        from hallucination.detection.backends.hf_whitebox import (
            HuggingFaceWhiteBoxBackend,
        )

        return HuggingFaceWhiteBoxBackend.from_pretrained(model, device=device)
    if backend in {"openai", "openai-compatible"}:
        if backend == "openai-compatible" and not api_base:
            raise ValueError("openai-compatible requires api_base")
        if not os.environ.get(api_key_env):
            raise ValueError(f"missing API key environment variable: {api_key_env}")
        from openai import OpenAI

        from hallucination.detection.backends.api import OpenAIChatBackend

        client = OpenAI(api_key=os.environ[api_key_env], base_url=api_base)
        return OpenAIChatBackend(model, client=client)
    raise ValueError(
        "backend must be hf, openai, openai-compatible, or a backend object"
    )
