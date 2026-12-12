# BUILD_ID: SKV_ADAKV_CHUNKED_V1_20260721
"""KV-cache baseline registry with lazy imports."""

AVAILABLE_METHODS = (
    "full",
    "streamingllm",
    "h2o",
    "adakv",
)

STATEFUL_METHODS = {
    "streamingllm",
    "h2o",
    "snapkv128k",
    "spectrakv_evict",
    "adakv",
}


def get_method(name: str):
    """Return the attention forward function for a registered method."""
    name = str(name).strip().lower()

    if name == "full":
        from .full_attn import full_attention_forward
        return full_attention_forward

    if name == "streamingllm":
        from .streamingllm import streamingllm_attention_forward
        return streamingllm_attention_forward

    if name == "h2o":
        from .h2o import h2o_attention_forward
        return h2o_attention_forward

    if name == "adakv":
        from .adakv import adakv_attention_forward
        return adakv_attention_forward



    if name == "snapkv128k":
        raise ValueError(
            "snapkv128k is installed separately with "
            "install_snapkv128k(model); it is not registered through get_method()."
        )

    available = [
        *AVAILABLE_METHODS,
        "snapkv128k",
    ]
    raise ValueError(f"Unknown method: {name}; available: {available}")
