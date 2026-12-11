"""Select the original T5 or an explicitly configured local chat model."""
from .t5_extractor import T5Extractor
from .local_llm_extractor import LocalLLMExtractor


def create_extractor(config):
    if config.extraction_backend == "llama":
        return LocalLLMExtractor(config.llama_url, config.llama_audit_path or None)
    if config.extraction_backend != "t5":
        raise ValueError(f"Неизвестная модель: {config.extraction_backend}")
    return T5Extractor(
        model_path=config.t5_model_path, tokenizer_path=config.t5_tokenizer_path,
        device=config.t5_device, use_fp16=config.t5_use_fp16,
        max_new_tokens=config.t5_max_new_tokens, greedy=config.t5_greedy,
        batch_size=config.t5_batch_size,
    )
