"""Обёртка над моделью T5"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional


class T5Extractor:
    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        device: str = "auto",
        use_fp16: bool = True,
        max_new_tokens: int = 64,
        greedy: bool = True,
        batch_size: int = 16,
    ):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self._device_pref = device
        self._use_fp16 = use_fp16
        self._max_new_tokens = max_new_tokens
        self._greedy = greedy
        self._batch_size = batch_size
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._device = None
        self._fp16_active = False

    def available(self) -> bool:
        return Path(self.model_path).exists() and Path(self.tokenizer_path).exists()

    def _resolve_device(self, torch) -> str:
        if self._device_pref == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self._device_pref == "cpu":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        import torch

        self._torch = torch
        self._device = self._resolve_device(torch)
        self._tokenizer = T5Tokenizer.from_pretrained(self.tokenizer_path)
        model = T5ForConditionalGeneration.from_pretrained(self.model_path)
        model.to(self._device)
        if self._use_fp16 and self._device == "cuda":
            model.half()
            self._fp16_active = True
        model.eval()
        self._model = model

    def effective_batch_size(self) -> int:
        if self._device == "cpu":
            return max(2, self._batch_size // 4)
        return self._batch_size

    def device_str(self) -> str:
        return self._device or self._device_pref

    def extract(self, abstract: str, **gen_kwargs) -> str:
        if not abstract or not abstract.strip():
            return ""
        return self.extract_batch([abstract], **gen_kwargs)[0]

    def extract_batch(self, texts: List[str], **gen_kwargs) -> List[str]:
        if self._model is None:
            self.load()
        if not texts:
            return []

        non_empty_idx = [i for i, t in enumerate(texts) if t and t.strip()]
        if not non_empty_idx:
            return ["" for _ in texts]

        non_empty_texts = [texts[i] for i in non_empty_idx]
        results_partial = self._generate_with_oom_recovery(non_empty_texts, gen_kwargs)

        out = [""] * len(texts)
        for i, res in zip(non_empty_idx, results_partial):
            out[i] = res
        return out

    def _generate_with_oom_recovery(self, texts: List[str], gen_kwargs: dict) -> List[str]:
        torch = self._torch
        try:
            return self._generate_once(texts, gen_kwargs)
        except RuntimeError as e:
            msg = str(e).lower()
            is_oom = "out of memory" in msg or "cuda" in msg and "memory" in msg
            if not is_oom or len(texts) == 1:
                raise
            if self._device == "cuda":
                torch.cuda.empty_cache()
            mid = len(texts) // 2
            left = self._generate_with_oom_recovery(texts[:mid], gen_kwargs)
            right = self._generate_with_oom_recovery(texts[mid:], gen_kwargs)
            return left + right

    def _generate_once(self, texts: List[str], gen_kwargs: dict) -> List[str]:
        torch = self._torch
        enc = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}

        kwargs = {
            "max_new_tokens": self._max_new_tokens,
            "num_beams": 1,
            "do_sample": not self._greedy,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if not self._greedy:
            kwargs["top_p"] = 1.0
        kwargs.update(gen_kwargs)

        with torch.inference_mode():
            outs = self._model.generate(**enc, **kwargs)
        return self._tokenizer.batch_decode(outs, skip_special_tokens=True)
