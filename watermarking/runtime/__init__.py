from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Union


def _safe_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        converted = int(value)
    except (TypeError, ValueError):
        return None
    return converted if converted > 0 else None


def _infer_effective_vocab_size(model: Any, tokenizer: Any, requested_vocab_size: int | None) -> int:
    candidates: list[int] = []
    requested = _safe_int(requested_vocab_size)
    if requested is not None:
        candidates.append(requested)

    try:
        tokenizer_size = len(tokenizer)
    except TypeError:
        tokenizer_size = None
    tokenizer_size = _safe_int(tokenizer_size)
    if tokenizer_size is not None:
        candidates.append(tokenizer_size)

    config_size = _safe_int(getattr(getattr(model, "config", None), "vocab_size", None))
    if config_size is not None:
        candidates.append(config_size)

    for getter_name in ("get_output_embeddings", "get_input_embeddings"):
        getter = getattr(model, getter_name, None)
        if getter is None:
            continue
        try:
            embedding = getter()
        except TypeError:
            continue
        weight = getattr(embedding, "weight", None)
        shape = getattr(weight, "shape", None)
        if shape is not None and len(shape) > 0:
            weight_size = _safe_int(shape[0])
            if weight_size is not None:
                candidates.append(weight_size)

    if not candidates:
        raise ValueError("could not infer a positive vocabulary size.")
    return int(max(candidates))


class TransformersConfig:
    def __init__(self, model: Any, tokenizer: Any, vocab_size: int | None = None, device: str = "cuda", **kwargs: Any) -> None:
        self.device = str(device)
        self.model = model
        self.tokenizer = tokenizer
        self.vocab_size = _infer_effective_vocab_size(model, tokenizer, vocab_size)
        self.gen_kwargs: dict[str, Any] = dict(kwargs)


def load_config_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class BaseConfig:
    def __init__(
        self,
        algorithm_config_path: str | Path | dict[str, Any] | None,
        transformers_config: TransformersConfig,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        del args
        if algorithm_config_path is None:
            config_dict: dict[str, Any] = {}
        elif isinstance(algorithm_config_path, dict):
            config_dict = dict(algorithm_config_path)
        else:
            config_dict = load_config_file(algorithm_config_path)
        if kwargs:
            config_dict.update(kwargs)

        self.config_dict = config_dict
        self.generation_model = transformers_config.model
        self.generation_tokenizer = transformers_config.tokenizer
        self.vocab_size = transformers_config.vocab_size
        self.device = transformers_config.device
        self.gen_kwargs = transformers_config.gen_kwargs
        self.transformers_config = transformers_config
        self.initialize_parameters()

    def initialize_parameters(self) -> None:
        raise NotImplementedError

    @property
    def algorithm_name(self) -> str:
        raise NotImplementedError


class BaseWatermark:
    def generate_watermarked_text(self, prompt: str, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def generate_unwatermarked_text(self, prompt: str, *args: Any, **kwargs: Any) -> str:
        encoded_prompt = self.config.generation_tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(
            self.config.device
        )
        encoded_text = self.config.generation_model.generate(**encoded_prompt, **self.config.gen_kwargs)
        return self.config.generation_tokenizer.batch_decode(encoded_text, skip_special_tokens=True)[0]

    def detect_watermark(self, text: str, return_dict: bool = True, *args: Any, **kwargs: Any) -> Union[tuple, dict]:
        raise NotImplementedError


@dataclass
class DataForVisualization:
    decoded_tokens: list[str]
    highlight_values: list[int]


__all__ = [
    "BaseConfig",
    "BaseWatermark",
    "DataForVisualization",
    "TransformersConfig",
    "load_config_file",
]
