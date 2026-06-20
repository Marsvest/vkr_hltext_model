from torch import Tensor
from transformers import DebertaV2Tokenizer


class Tokenizer(DebertaV2Tokenizer):
    def __call__(self, text: str) -> Tensor:
        tokenized: dict[str, Tensor] = super().__call__(
            text=text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=128,
        )
        input_ids: Tensor = tokenized

        return input_ids
