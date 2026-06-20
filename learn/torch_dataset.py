import torch
import numpy as np
from torch.utils.data import Dataset
from torch import Tensor

from new_model.encoder import Encoder
from new_model.tokenizer import Tokenizer


class TorchDataset(Dataset):
    def __init__(
        self,
        raw_input: np.ndarray,
        input: np.ndarray,
        target: np.ndarray,
        encoder: Encoder,
        tokenizer: Tokenizer,
        device: torch.device,
    ) -> None:
        self.device = device

        self.raw_input_data: np.ndarray = raw_input
        self.input_data: np.ndarray = input
        self.target_data: np.ndarray = target
        self.encoder: Encoder = encoder

        self.tokenizer: Tokenizer = tokenizer
        self.encoded_targets: Tensor = torch.tensor(list(map(encoder.encode, target)))
        self.weights: dict[int, float] = self._make_weights()

    def _make_weights(self) -> dict[int, float]:
        mapping: dict[tuple[int, int], int] = {
            k: 0 for k, _ in self.encoder._mapping.items()
        }
        counts = 0

        for target_i in self.target_data:
            for target_j in target_i:
                mapping[target_j] += 1
                counts += 1

        mean: float = counts / len(mapping.items())

        weight_mapping: dict[int, float] = {}
        for k, v in mapping.items():
            if v != 0:
                weight_mapping[self.encoder._mapping[k]] = (
                    self.encoder.class_count / v / mean
                )

        return weight_mapping

    def __len__(self) -> int:
        return len(self.input_data)

    def __getitem__(self, idx: int) -> tuple[dict, Tensor | dict[str, Tensor]]:
        tokenized_raw: dict[str, Tensor] = self.tokenizer(self.raw_input_data[idx])
        tokenized: dict[str, Tensor] = self.tokenizer(self.input_data[idx])
        target: Tensor = self.encoded_targets[idx].to(
            dtype=torch.float32, device=self.device
        )

        tokenized_raw: dict[str, Tensor] = {
            k: v.to(dtype=torch.long, device=self.device)
            for k, v in tokenized_raw.items()
        }

        tokenized: dict[str, Tensor] = {
            k: v.to(dtype=torch.long, device=self.device) for k, v in tokenized.items()
        }

        weight: float = 0
        for i, pos in enumerate(iterable=target):
            if pos == 1:
                weight += self.weights[i]

        return tokenized_raw, tokenized, target, weight
