from typing import Literal, Tuple
import torch
import torch.nn as nn
from torch import Tensor
from transformers import DebertaV2Model
from transformers.modeling_outputs import BaseModelOutput


class WorkFormatModel(nn.Module):
    def __init__(
        self,
        output_size: int,
        input_size: int = 1024,
        hidden_size: int = 512,
        dropout_rate: float = 0.5,
        freeze_base_model: bool = False,
        pooling_type: Literal["mean", "cls"] = "cls",
    ) -> None:
        super().__init__()
        self.base_model = DebertaV2Model.from_pretrained(
            "microsoft/deberta-v3-large", torch_dtype=torch.float32
        )
        self.pooling_type = pooling_type

        if freeze_base_model:
            for param in self.base_model.parameters():
                param.requires_grad = False

        self.qa_head = nn.Linear(input_size, 2)

        self.classifier = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 2, output_size),
        )
        self.output_activation = nn.Sigmoid()

    def forward(self, input: dict[str, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        input = {k: v.squeeze(dim=1) for k, v in input.items()}

        input_ids = input["input_ids"]
        attention_mask = input.get("attention_mask")
        token_type_ids = input.get("token_type_ids")

        # 1. DeBERTa
        outputs: BaseModelOutput = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = outputs.last_hidden_state

        # 2. QA‑голова → логиты начала/конца
        logits: Tensor = self.qa_head(sequence_output)
        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)

        # 3. Маскируем паддинги (чтобы argmax не выбирал [PAD] токены)
        if attention_mask is not None:
            start_logits = start_logits.masked_fill(attention_mask == 0, -1e4)
            end_logits = end_logits.masked_fill(attention_mask == 0, -1e4)

        start_positions = torch.argmax(start_logits, dim=-1)
        end_positions = torch.argmax(end_logits, dim=-1)

        # 4. Извлекаем эмбеддинги спана по предсказанным позициям
        batch_size, seq_len, _ = sequence_output.shape
        span_embeddings = []
        for i in range(batch_size):
            s = start_positions[i].item()
            e = end_positions[i].item()
            if s > e:
                s, e = e, s
            s = max(0, min(s, seq_len - 1))
            e = max(0, min(e, seq_len - 1))
            span_hidden = sequence_output[i, s : e + 1, :]
            pooled = span_hidden.mean(dim=0)
            span_embeddings.append(pooled)

        span_embeddings = torch.stack(span_embeddings)

        # 5. Классификация
        logits_cls = self.classifier(span_embeddings)
        classification_output = self.output_activation(logits_cls)

        return classification_output
