from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from transformers import AutoModel


class FPDKGStudent(nn.Module):
    def __init__(self, model_name: str, *, local_files_only: bool = True) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )
        hidden_size = int(self.encoder.config.hidden_size)
        dropout_prob = float(getattr(self.encoder.config, "hidden_dropout_prob", 0.1))
        self.dropout = nn.Dropout(dropout_prob)
        self.frontier_head = nn.Linear(hidden_size, 1)
        self.candidate_head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        *,
        head: Literal["frontier", "candidate"],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if head not in ("frontier", "candidate"):
            raise ValueError(f"Unknown student head: {head}")
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            inputs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**inputs)
        pooled = self.dropout(outputs.last_hidden_state[:, 0])
        if head == "frontier":
            return self.frontier_head(pooled).squeeze(-1)
        if head == "candidate":
            return self.candidate_head(pooled).squeeze(-1)
        raise AssertionError(head)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
