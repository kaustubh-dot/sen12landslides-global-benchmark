"""Query-prescaled attention for mixed-precision temporal pooling."""
import torch
from torch import nn


class QueryScaledAttention(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.temperature = original.temperature
        self.dropout = original.dropout
        self.softmax = original.softmax

    def forward(self, q, k, v, pad_mask=None, return_comp=False):
        attention = torch.matmul((q / self.temperature).unsqueeze(1), k.transpose(1, 2))
        if pad_mask is not None:
            attention = attention.masked_fill(pad_mask.unsqueeze(1), -1e3)
        compatibility = attention
        attention = self.dropout(self.softmax(attention))
        output = torch.matmul(attention, v)
        if return_comp:
            return output, attention, compatibility
        return output, attention


def stabilize_temporal_attention(model):
    original = model.temporal_encoder.attention_heads.attention
    model.temporal_encoder.attention_heads.attention = QueryScaledAttention(original)
    return model
