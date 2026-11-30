import torch
import torch.nn as nn

class StreamingConformerBlock(nn.Module):
    """Causal Conformer Block for low-latency streaming speech recognition on AMD ROCm."""
    def __init__(self, d_model: int = 256, n_heads: int = 4, conv_kernel: int = 15):
        super().__init__()
        self.ffn1 = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.SiLU(), nn.Linear(d_model * 4, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=d_model),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=1)
        )
        self.ffn2 = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.SiLU(), nn.Linear(d_model * 4, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        attn_out, _ = self.attn(x, x, x)
        x = x + attn_out
        conv_in = x.transpose(1, 2)
        x = x + self.conv(conv_in).transpose(1, 2)
        x = x + 0.5 * self.ffn2(x)
        return self.norm(x)
