"""一个简单的 LSTM 文本分类示例（PyTorch）。"""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    """基于 LSTM 的序列分类模型。"""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.2,
        pad_idx: int | None = None,
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        direction_factor = 2 if bidirectional else 1
        self.classifier = nn.Linear(hidden_dim * direction_factor, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: [batch_size, seq_len] 的 token id 张量。

        返回:
            logits: [batch_size, output_dim]
        """
        emb = self.embedding(x)  # [B, T, E]
        _, (h_n, _) = self.lstm(emb)

        if self.lstm.bidirectional:
            # 取最后一层双向隐藏状态并拼接
            h_last = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            h_last = h_n[-1]

        logits = self.classifier(h_last)
        return logits


def demo() -> None:
    """最小可运行示例。"""
    torch.manual_seed(42)

    vocab_size = 5000
    num_classes = 3
    model = LSTMClassifier(
        vocab_size=vocab_size,
        embed_dim=128,
        hidden_dim=256,
        output_dim=num_classes,
        num_layers=2,
        bidirectional=True,
        dropout=0.3,
        pad_idx=0,
    )

    batch_size, seq_len = 4, 20
    x = torch.randint(1, vocab_size, (batch_size, seq_len))
    y = torch.randint(0, num_classes, (batch_size,))

    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, y)

    loss.backward()
    print("logits shape:", logits.shape)
    print("loss:", float(loss))


if __name__ == "__main__":
    demo()
