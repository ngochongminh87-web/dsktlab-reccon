# Baseline không đồ thị

from __future__ import annotations
import torch
from torch import Tensor, nn
from src.models.pair_head import PairHead

TEN_MO_HINH = "roberta-base"

def mean_pooling(hidden: Tensor, mask: Tensor) -> Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    tong = (hidden * m).sum(dim=1)
    dem = m.sum(dim=1).clamp(min=1e-9)
    return tong / dem

class BaselineFlat(nn.Module):
    def __init__(self, ten_mo_hinh: str = TEN_MO_HINH, dropout: float = 0.1,
                 dong_bang_encoder: bool = False,
                 dung_dac_trung_cap: bool = True) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(ten_mo_hinh)
        kich_thuoc = self.encoder.config.hidden_size

        if dong_bang_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.head = PairHead(kich_thuoc, dropout=dropout,
                             dung_dac_trung_cap=dung_dac_trung_cap)

    def ma_hoa_dinh(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.dropout(mean_pooling(out.last_hidden_state, attention_mask))

    def forward(self, batch: dict) -> Tensor:
        h = self.ma_hoa_dinh(batch["input_ids"], batch["attention_mask"])
        if h.size(0) != batch["n_nodes"]:
            raise ValueError(
                f"mã hoá ra {h.size(0)} đỉnh nhưng batch khai {batch['n_nodes']}"
            )
        return self.head(h, batch["target_idx"], batch["cand_idx"],
                         batch.get("pair_dist"), batch.get("pair_rel"))

    def so_tham_so(self) -> tuple[int, int]:
        tong = sum(p.numel() for p in self.parameters())
        hoc = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return tong, hoc


def kiem_tra() -> None:
    mo = BaselineFlat()
    tong, hoc = mo.so_tham_so()
    print(f"tổng tham số: {tong / 1e6:.3f} triệu (học: {hoc / 1e6:.3f} triệu)")
    assert tong < 1_000_000_000, "vượt ràng buộc 1 tỷ tham số của đề bài"

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TEN_MO_HINH)
    cau = ["xin chao", "hom nay troi dep", "ban co on khong"]
    ma = tok(cau, padding=True, truncation=True, max_length=80,
             return_tensors="pt")

    batch = {
        "input_ids": ma["input_ids"],
        "attention_mask": ma["attention_mask"],
        "n_nodes": 3,
        "target_idx": torch.tensor([2, 2, 1]),
        "cand_idx": torch.tensor([0, 2, 1]),
        "pair_dist": torch.tensor([2, 0, 0]),
        "pair_rel": torch.tensor([1, 0, 0]),
    }

    mo.eval()
    with torch.no_grad():
        logit = mo(batch)
    assert logit.shape == (3,), logit.shape
    print(f"logit: {logit.tolist()}")
    print("kiem_tra(): ĐẠT -- forward chạy, dưới 1 tỷ tham số")


if __name__ == "__main__":
    kiem_tra()
