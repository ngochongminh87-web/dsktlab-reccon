"""M34 — Bọc RoBERTa, mã hoá mỗi phát ngôn thành một véc-tơ.

Dùng mean pooling trên ``last_hidden_state`` có mặt nạ ``attention_mask``,
KHÔNG dùng ``pooler_output``: khi tải roberta-base, transformers báo
``pooler.dense`` là MISSING, nghĩa là lớp đó được khởi tạo ngẫu nhiên và
không mang thông tin nào.

Cho phép đóng băng encoder để chạy thử nhanh: khi đóng băng, chỉ còn khối đồ
thị và pair head được học, một epoch rẻ hơn nhiều lần.

Chạy từ gốc repo::

    python -m src.models.encoder
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

TEN_MO_HINH = "roberta-base"


def mean_pooling(hidden: Tensor, mask: Tensor) -> Tensor:
    """hidden (N, L, D), mask (N, L) -> (N, D). Bỏ token padding."""
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


class BoMaHoa(nn.Module):
    def __init__(
        self,
        ten_mo_hinh: str = TEN_MO_HINH,
        dropout: float = 0.1,
        dong_bang: bool = False,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(ten_mo_hinh)
        self.kich_thuoc = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.dong_bang = dong_bang

        if dong_bang:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Trả về (N, D): một véc-tơ cho mỗi phát ngôn."""
        if self.dong_bang:
            with torch.no_grad():
                out = self.encoder(input_ids=input_ids,
                                   attention_mask=attention_mask)
            hidden = out.last_hidden_state.detach()
        else:
            hidden = self.encoder(input_ids=input_ids,
                                  attention_mask=attention_mask).last_hidden_state
        return self.dropout(mean_pooling(hidden, attention_mask))


def kiem_tra() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TEN_MO_HINH)
    bo = BoMaHoa().eval()
    cau = ["xin chao", "hom nay troi rat dep va nang", "u"]
    ma = tok(cau, padding=True, truncation=True, max_length=80,
             return_tensors="pt")

    with torch.no_grad():
        h = bo(ma["input_ids"], ma["attention_mask"])
    assert h.shape == (3, 768), h.shape

    # Mean pooling phải bỏ padding: câu ngắn nhất không được bị loãng bởi pad.
    # Kiểm bằng cách mã hoá riêng câu đó, không padding, phải ra gần y hệt.
    ma1 = tok([cau[2]], return_tensors="pt")
    with torch.no_grad():
        h1 = bo(ma1["input_ids"], ma1["attention_mask"])
    assert torch.allclose(h[2], h1[0], atol=1e-4), "padding làm lệch pooling"

    bo_db = BoMaHoa(dong_bang=True)
    hoc = sum(p.numel() for p in bo_db.parameters() if p.requires_grad)
    assert hoc == 0, f"đóng băng mà còn {hoc} tham số học được"

    print(f"kich thuoc an: {bo.kich_thuoc}")
    print("kiem_tra(): 3/3 ĐẠT -- hình dạng, pooling bỏ padding, đóng băng")


if __name__ == "__main__":
    kiem_tra()
