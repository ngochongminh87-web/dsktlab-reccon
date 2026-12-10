"""M37 — Mô hình đầy đủ: encoder -> khối đồ thị -> bộ phân loại cặp.

Khác baseline phẳng ở ĐÚNG MỘT chỗ: có ``KhoiDoThi`` giữa encoder và pair
head. Đặt ``dung_do_thi=False`` thì mô hình này trùng khít baseline phẳng, nên
ablation M41 "bỏ khối GNN" là so sánh công bằng tuyệt đối, không phải hai
nhánh code khác nhau.

Cờ ``gop_canh_nguoi_noi`` phục vụ ablation M40: gộp intra và inter thành một
loại cạnh duy nhất, giữ nguyên mọi thứ khác.

Chạy từ gốc repo::

    python -m src.models.cee_model
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.encoder import TEN_MO_HINH, BoMaHoa
from src.models.pair_head import PairHead

GIOI_HAN_THAM_SO = 1_000_000_000


class CEEModel(nn.Module):
    def __init__(
        self,
        ten_mo_hinh: str = TEN_MO_HINH,
        dropout: float = 0.1,
        dong_bang_encoder: bool = False,
        dung_do_thi: bool = True,
        so_lop_do_thi: int = 2,
        so_head: int = 4,
        gop_canh_nguoi_noi: bool = False,
        kieu_gnn: str = "rel_gat",
    ) -> None:
        super().__init__()
        self.encoder = BoMaHoa(ten_mo_hinh, dropout, dong_bang_encoder)
        self.dung_do_thi = dung_do_thi
        self.gop_canh_nguoi_noi = gop_canh_nguoi_noi

        if dung_do_thi:
            from src.models.graph import KhoiDoThi

            # Gộp intra và inter thì chỉ còn 2 quan hệ: self và "có nối".
            so_quan_he = 2 if gop_canh_nguoi_noi else 3
            self.do_thi = KhoiDoThi(
                kich_thuoc=self.encoder.kich_thuoc,
                so_lop=so_lop_do_thi,
                so_head=so_head,
                dropout=dropout,
                so_quan_he=so_quan_he,
                kieu=kieu_gnn,
            )
        else:
            self.do_thi = None

        self.head = PairHead(self.encoder.kich_thuoc, dropout=dropout)

    def _loai_canh(self, edge_type: Tensor) -> Tensor:
        if not self.gop_canh_nguoi_noi:
            return edge_type
        # self=0 giữ nguyên; intra=1 và inter=2 cùng về 1.
        return edge_type.clamp(max=1)

    def forward(self, batch: dict) -> Tensor:
        h = self.encoder(batch["input_ids"], batch["attention_mask"])
        if h.size(0) != batch["n_nodes"]:
            raise ValueError(
                f"mã hoá ra {h.size(0)} đỉnh nhưng batch khai {batch['n_nodes']}"
            )

        if self.do_thi is not None:
            h = self.do_thi(h, batch["edge_index"],
                            self._loai_canh(batch["edge_type"]))

        return self.head(h, batch["target_idx"], batch["cand_idx"])

    def so_tham_so(self) -> dict:
        def dem(m):
            return sum(p.numel() for p in m.parameters()) if m is not None else 0

        tong = sum(p.numel() for p in self.parameters())
        return {
            "tong": tong,
            "hoc": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "encoder": dem(self.encoder),
            "do_thi": dem(self.do_thi),
            "head": dem(self.head),
        }


def kiem_tra() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TEN_MO_HINH)
    cau = ["xin chao", "ban the nao", "toi on", "vui qua"]
    ma = tok(cau, padding=True, truncation=True, max_length=80,
             return_tensors="pt")

    nguoi_noi = ["A", "B", "A", "B"]
    nguon, dich, loai = [], [], []
    for i in range(4):
        for j in range(i + 1):
            nguon.append(j)
            dich.append(i)
            loai.append(0 if i == j else (1 if nguoi_noi[i] == nguoi_noi[j] else 2))

    batch = {
        "input_ids": ma["input_ids"],
        "attention_mask": ma["attention_mask"],
        "n_nodes": 4,
        "edge_index": torch.tensor([nguon, dich]),
        "edge_type": torch.tensor(loai),
        "target_idx": torch.tensor([3, 3, 3, 3]),
        "cand_idx": torch.tensor([0, 1, 2, 3]),
    }

    for ten, kw in (
        ("có đồ thị (M38)", {}),
        ("đồ thị RGCN", {"kieu_gnn": "rgcn"}),
        ("không đồ thị (M41)", {"dung_do_thi": False}),
        ("gộp cạnh người nói (M40)", {"gop_canh_nguoi_noi": True}),
    ):
        mo = CEEModel(**kw).eval()
        with torch.no_grad():
            logit = mo(batch)
        assert logit.shape == (4,), logit.shape

        sl = mo.so_tham_so()
        assert sl["tong"] < GIOI_HAN_THAM_SO, "vượt ràng buộc 1 tỷ tham số"
        them = (sl["tong"] - 124_645_632) / 124_645_632 * 100
        print(f"{ten:<26} tổng {sl['tong'] / 1e6:7.3f} triệu  "
              f"(đồ thị {sl['do_thi'] / 1e6:.3f} + head {sl['head'] / 1e6:.3f}, "
              f"thêm {them:+.2f}% so với roberta-base)")

    print("kiem_tra(): 4/4 cấu hình ĐẠT -- forward chạy, dưới 1 tỷ tham số")


if __name__ == "__main__":
    kiem_tra()
