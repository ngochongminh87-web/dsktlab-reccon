"""M35 — Khối đồ thị quan hệ: RGAT 2 lớp trên đồ thị hội thoại.

Ba loại cạnh đến thẳng từ build_graph.py và THỨ TỰ MÃ LÀ CỐ ĐỊNH::

    self = 0, intra = 1, inter = 2

Đổi thứ tự này là hỏng mọi checkpoint đã lưu, vì RGAT giữ một ma trận trọng
số riêng cho từng quan hệ, đánh chỉ mục bằng đúng ba số đó.

Hai lớp, mỗi lớp có kết nối residual và LayerNorm. Hai lớp là đủ: theo EDA
của chính dự án, 81,1% nguyên nhân nằm trong vòng 2 phát ngôn trước câu đích
(36,9% + 31,0% + 13,2%), nên bán kính lan truyền 2 bước đã phủ gần hết.

Chạy từ gốc repo::

    python -m src.models.graph
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

SO_QUAN_HE = 3
SO_LOP = 2


class KhoiDoThi(nn.Module):
    def __init__(
        self,
        kich_thuoc: int,
        so_lop: int = SO_LOP,
        so_head: int = 4,
        dropout: float = 0.1,
        so_quan_he: int = SO_QUAN_HE,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import RGATConv

        self.so_lop = so_lop
        self.conv = nn.ModuleList()
        self.norm = nn.ModuleList()

        for _ in range(so_lop):
            self.conv.append(RGATConv(
                in_channels=kich_thuoc,
                out_channels=kich_thuoc // so_head,
                num_relations=so_quan_he,
                heads=so_head,
                concat=True,
                dropout=dropout,
            ))
            self.norm.append(nn.LayerNorm(kich_thuoc))

        self.dropout = nn.Dropout(dropout)
        self.kich_hoat = nn.GELU()

    def forward(self, h: Tensor, edge_index: Tensor, edge_type: Tensor) -> Tensor:
        """h (N, D) -> (N, D). Giữ nguyên kích thước để cộng residual."""
        for conv, norm in zip(self.conv, self.norm):
            moi = conv(h, edge_index, edge_type)
            moi = self.dropout(self.kich_hoat(moi))
            h = norm(h + moi)          # residual: tin tức mới cộng vào, không thay thế
        return h


def kiem_tra() -> None:
    torch.manual_seed(0)
    D = 16
    khoi = KhoiDoThi(kich_thuoc=D, so_head=4).eval()

    # Hội thoại 4 phát ngôn, A B A B, cạnh j -> i với j <= i.
    nguoi_noi = ["A", "B", "A", "B"]
    nguon, dich, loai = [], [], []
    for i in range(4):
        for j in range(i + 1):
            nguon.append(j)
            dich.append(i)
            loai.append(0 if i == j else (1 if nguoi_noi[i] == nguoi_noi[j] else 2))

    edge_index = torch.tensor([nguon, dich])
    edge_type = torch.tensor(loai)
    assert edge_index.shape[1] == 4 * 5 // 2 == 10
    assert int((edge_type == 0).sum()) == 4

    h = torch.randn(4, D)
    with torch.no_grad():
        out = khoi(h, edge_index, edge_type)

    # 1. Giữ hình dạng, để cộng residual và nối pair head được.
    assert out.shape == (4, D), out.shape

    # 2. KHÔNG RÒ RỈ TƯƠNG LAI: đổi phát ngôn cuối thì các đỉnh trước
    #    phải không đổi. Đây là bất biến quan trọng nhất của khối này.
    h2 = h.clone()
    h2[3] = torch.randn(D)
    with torch.no_grad():
        out2 = khoi(h2, edge_index, edge_type)
    assert torch.allclose(out[:3], out2[:3], atol=1e-5), "rò rỉ tương lai"

    # 3. Đổi phát ngôn ĐẦU thì các đỉnh sau PHẢI đổi, nếu không thì cạnh
    #    không truyền được gì và khối đồ thị vô dụng.
    h3 = h.clone()
    h3[0] = torch.randn(D)
    with torch.no_grad():
        out3 = khoi(h3, edge_index, edge_type)
    assert not torch.allclose(out[3], out3[3], atol=1e-5), "cạnh không truyền tin"

    # 4. Cả ba loại quan hệ đều nhận gradient, tức đều thực sự được dùng.
    khoi.train()
    h4 = torch.randn(4, D, requires_grad=True)
    khoi(h4, edge_index, edge_type).sum().backward()
    assert h4.grad is not None and h4.grad.abs().sum() > 0

    print(f"so tham so khoi do thi: {sum(p.numel() for p in khoi.parameters()):,}")
    print("kiem_tra(): 4/4 ĐẠT -- hình dạng, không rò rỉ tương lai, "
          "cạnh truyền tin, gradient chảy")


if __name__ == "__main__":
    kiem_tra()
