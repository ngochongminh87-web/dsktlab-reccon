from __future__ import annotations
import torch
from torch import Tensor, nn

SO_QUAN_HE = 3
SO_LOP = 2

CAC_KIEU = ("rel_gat", "rgat", "rgcn")


class MotLopQuanHe(nn.Module):
    def __init__(self, vao: int, ra: int, so_quan_he: int,
                 so_head: int, dropout: float) -> None:
        super().__init__()
        from torch_geometric.nn import GATConv

        self.so_quan_he = so_quan_he
        self.conv = nn.ModuleList([
            GATConv(
                in_channels=vao,
                out_channels=ra // so_head,
                heads=so_head,
                concat=True,
                dropout=dropout,
                add_self_loops=False,
            )
            for _ in range(so_quan_he)
        ])

    def forward(self, h: Tensor, edge_index: Tensor, edge_type: Tensor) -> Tensor:
        ra = None
        for r, conv in enumerate(self.conv):
            mat_na = edge_type == r
            if not bool(mat_na.any()):
                continue
            o = conv(h, edge_index[:, mat_na])
            ra = o if ra is None else ra + o
        if ra is None:
            return torch.zeros_like(h)
        return ra

class KhoiDoThi(nn.Module):
    def __init__(self, kich_thuoc: int, so_lop: int = SO_LOP, so_head: int = 4, dropout: float = 0.1, so_quan_he: int = SO_QUAN_HE, kieu: str = "rel_gat",) -> None:
        super().__init__()
        if kieu not in CAC_KIEU:
            raise ValueError(f"kieu={kieu!r} phải thuộc {CAC_KIEU}")
        if kich_thuoc % so_head:
            raise ValueError(f"kich_thuoc {kich_thuoc} phải chia hết cho "
                             f"so_head {so_head}")

        self.kieu = kieu
        self.so_lop = so_lop
        self.conv = nn.ModuleList()
        self.norm = nn.ModuleList()

        for _ in range(so_lop):
            if kieu == "rel_gat":
                lop = MotLopQuanHe(kich_thuoc, kich_thuoc, so_quan_he,
                                   so_head, dropout)
            elif kieu == "rgat":
                from torch_geometric.nn import RGATConv

                lop = RGATConv(kich_thuoc, kich_thuoc // so_head,
                               num_relations=so_quan_he, heads=so_head,
                               concat=True, dropout=dropout)
            else:
                from torch_geometric.nn import RGCNConv

                lop = RGCNConv(kich_thuoc, kich_thuoc,
                               num_relations=so_quan_he)
            self.conv.append(lop)
            self.norm.append(nn.LayerNorm(kich_thuoc))

        self.dropout = nn.Dropout(dropout)
        self.kich_hoat = nn.GELU()

    def forward(self, h: Tensor, edge_index: Tensor, edge_type: Tensor) -> Tensor:
        for conv, norm in zip(self.conv, self.norm):
            if self.kieu == "rel_gat":
                moi = conv(h, edge_index, edge_type)
            else:
                moi = conv(h, edge_index, edge_type)
            moi = self.dropout(self.kich_hoat(moi))
            h = norm(h + moi)
        return h

def _do_thi_mau(nguoi_noi=("A", "B", "A", "B")):
    n = len(nguoi_noi)
    nguon, dich, loai = [], [], []
    for i in range(n):
        for j in range(i + 1):
            nguon.append(j)
            dich.append(i)
            loai.append(0 if i == j else
                        (1 if nguoi_noi[i] == nguoi_noi[j] else 2))
    return (torch.tensor([nguon, dich]), torch.tensor(loai), n)

def kiem_tra() -> None:
    torch.manual_seed(0)
    D = 16
    edge_index, edge_type, n = _do_thi_mau()
    assert edge_index.shape[1] == n * (n + 1) // 2 == 10
    assert int((edge_type == 0).sum()) == n

    khoi = KhoiDoThi(kich_thuoc=D, so_head=4).eval()
    h = torch.randn(n, D)
    with torch.no_grad():
        out = khoi(h, edge_index, edge_type)

    # Giữ hình dạng, để cộng residual và nối pair head được.
    assert out.shape == (n, D), out.shape

    # Tránh rò rỉ trong tương lai: đổi phát ngôn cuối thì các đỉnh trước phải không đổi. Bất biến quan trọng nhất của khối này.
    h2 = h.clone()
    h2[n - 1] = torch.randn(D)
    with torch.no_grad():
        out2 = khoi(h2, edge_index, edge_type)
    assert torch.allclose(out[:n - 1], out2[:n - 1], atol=1e-5), "rò rỉ tương lai"

    # Đổi phát ngôn đầu thì đỉnh cuối phải đổi, nếu không thì cạnh không truyền được gì.
    h3 = h.clone()
    h3[0] = torch.randn(D)
    with torch.no_grad():
        out3 = khoi(h3, edge_index, edge_type)
    assert not torch.allclose(out[n - 1], out3[n - 1], atol=1e-5), \
        "cạnh không truyền tin"

    # 3 quan hệ dùng ba bộ trọng số riêng
    khoi2 = KhoiDoThi(kich_thuoc=D, so_head=4).eval()
    khoi2.load_state_dict(khoi.state_dict())
    with torch.no_grad():
        for p in khoi2.conv[0].conv[2].parameters():
            p.add_(0.5)
        out4 = khoi2(h, edge_index, edge_type)
    assert not torch.allclose(out, out4, atol=1e-5), \
        "trọng số quan hệ inter không ảnh hưởng kết quả"

    # gradient chảy về mọi quan hệ.
    khoi.train()
    h5 = torch.randn(n, D, requires_grad=True)
    khoi(h5, edge_index, edge_type).sum().backward()
    assert h5.grad is not None and h5.grad.abs().sum() > 0
    for r in range(3):
        g = [p.grad for p in khoi.conv[0].conv[r].parameters()
             if p.grad is not None]
        assert g and sum(float(x.abs().sum()) for x in g) > 0, \
            f"quan hệ {r} không nhận gradient"

    # Bộ nhớ
    edge_index_ie, edge_type_ie, n_ie = _do_thi_mau(
        tuple("AB"[i % 2] for i in range(110)))
    assert edge_index_ie.shape[1] == 110 * 111 // 2 == 6105
    khoi_lon = KhoiDoThi(kich_thuoc=768, so_head=4).eval()
    with torch.no_grad():
        o = khoi_lon(torch.randn(110, 768), edge_index_ie, edge_type_ie)
    assert o.shape == (110, 768)

    print(f"so tham so (D=768): "
          f"{sum(p.numel() for p in khoi_lon.parameters()):,}")
    print("kiem_tra(): 6/6 ĐẠT -- hình dạng, không rò rỉ tương lai, cạnh "
          "truyền tin,\n trọng số riêng từng quan hệ, gradient, "
          "đồ thị IEMOCAP lớn nhất")


if __name__ == "__main__":
    kiem_tra()
