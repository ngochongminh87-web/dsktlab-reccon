# Bộ phân loại cặp: từ hai vector phát ngôn ra một logit.
#
# Ngoài hai vector câu, head còn nhận KHOANG CACH và QUAN HE NGUOI NOI của
# cặp. Không có hai thông tin này thì mô hình không thể biết câu ứng viên
# nằm cách câu đích bao xa, trong khi theo EDA mục 3.6 có 36,9% nguyên nhân
# ở khoảng cách 0 và 31,0% ở khoảng cách 1 -- đó là tín hiệu mạnh nhất của
# bộ dữ liệu, và là toàn bộ sức mạnh của baseline heuristic (75,37).
#
# Đồ thị KHÔNG thay được thông tin này: đồ thị nối đầy đủ mọi phát ngôn quá
# khứ với câu đích, nên sau một lớp mọi ứng viên đều là láng giềng trực
# tiếp, và số bước truyền tin không mã hoá khoảng cách phát ngôn.

from __future__ import annotations
import torch
from torch import Tensor, nn

# Chia nhỏ khi số cặp quá lớn
SO_CAP_MOI_KHUC = 4096

# Nhóm khoảng cách: 0, 1, 2, 3, >=4 -- khớp đúng cách trình bày ở mục 3.6.
SO_NHOM_KHOANG_CACH = 5

# self=0, intra=1, inter=2, cùng mã với loại cạnh trong build_graph.py
SO_QUAN_HE = 3


def nhom_khoang_cach(d: Tensor) -> Tensor:
    return d.clamp(min=0, max=SO_NHOM_KHOANG_CACH - 1)


class PairHead(nn.Module):
    def __init__(self, kich_thuoc: int, an: int | None = None,
                 dropout: float = 0.1, dung_dac_trung_cap: bool = True,
                 chieu_kc: int = 64, chieu_qh: int = 32) -> None:
        super().__init__()
        an = an or kich_thuoc
        self.dung_dac_trung_cap = dung_dac_trung_cap

        vao = 4 * kich_thuoc
        if dung_dac_trung_cap:
            self.emb_kc = nn.Embedding(SO_NHOM_KHOANG_CACH, chieu_kc)
            self.emb_qh = nn.Embedding(SO_QUAN_HE, chieu_qh)
            vao += chieu_kc + chieu_qh

        self.mlp = nn.Sequential(
            nn.Linear(vao, an),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(an, 1),
        )

    def forward(self, h: Tensor, target_idx: Tensor, cand_idx: Tensor,
                pair_dist: Tensor | None = None,
                pair_rel: Tensor | None = None) -> Tensor:
        if target_idx.numel() == 0:
            return h.new_zeros(0)

        n = h.size(0)
        if int(target_idx.max()) >= n or int(cand_idx.max()) >= n:
            raise IndexError(
                f"chỉ mục cặp vượt số đỉnh: max {int(target_idx.max())}, "
                f"{int(cand_idx.max())} trên N={n}"
            )

        # Báo lỗi to, không im lặng bỏ qua: thiếu đặc trưng cặp là đúng lỗi
        # đã làm MỐC KIỂM TRA 1 thất bại lần đầu.
        if self.dung_dac_trung_cap and (pair_dist is None or pair_rel is None):
            raise ValueError(
                "PairHead được tạo với dung_dac_trung_cap=True nhưng không "
                "nhận pair_dist/pair_rel. Batch phải có hai khoá này."
            )

        cac_khuc = []
        for i in range(0, target_idx.numel(), SO_CAP_MOI_KHUC):
            lat = slice(i, i + SO_CAP_MOI_KHUC)
            t = h[target_idx[lat]]
            c = h[cand_idx[lat]]
            x = [t, c, (t - c).abs(), t * c]
            if self.dung_dac_trung_cap:
                x.append(self.emb_kc(nhom_khoang_cach(pair_dist[lat])))
                x.append(self.emb_qh(pair_rel[lat]))
            cac_khuc.append(self.mlp(torch.cat(x, dim=-1)).squeeze(-1))

        return torch.cat(cac_khuc)


def kiem_tra() -> None:
    torch.manual_seed(0)
    h = torch.randn(5, 8)
    t = torch.tensor([2, 2, 3])
    c = torch.tensor([0, 2, 1])
    d = torch.tensor([2, 0, 1])
    r = torch.tensor([1, 0, 2])

    head = PairHead(kich_thuoc=8, dropout=0.0).eval()
    with torch.no_grad():
        logit = head(h, t, c, d, r)
    assert logit.shape == (3,), logit.shape
    with torch.no_grad():
        assert torch.allclose(logit, head(h, t, c, d, r))

    # Thiếu đặc trưng cặp phải báo lỗi, không im lặng chạy tiếp.
    try:
        head(h, t, c)
    except ValueError:
        pass
    else:
        raise AssertionError("thiếu pair_dist mà không báo lỗi")

    # Chỉ mục vượt biên phải báo lỗi.
    try:
        head(h, torch.tensor([99]), torch.tensor([0]), d[:1], r[:1])
    except IndexError:
        pass
    else:
        raise AssertionError("chỉ mục vượt biên không báo lỗi")

    # ĐỔI KHOẢNG CÁCH PHẢI ĐỔI KẾT QUẢ. Đây là bất biến bắt được đúng lỗi
    # đã làm MỐC KIỂM TRA 1 thất bại: head bỏ qua khoảng cách.
    with torch.no_grad():
        khac = head(h, t, c, torch.tensor([4, 0, 1]), r)
    assert not torch.allclose(logit, khac), "khoảng cách không ảnh hưởng logit"

    # Đổi quan hệ người nói cũng phải đổi kết quả.
    with torch.no_grad():
        khac2 = head(h, t, c, d, torch.tensor([2, 0, 1]))
    assert not torch.allclose(logit, khac2), "quan hệ không ảnh hưởng logit"

    # Nhóm khoảng cách: mọi d >= 4 phải vào cùng một nhóm.
    assert torch.equal(nhom_khoang_cach(torch.tensor([0, 1, 2, 3, 4, 9, 28])),
                       torch.tensor([0, 1, 2, 3, 4, 4, 4]))

    # Chia khúc phải cho cùng kết quả với không chia.
    global SO_CAP_MOI_KHUC
    cu = SO_CAP_MOI_KHUC
    t2 = torch.randint(0, 5, (100,))
    c2 = torch.randint(0, 5, (100,))
    d2 = torch.randint(0, 6, (100,))
    r2 = torch.randint(0, 3, (100,))
    with torch.no_grad():
        mot_lan = head(h, t2, c2, d2, r2)
        SO_CAP_MOI_KHUC = 7
        chia_khuc = head(h, t2, c2, d2, r2)
    SO_CAP_MOI_KHUC = cu
    assert torch.allclose(mot_lan, chia_khuc, atol=1e-6), "chia khúc lệch"

    # Bản ablation không dùng đặc trưng cặp vẫn chạy.
    head0 = PairHead(kich_thuoc=8, dropout=0.0, dung_dac_trung_cap=False).eval()
    with torch.no_grad():
        assert head0(h, t, c).shape == (3,)

    print("kiem_tra(): 8/8 ĐẠT -- hình dạng, xác định, chặn thiếu đặc trưng,")
    print("            chặn biên, khoảng cách và quan hệ có tác dụng,")
    print("            gộp nhóm >=4, chia khúc, bản ablation")


if __name__ == "__main__":
    kiem_tra()
