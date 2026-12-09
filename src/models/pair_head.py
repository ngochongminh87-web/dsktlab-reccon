"""Bộ phân loại cặp: từ hai véc-tơ phát ngôn ra một logit.

Ghép bốn thành phần rồi cho qua MLP::

    [ h_dich , h_ungvien , |h_dich - h_ungvien| , h_dich * h_ungvien ]

Hiệu tuyệt đối và tích Hadamard là hai cách kinh điển để mạng nhìn thấy quan
hệ giữa hai véc-tơ mà không phải tự học phép trừ và phép nhân từ đầu.

Dùng chung cho CẢ baseline phẳng lẫn mô hình đồ thị: nhờ vậy khi so hai mô
hình, phần đầu ra là y hệt nhau và khác biệt duy nhất là có đồ thị hay không.

Chạy từ gốc repo::

    python -m src.models.pair_head
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

#: Chia nhỏ khi số cặp quá lớn. Hội thoại IEMOCAP dài nhất có 3.799 cặp trong
#: MỘT đồ thị, không cắt được ở mức batch, nên phải cắt ở đây.
SO_CAP_MOI_KHUC = 4096


class PairHead(nn.Module):
    def __init__(self, kich_thuoc: int, an: int | None = None,
                 dropout: float = 0.1) -> None:
        super().__init__()
        an = an or kich_thuoc
        self.mlp = nn.Sequential(
            nn.Linear(4 * kich_thuoc, an),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(an, 1),
        )

    def forward(self, h: Tensor, target_idx: Tensor, cand_idx: Tensor) -> Tensor:
        """h: (N, D) véc-tơ mọi đỉnh. Trả về logit hình (P,)."""
        if target_idx.numel() == 0:
            return h.new_zeros(0)

        n = h.size(0)
        if int(target_idx.max()) >= n or int(cand_idx.max()) >= n:
            raise IndexError(
                f"chỉ mục cặp vượt số đỉnh: max {int(target_idx.max())}, "
                f"{int(cand_idx.max())} trên N={n}"
            )

        cac_khuc = []
        for i in range(0, target_idx.numel(), SO_CAP_MOI_KHUC):
            t = h[target_idx[i:i + SO_CAP_MOI_KHUC]]
            c = h[cand_idx[i:i + SO_CAP_MOI_KHUC]]
            x = torch.cat([t, c, (t - c).abs(), t * c], dim=-1)
            cac_khuc.append(self.mlp(x).squeeze(-1))

        return torch.cat(cac_khuc)


def kiem_tra() -> None:
    torch.manual_seed(0)
    head = PairHead(kich_thuoc=8, dropout=0.0).eval()
    h = torch.randn(5, 8)
    t = torch.tensor([2, 2, 3])
    c = torch.tensor([0, 2, 1])

    with torch.no_grad():
        logit = head(h, t, c)
    assert logit.shape == (3,), logit.shape

    # Cặp (i, i) phải cho cùng một logit với mọi i, vì |h-h|=0 và h*h đối xứng
    # -- không bắt buộc đúng, chỉ kiểm tính xác định: gọi hai lần ra một kết quả.
    with torch.no_grad():
        assert torch.allclose(logit, head(h, t, c))

    # Chỉ mục vượt biên phải báo lỗi, không im lặng.
    try:
        head(h, torch.tensor([99]), torch.tensor([0]))
    except IndexError:
        pass
    else:
        raise AssertionError("chỉ mục vượt biên không báo lỗi")

    # Chia khúc phải cho cùng kết quả với không chia.
    global SO_CAP_MOI_KHUC
    cu = SO_CAP_MOI_KHUC
    t2 = torch.randint(0, 5, (100,))
    c2 = torch.randint(0, 5, (100,))
    with torch.no_grad():
        mot_lan = head(h, t2, c2)
        SO_CAP_MOI_KHUC = 7
        chia_khuc = head(h, t2, c2)
    SO_CAP_MOI_KHUC = cu
    assert torch.allclose(mot_lan, chia_khuc, atol=1e-6), "chia khúc lệch"

    print("kiem_tra(): 4/4 ĐẠT -- hình dạng, tính xác định, chặn biên, chia khúc")


if __name__ == "__main__":
    kiem_tra()
