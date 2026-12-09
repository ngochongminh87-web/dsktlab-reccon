"""Cố định mọi nguồn ngẫu nhiên, để hai lần chạy cùng cấu hình cho cùng số.

Dùng ở dòng đầu của mọi script huấn luyện::

    from src.training.seed import dat_seed
    dat_seed(42)
"""

from __future__ import annotations

import os
import random

import numpy as np

SEED_MAC_DINH = 42


def dat_seed(seed: int = SEED_MAC_DINH, tat_bat_dinh: bool = True) -> int:
    """Đặt seed cho random, numpy và torch. Trả lại seed đã dùng.

    ``tat_bat_dinh`` bật chế độ tính toán xác định của cuDNN. Chậm hơn một
    chút nhưng cần thiết: nếu không, hai lần train cùng seed vẫn lệch nhau
    vài phần trăm và không thể so sánh ablation một cách trung thực.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if tat_bat_dinh:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    return seed


if __name__ == "__main__":
    print("seed =", dat_seed())
