# Cố định mọi nguồn ngẫu nhiên

from __future__ import annotations
import os
import random
import numpy as np

SEED_MAC_DINH = 42

def dat_seed(seed: int = SEED_MAC_DINH, tat_bat_dinh: bool = True) -> int:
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
