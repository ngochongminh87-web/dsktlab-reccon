"""Gộp nhiều đồ thị hội thoại thành một batch.

ĐÂY LÀ FILE DỄ SAI NHẤT CỦA CẢ DỰ ÁN, và sai ở đây là lỗi IM LẶNG: mô hình
vẫn chạy, loss vẫn giảm, chỉ có điều nó học trên cặp (câu đích, ứng viên)
thuộc hội thoại khác. Lý do: khi gộp K đồ thị thành một, đỉnh của đồ thị thứ
k phải được dịch lên một lượng bằng tổng số đỉnh của k-1 đồ thị trước nó, và
``edge_index``, ``target_idx``, ``cand_idx`` đều phải dịch theo cùng lượng đó.

Vì vậy phần dịch chỉ mục được tách riêng vào ``gop_chi_muc()``, chỉ dùng
numpy, không cần torch -- nên kiểm được trên máy không có GPU, và hàm
``kiem_tra()`` dưới cùng xác nhận bằng cách truy ngược từ chỉ mục đã dịch về
đúng văn bản gốc.

Chạy từ gốc repo::

    python -m src.training.collate
"""

from __future__ import annotations

import numpy as np

#: Chốt ở M18 từ phân phối độ dài: p95 của DailyDialog là 34 từ, p99 là 50.
MAX_LENGTH = 80


def gop_chi_muc(graphs: list[dict]) -> dict:
    """Gộp phần cấu trúc của nhiều đồ thị. Chỉ numpy, không torch.

    Trả về dict với::

        texts        list[str]      văn bản mọi đỉnh, đã nối phẳng
        speakers     list[str]
        n_nodes      int            tổng số đỉnh
        node_batch   (N,)           đỉnh thứ i thuộc đồ thị số mấy trong batch
        edge_index   (2, E)         đã dịch chỉ mục
        edge_type    (E,)
        edge_dist    (E,)
        target_idx   (P,)           đã dịch chỉ mục
        cand_idx     (P,)           đã dịch chỉ mục
        labels       (P,)
        pair_batch   (P,)           cặp thứ p thuộc đồ thị số mấy
        offsets      (K,)           lượng dịch của từng đồ thị, để truy ngược
        conv_ids     list[str]
    """
    if not graphs:
        raise ValueError("batch rỗng")

    texts: list[str] = []
    speakers: list[str] = []
    node_batch: list[np.ndarray] = []
    edge_index: list[np.ndarray] = []
    edge_type: list[np.ndarray] = []
    edge_dist: list[np.ndarray] = []
    target_idx: list[np.ndarray] = []
    cand_idx: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    pair_batch: list[np.ndarray] = []
    offsets: list[int] = []

    dich = 0
    for k, g in enumerate(graphs):
        n = int(g["n_nodes"])
        offsets.append(dich)

        texts.extend(g["texts"])
        speakers.extend(g["speakers"])
        node_batch.append(np.full(n, k, dtype=np.int64))

        # Dịch cả hai hàng của edge_index cùng một lượng.
        edge_index.append(g["edge_index"] + dich)
        edge_type.append(g["edge_type"])
        edge_dist.append(g["edge_dist"])

        # Dịch chỉ mục cặp CÙNG lượng với đỉnh -- đây là chỗ hay sai.
        target_idx.append(g["target_idx"] + dich)
        cand_idx.append(g["cand_idx"] + dich)
        labels.append(g["labels"])
        pair_batch.append(np.full(len(g["labels"]), k, dtype=np.int64))

        dich += n

    return {
        "texts": texts,
        "speakers": speakers,
        "n_nodes": dich,
        "node_batch": np.concatenate(node_batch),
        "edge_index": np.concatenate(edge_index, axis=1),
        "edge_type": np.concatenate(edge_type),
        "edge_dist": np.concatenate(edge_dist),
        "target_idx": np.concatenate(target_idx),
        "cand_idx": np.concatenate(cand_idx),
        "labels": np.concatenate(labels),
        "pair_batch": np.concatenate(pair_batch),
        "offsets": np.array(offsets, dtype=np.int64),
        "conv_ids": [g["conv_id"] for g in graphs],
    }


def collate_fn(graphs: list[dict], tokenizer=None, max_length: int = MAX_LENGTH):
    """collate_fn cho DataLoader: gộp chỉ mục rồi đổi sang tensor torch.

    ``tokenizer`` là tokenizer của transformers. Truyền None thì batch vẫn
    trả về nhưng không có ``input_ids`` -- dùng khi chỉ muốn kiểm cấu trúc.
    """
    import torch

    b = gop_chi_muc(graphs)

    batch = {
        "n_nodes": b["n_nodes"],
        "node_batch": torch.from_numpy(b["node_batch"]),
        "edge_index": torch.from_numpy(b["edge_index"]),
        "edge_type": torch.from_numpy(b["edge_type"]),
        "edge_dist": torch.from_numpy(b["edge_dist"]),
        "target_idx": torch.from_numpy(b["target_idx"]),
        "cand_idx": torch.from_numpy(b["cand_idx"]),
        "labels": torch.from_numpy(b["labels"]).float(),
        "pair_batch": torch.from_numpy(b["pair_batch"]),
        "conv_ids": b["conv_ids"],
        "texts": b["texts"],
    }

    if tokenizer is not None:
        ma = tokenizer(
            b["texts"],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batch["input_ids"] = ma["input_ids"]
        batch["attention_mask"] = ma["attention_mask"]

    return batch


def kiem_tra() -> None:
    """Năm bất biến của phép gộp, kiểm trên graphs.pkl thật. Không cần torch."""
    from src.training.dataset import BoDuLieuCEE, nhom_batch_theo_cap, tai_do_thi

    graphs = tai_do_thi()
    bo = BoDuLieuCEE(graphs, "dailydialog", "train")
    batches = nhom_batch_theo_cap(bo, so_cap_moi_batch=512)

    tong_cap = 0
    for chi_so in batches:
        nhom = [bo[i] for i in chi_so]
        b = gop_chi_muc(nhom)

        # 1. Tổng số đỉnh và số văn bản phải bằng nhau.
        assert b["n_nodes"] == len(b["texts"]) == len(b["node_batch"])

        # 2. Mọi chỉ mục nằm trong khoảng hợp lệ.
        for khoa in ("target_idx", "cand_idx"):
            assert b[khoa].min() >= 0 and b[khoa].max() < b["n_nodes"], khoa
        assert b["edge_index"].max() < b["n_nodes"]

        # 3. Không cặp nào có ứng viên nằm sau câu đích.
        assert (b["cand_idx"] <= b["target_idx"]).all()

        # 4. Không cạnh nào đi từ tương lai về quá khứ.
        assert (b["edge_index"][0] <= b["edge_index"][1]).all()

        # 5. BẤT BIẾN QUAN TRỌNG NHẤT: truy ngược từ chỉ mục đã dịch phải ra
        #    đúng văn bản của đúng hội thoại gốc.
        for p in range(len(b["labels"])):
            k = int(b["pair_batch"][p])
            dich = int(b["offsets"][k])
            g = nhom[k]
            t = int(b["target_idx"][p]) - dich
            c = int(b["cand_idx"][p]) - dich
            assert b["texts"][int(b["target_idx"][p])] == g["texts"][t]
            assert b["texts"][int(b["cand_idx"][p])] == g["texts"][c]
            assert t == int(g["target_idx"][p - sum(
                len(nhom[q]["labels"]) for q in range(k))])

        tong_cap += len(b["labels"])

    assert tong_cap == bo.so_cap, f"{tong_cap} != {bo.so_cap}"
    print(f"kiem_tra(): 5/5 bất biến ĐẠT trên {len(batches)} batch, "
          f"{tong_cap:,} cặp của dailydialog/train")

    # Kiểm riêng ca nguy hiểm: hội thoại IEMOCAP dài nhất.
    bo_ie = BoDuLieuCEE(graphs, "iemocap", "test")
    lon_nhat = max(range(len(bo_ie)), key=lambda i: bo_ie[i]["n_nodes"])
    b = gop_chi_muc([bo_ie[lon_nhat]])
    print(f"  đồ thị lớn nhất: {b['conv_ids'][0]} -- {b['n_nodes']} đỉnh, "
          f"{b['edge_index'].shape[1]:,} cạnh, {len(b['labels']):,} cặp")

    try:
        import torch  # noqa: F401
    except ImportError:
        print("  (không có torch ở đây -- phần đổi sang tensor chưa kiểm)")
        return
    batch = collate_fn([bo[i] for i in batches[0]])
    print(f"  collate_fn: edge_index {tuple(batch['edge_index'].shape)}, "
          f"labels {tuple(batch['labels'].shape)}, dtype {batch['labels'].dtype}")


if __name__ == "__main__":
    kiem_tra()
