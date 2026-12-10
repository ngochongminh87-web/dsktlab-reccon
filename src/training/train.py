# Vòng lặp huấn luyện, dùng chung cho baseline phẳng và mô hình đồ thị.

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from src.data.paths import PROCESSED_DIR, RUNS_DIR
from src.evaluation.metrics import dong_mot_hang, tinh_metric
from src.training.collate import MAX_LENGTH, collate_fn
from src.training.dataset import BoDuLieuCEE, nhom_batch_theo_cap, tai_do_thi
from src.training.seed import dat_seed


def tham_so():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="flat", choices=[
        "flat", # baseline phang
        "graph", # mo hinh day du, RGAT 3 loai canh
        "no_gnn", #ablation M41: bo khoi GNN
        "merge_speaker", # ablation: gop intra va inter
    ])
    p.add_argument("--graph-layers", type=int, default=2)
    p.add_argument("--graph-heads", type=int, default=4)
    p.add_argument("--no-pair-feats", action="store_true",
                   help="bo khoang cach va quan he nguoi noi khoi "
                        "pair head -- ablation thay cho M42")
    p.add_argument("--gnn", default="rel_gat",
                   choices=["rel_gat", "rgat", "rgcn"],
                   help="rel_gat: GAT rieng tung quan he (mac dinh, nhe). "
                        "rgat: RGATConv cua PyG, OOM tren T4. rgcn: RGCNConv.")
    p.add_argument("--data-root", default=None,
                   help="thư mục chứa graphs.pkl; mặc định data/processed")
    p.add_argument("--out", default=None)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--batch-pairs", type=int, default=512)
    p.add_argument("--max-length", type=int, default=MAX_LENGTH)
    p.add_argument("--pos-weight", type=float, default=None,
                   help="mặc định tính từ chính tập train")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-ie", action="store_true",
                   help="danh gia chuyen mien tren RECCON-IE (M43)")
    p.add_argument("--keep-ckpt", action="store_true",
                   help="giu best.pt. Mac dinh xoa sau khi xong vi "
                        "moi file 500 MB, 25 run la 12 GB")
    p.add_argument("--smoke", action="store_true", help="2 batch train, 1 batch eval -- chỉ để kiểm code")
    return p.parse_args()


def ghi(duong_dan: Path, dong: str) -> None:
    print(dong, flush=True)
    with duong_dan.open("a", encoding="utf-8") as f:
        f.write(dong + "\n")


def _sieu_du_lieu(g: dict) -> list[dict]:
    ra = []
    for p in range(len(g["labels"])):
        t = int(g["target_idx"][p])
        c = int(g["cand_idx"][p])
        if t == c:
            quan_he = "self"
        elif g["speakers"][t] == g["speakers"][c]:
            quan_he = "intra"
        else:
            quan_he = "inter"
        ra.append({
            "conv_id": g["conv_id"],
            "target_turn": int(g["turns"][t]),
            "cand_turn": int(g["turns"][c]),
            "distance": int(g["turns"][t]) - int(g["turns"][c]),
            "relation": quan_he,
            "emotion": g["emotions"][t],
            "n_nodes": int(g["n_nodes"]),
        })
    return ra


@torch.no_grad()
def danh_gia(mo, bo, batches, tok, thiet_bi, max_length, gioi_han=None):
    mo.eval()
    logits, nhan, sieu = [], [], []
    for k, chi_so in enumerate(batches):
        if gioi_han is not None and k >= gioi_han:
            break
        nhom = [bo[i] for i in chi_so]
        b = collate_fn(nhom, tok, max_length)
        b = {k2: (v.to(thiet_bi) if torch.is_tensor(v) else v)
             for k2, v in b.items()}
        logits.append(mo(b).float().cpu())
        nhan.append(b["labels"].cpu())
        for g in nhom:
            sieu.extend(_sieu_du_lieu(g))

    logit = torch.cat(logits).numpy()
    y = torch.cat(nhan).numpy().astype(int)

    bang = pd.DataFrame(sieu)
    if len(bang) != len(y):
        raise ValueError(
            f"sieu du lieu {len(bang)} dong nhung co {len(y)} cap -- lech")
    bang["label"] = y
    bang["logit"] = logit
    bang["pred"] = (logit > 0).astype(int)

    return tinh_metric(y, bang["pred"]), bang


def main() -> None:
    a = tham_so()
    dat_seed(a.seed)

    goc = Path(a.data_root) if a.data_root else PROCESSED_DIR
    ra = Path(a.out) if a.out else (RUNS_DIR / f"{a.model}_seed{a.seed}")
    ra.mkdir(parents=True, exist_ok=True)
    log = ra / "train.log"

    thiet_bi = "cuda" if torch.cuda.is_available() else "cpu"
    ghi(log, f"thiết bị: {thiet_bi} | torch {torch.__version__}")

    graphs = tai_do_thi(goc / "graphs.pkl")
    bo_train = BoDuLieuCEE(graphs, "dailydialog", "train")
    bo_valid = BoDuLieuCEE(graphs, "dailydialog", "valid")
    bo_test = BoDuLieuCEE(graphs, "dailydialog", "test")
    for bo in (bo_train, bo_valid, bo_test):
        ghi(log, f"  {bo}")

    pos_weight = a.pos_weight if a.pos_weight is not None else bo_train.pos_weight()
    ghi(log, f"pos_weight = {pos_weight:.4f}")

    from transformers import AutoTokenizer
    from src.models.encoder import TEN_MO_HINH

    tok = AutoTokenizer.from_pretrained(TEN_MO_HINH)

    dung_dtc = not a.no_pair_feats

    ten_nhan = a.model + ("" if dung_dtc else "_nopos")

    if a.model == "flat":
        from src.models.baseline_flat import BaselineFlat

        mo = BaselineFlat(dropout=a.dropout,
                          dong_bang_encoder=a.freeze_encoder,
                          dung_dac_trung_cap=dung_dtc).to(thiet_bi)
        tong, hoc = mo.so_tham_so()
        sl_tham_so = {"tong": tong, "hoc": hoc}
    else:
        from src.models.cee_model import CEEModel

        mo = CEEModel(
            dropout=a.dropout,
            dong_bang_encoder=a.freeze_encoder,
            dung_do_thi=(a.model != "no_gnn"),
            so_lop_do_thi=a.graph_layers,
            so_head=a.graph_heads,
            gop_canh_nguoi_noi=(a.model == "merge_speaker"),
            kieu_gnn=a.gnn,
            dung_dac_trung_cap=dung_dtc,
        ).to(thiet_bi)
        sl_tham_so = mo.so_tham_so()
        tong, hoc = sl_tham_so["tong"], sl_tham_so["hoc"]

    ghi(log, f"mô hình {ten_nhan} | tham số: {tong / 1e6:.3f} triệu "
             f"(học {hoc / 1e6:.3f} triệu)")
    assert tong < 1_000_000_000

    mat_mat = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=thiet_bi))

    toi_uu = torch.optim.AdamW([
        {"params": mo.encoder.parameters(), "lr": a.lr},
        {"params": mo.head.parameters(), "lr": a.lr_head},
    ], weight_decay=0.01)

    b_valid = nhom_batch_theo_cap(bo_valid, a.batch_pairs)
    b_test = nhom_batch_theo_cap(bo_test, a.batch_pairs)

    with (ra / "config.json").open("w", encoding="utf-8") as f:
        json.dump({**vars(a), "pos_weight": pos_weight,
                   "thiet_bi": thiet_bi, "torch": torch.__version__,
                   "tham_so": sl_tham_so},
                  f, ensure_ascii=False, indent=2)

    tot_nhat = -1.0
    lich_su = []
    so_epoch = 1 if a.smoke else a.epochs

    for epoch in range(1, so_epoch + 1):
        mo.train()
        b_train = nhom_batch_theo_cap(bo_train, a.batch_pairs,
                                      xao_tron=True, seed=a.seed + epoch)
        if a.smoke:
            b_train = b_train[:2]

        t0 = time.time()
        tong_loss = 0.0
        tong_cap = 0
        for chi_so in b_train:
            b = collate_fn([bo_train[i] for i in chi_so], tok, a.max_length)
            b = {k: (v.to(thiet_bi) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            logit = mo(b)
            loss = mat_mat(logit, b["labels"])

            toi_uu.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mo.parameters(), 1.0)
            toi_uu.step()

            so_cap = int(b["labels"].numel())
            tong_loss += float(loss.detach()) * so_cap
            tong_cap += so_cap

        giay = time.time() - t0
        sl, _ = danh_gia(mo, bo_valid, b_valid, tok, thiet_bi,
                         a.max_length, gioi_han=1 if a.smoke else None)
        ghi(log, f"epoch {epoch}  loss {tong_loss / tong_cap:.4f}  "
                 f"{giay:.1f}s  " + dong_mot_hang(sl, "valid"))
        lich_su.append({"epoch": epoch, "giay": giay, **sl})

        if sl["macro_f1"] > tot_nhat:
            tot_nhat = sl["macro_f1"]
            torch.save(mo.state_dict(), ra / "best.pt")
            ghi(log, f"  -> lưu best.pt (valid macro F1 {tot_nhat * 100:.2f})")

    mo.load_state_dict(torch.load(ra / "best.pt", map_location=thiet_bi))
    sl_test, bang_test = danh_gia(mo, bo_test, b_test, tok, thiet_bi,
                                  a.max_length, gioi_han=1 if a.smoke else None)
    ghi(log, "\n" + dong_mot_hang(sl_test, "TEST"))

    ket_qua = {"model": ten_nhan, "seed": a.seed,
               "valid_tot_nhat": tot_nhat, "test": sl_test,
               "lich_su": lich_su}

    # M43 -- chuyen mien DailyDialog sang IEMOCAP. Chi inference, khong train.
    # Mot do thi IE co toi 3.799 cap nen batch_pairs khong chan duoc; PairHead
    # tu chia khuc 4.096 cap.
    if a.eval_ie and not a.smoke:
        bo_ie = BoDuLieuCEE(graphs, "iemocap", "test")
        b_ie = nhom_batch_theo_cap(bo_ie, a.batch_pairs)
        ghi(log, f"  {bo_ie}")
        sl_ie, bang_ie = danh_gia(mo, bo_ie, b_ie, tok, thiet_bi, a.max_length)
        ghi(log, dong_mot_hang(sl_ie, "IE TEST"))
        ket_qua["test_iemocap"] = sl_ie
        bang_ie.to_csv(ra / "predictions_iemocap.csv", index=False,
                       encoding="utf-8")

    with (ra / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(ket_qua, f, ensure_ascii=False, indent=2)

    bang_test.to_csv(ra / "predictions_test.csv", index=False,
                     encoding="utf-8")

    if not a.keep_ckpt:

        (ra / "best.pt").unlink(missing_ok=True)

        ghi(log, "da xoa best.pt (dung --keep-ckpt de giu)")

    ghi(log, f"đã ghi {ra}")
    if a.smoke:
        ghi(log, "CHE DO SMOKE -- số liệu không có ý nghĩa, chỉ kiểm code chạy")


if __name__ == "__main__":
    main()
