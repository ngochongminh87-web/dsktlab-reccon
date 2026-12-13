from __future__ import annotations

import csv
import json
import math
from pathlib import Path

GOC = Path(__file__).resolve().parents[2]
THU_MUC_RUN = GOC / "experiments" / "runs"
FILE_RA = GOC / "results" / "tables" / "ket_qua_ie.csv"

CHI_SO = ("pos_f1", "neg_f1", "macro_f1")
SO_CAP_IE = 12122  # so cap sau loai trung cua RECCON-IE test, theo Muc 2.3


def tim_khoi_ie(d):
    """Tra ve (nhan_nguon, khoi_so_lieu) cua RECCON-IE, hoac (None, None)."""
    if isinstance(d, list):
        for muc in d:
            if not isinstance(muc, dict):
                continue
            if str(muc.get("dataset", "")).lower() != "iemocap":
                continue
            if any(c in muc for c in CHI_SO):
                return "iemocap/" + str(muc.get("split", "?")), muc
        return None, None
    if isinstance(d, dict):
        for khoa, gia_tri in d.items():
            if "iemocap" in khoa.lower() and isinstance(gia_tri, dict):
                if any(c in gia_tri for c in CHI_SO):
                    return khoa, gia_tri
    return None, None


def ten_model(d, ten_thu_muc):
    if isinstance(d, dict) and d.get("model"):
        return str(d["model"])
    return ten_thu_muc


def trung_binh_do_lech(gia_tri):
    n = len(gia_tri)
    tb = sum(gia_tri) / n
    if n < 2:
        return tb, 0.0
    phuong_sai = sum((x - tb) ** 2 for x in gia_tri) / (n - 1)
    return tb, math.sqrt(phuong_sai)


def main():
    nhom = {}
    bo_qua = []
    canh_bao = []

    for thu_muc in sorted(p for p in THU_MUC_RUN.iterdir() if p.is_dir()):
        f = thu_muc / "metrics.json"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        nhan, khoi = tim_khoi_ie(d)
        if khoi is None:
            bo_qua.append(thu_muc.name)
            continue
        so_mau = khoi.get("so_mau")
        if so_mau is not None and so_mau != SO_CAP_IE:
            canh_bao.append("{}: so_mau {} thay vi {}".format(thu_muc.name, so_mau, SO_CAP_IE))
        nhom.setdefault(ten_model(d, thu_muc.name), []).append((nhan, khoi))

    if not nhom:
        raise SystemExit("khong tim thay run nao co so lieu RECCON-IE")

    cot = ["model", "so_run"]
    for c in CHI_SO:
        cot += [c + "_tb", c + "_sd"]
    cot += ["so_duong_du_doan_tb", "so_duong_that", "so_mau", "nhan_nguon"]

    FILE_RA.parent.mkdir(parents=True, exist_ok=True)
    with open(FILE_RA, "w", encoding="utf-8", newline="") as fh:
        ghi = csv.writer(fh)
        ghi.writerow(cot)
        for ten in sorted(nhom):
            cac = nhom[ten]
            dau = cac[0][1]
            hang = [ten, len(cac)]
            phan_in = []
            for c in CHI_SO:
                tb, sd = trung_binh_do_lech([100.0 * k[c] for _, k in cac])
                hang += [tb, sd]
                phan_in.append((c, tb, sd))
            duong = [k.get("so_duong_du_doan") for _, k in cac]
            duong = [x for x in duong if x is not None]
            duong_tb = sum(duong) / len(duong) if duong else float("nan")
            hang += [duong_tb, dau.get("so_duong_that"), dau.get("so_mau"), cac[0][0]]
            ghi.writerow(hang)

            mo_ta = "  ".join(
                "{} {:6.2f}".format(c, tb)
                + ("" if len(cac) < 2 else " +- {:4.2f}".format(sd))
                for c, tb, sd in phan_in
            )
            print(
                "{:<10} {} run  {}  duong tb {:7.1f} / {} cap".format(
                    ten, len(cac), mo_ta, duong_tb, dau.get("so_mau")
                )
            )

    if canh_bao:
        print()
        print("CANH BAO so cap khong khop:")
        for c in canh_bao:
            print(" ", c)

    if bo_qua:
        print()
        print("khong co so lieu RECCON-IE ({} run): {}".format(len(bo_qua), ", ".join(bo_qua)))

    print()
    print("da ghi", FILE_RA.relative_to(GOC))


if __name__ == "__main__":
    main()
