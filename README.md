# dsktlab-reccon

Bài entrance test KTLab (Group 3) — hướng 3: Xử lý ngôn ngữ tự nhiên dựa trên đồ thị,
trên bộ dữ liệu **RECCON** (Recognizing Emotion Cause in Conversations).

Repo gồm hai phần việc:

- **Task 1** — Khám phá và phân tích dữ liệu (EDA).
- **Task 2** — Khảo sát phương pháp và chạy thực nghiệm trên subtask *Causal Emotion
  Entailment* (CEE).

## Bài toán

Cho hội thoại `C = [u1, ..., un]` và một câu đích `ut` mang cảm xúc khác `neutral`, với
mỗi ứng viên `uj` có `j <= t` cần dự đoán `y(t,j) ∈ {0,1}`, trong đó `1` nghĩa là `uj`
là nguyên nhân của cảm xúc ở `ut`.

Hai đặc điểm quyết định cách đặt bài toán: `j` có thể bằng `t` (một phát ngôn có thể là
nguyên nhân của chính nó), và nhiều `j` có thể cùng cho `y = 1`. Vì vậy đây là **phân
loại nhị phân độc lập trên từng cặp** với `sigmoid`, không phải bài toán chọn một ứng
viên duy nhất bằng `softmax`.

Phạm vi: chỉ subtask 2 (CEE). Subtask 1 (Causal Span Extraction) không nằm trong repo
này. RECCON-DD dùng để huấn luyện và đánh giá; RECCON-IE **chỉ** dùng làm tập kiểm tra
chuyển miền, không bao giờ dùng để huấn luyện.

## Mô hình

Ba khối nối tiếp:

1. **Bộ mã hoá câu** — RoBERTa-base, mỗi phát ngôn mã hoá độc lập, `max_length = 80`,
   lấy trung bình có mặt nạ trên lớp ẩn cuối (không dùng `pooler_output`).
2. **Đồ thị hội thoại có quan hệ** — 2 lớp, 4 head. Cạnh chỉ nối từ phát ngôn trước tới
   phát ngôn sau nên không rò rỉ thông tin tương lai. Ba loại cạnh: `self`, `intra`
   (cùng người nói), `inter` (khác người nói), mỗi loại một bộ trọng số riêng.
3. **Bộ phân loại cặp** — nhận `[zt ; zc ; |zt - zc| ; zt ⊙ zc]` cộng embedding nhóm
   khoảng cách (5 nhóm, 64 chiều) và embedding quan hệ người nói (3 loại, 32 chiều).

Hàm mất mát `BCEWithLogitsLoss` với `pos_weight = 2.86`, ngưỡng phân loại `logit > 0`.

> **Vì sao không dùng `RGATConv`.** Lớp `RGATConv` của PyTorch Geometric vật hoá một
> tensor trọng số theo từng cạnh. Với đồ thị lớn nhất của RECCON-IE (110 đỉnh, 6.105
> cạnh) nó cần khoảng 14 GB cho một lớp, vượt bộ nhớ của GPU T4. Thay vào đó mỗi loại
> quan hệ dùng một `GATConv` riêng rồi cộng kết quả — tương đương về mặt toán học, nhẹ
> hơn khoảng 760 lần.

## Kết quả

RECCON-DD test, 7.033 cặp sau loại trùng, trung bình 5 seed (42–46):

| Mô hình | Pos.F1 | Neg.F1 | macro F1 |
|---|---|---|---|
| Heuristic (không tham số) | 64,18 | 86,56 | 75,37 |
| Baseline phẳng | 67,68 ± 0,97 | 87,41 ± 0,49 | **77,54 ± 0,68** |
| Mô hình đồ thị | 66,56 ± 0,92 | 86,90 ± 1,01 | 76,73 ± 0,94 |

Chuyển miền sang RECCON-IE (12.122 cặp), không huấn luyện lại:

| Mô hình | macro F1 | Chênh so với DD |
|---|---|---|
| Heuristic | 68,73 | −6,64 |
| Baseline phẳng | 70,38 ± 1,38 | −7,16 |
| Mô hình đồ thị | 66,53 ± 2,07 | −10,20 |

Phát hiện chính nằm ở thí nghiệm loại bỏ thành phần: khối đồ thị và đặc trưng vị trí là
hai cách **thay thế nhau** để đưa cùng một loại thông tin vào mô hình, không phải hai
thành phần bổ sung cho nhau. Khi bộ phân loại cặp chưa biết khoảng cách, khối đồ thị
đóng góp +3,80 điểm; khi đã biết, đóng góp còn −0,58, nằm trong nhiễu giữa các seed.

## Cài đặt môi trường

Yêu cầu: Python 3.11 trở lên (đã kiểm thử trên 3.13.9), Git.

```bash
git clone https://github.com/ngochongminh87-web/dsktlab-reccon.git
cd dsktlab-reccon

python -m venv .venv
source .venv/Scripts/activate     # Windows (Git Bash)
# .venv\Scripts\Activate.ps1      # Windows (PowerShell)
# source .venv/bin/activate       # Linux / macOS

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Kiểm tra môi trường:

```bash
python check_env.py
```

Lệnh này in phiên bản `torch`, `torch_geometric`, `transformers`, chạy thử một lớp
`RGCNConv` và tải `roberta-base`. Chạy sạch nghĩa là môi trường đã sẵn sàng.

`requirements.txt` ghi 10 gói trực tiếp; `requirements-lock.txt` là bản `pip freeze`
đầy đủ dùng khi cần tái lập chính xác.

> Bản PyTorch CPU là đủ cho máy cá nhân: toàn bộ phần huấn luyện chạy trên Kaggle, máy
> cá nhân chỉ dùng để viết code, chạy EDA và phân tích kết quả.

## Chuẩn bị dữ liệu

Thư mục `data/raw/RECCON/` trong repo **chỉ chứa phần nhẹ**: tài liệu, mã nguồn gốc và
`data/original_annotation/` (5,3 MB).

Hai thư mục dữ liệu đã tiền xử lý **không được đưa vào Git** vì tổng dung lượng 476 MB:

| Thư mục | Dung lượng | Nội dung |
|---|---|---|
| `data/raw/RECCON/data/subtask1/` | 304 MB | Causal Span Extraction, định dạng QA kiểu SQuAD, 3 fold |
| `data/raw/RECCON/data/subtask2/` | 172 MB | Causal Emotion Entailment, định dạng CSV, 3 fold |

Lấy về từ repo gốc của nhóm tác giả:

```bash
git clone https://github.com/declare-lab/RECCON.git /tmp/RECCON_src
cp -r /tmp/RECCON_src/data/subtask1 data/raw/RECCON/data/
cp -r /tmp/RECCON_src/data/subtask2 data/raw/RECCON/data/
rm -rf /tmp/RECCON_src
```

Kiểm tra đã lấy đủ:

```bash
find data/raw/RECCON/data/subtask1 data/raw/RECCON/data/subtask2 -type f | wc -l   # kỳ vọng 48
```

## Hướng dẫn chạy

Mọi lệnh chạy **từ thư mục gốc của repo** và chạy dưới dạng module (`python -m ...`),
vì các module nhập nhau qua gói `src`. Chạy trực tiếp `python src/.../x.py` sẽ lỗi
`ModuleNotFoundError`.

### Bước 1 — Dựng tập cặp và đồ thị

```bash
python -m src.data.build_pairs     # -> data/processed/pairs.csv   (8,5 MB)
python -m src.data.build_graph     # -> data/processed/graphs.pkl  (5,2 MB)
python -m src.data.check_pairs     # kiểm tính hợp lệ, không ghi file
```

`build_pairs.py` sinh ứng viên theo quy tắc `turn <= turn của câu đích`, loại các câu
đích chỉ có nguyên nhân tiềm ẩn, rồi loại trùng theo khoá
`(conv_id, target_turn, cand_turn)`. Kết quả kỳ vọng: 47.465 cặp, gồm DD train 27.159,
DD valid 1.151, DD test 7.033, IE test 12.122.

### Bước 2 — EDA

```bash
python -m src.eda.stats_scale      # -> results/tables/scale.csv
python -m src.eda.stats_labels     # -> labels.csv, cause_types.csv
python -m src.eda.stats_length     # -> length.csv
python -m src.eda.stats_speaker    # -> speaker_relation.csv, n_causes.csv
python -m src.eda.stats_quality    # -> quality.csv
python -m src.eda.figures          # -> distance.csv + results/figures/*.pdf (7 hình)
python -m src.eda.stats            # in phân bố khoảng cách ra màn hình (tuỳ chọn)
python -m src.eda.show_one_dialogue   # in một hội thoại mẫu kèm nhãn
```

### Bước 3 — Kiểm thử

```bash
pytest tests/test_graph.py         # kỳ vọng 13 passed
```

Các module sau còn có bộ tự kiểm chạy trực tiếp, in `ĐẠT` hoặc `SAI` cho từng bất biến:

```bash
python -m src.evaluation.metrics
python -m src.training.dataset
python -m src.training.collate
python -m src.models.encoder
python -m src.models.graph
python -m src.models.pair_head
python -m src.models.cee_model
```

### Bước 4 — Baseline không tham số

```bash
python -m src.evaluation.baseline_heuristic
```

Ghi `experiments/runs/heuristic/` gồm `metrics.json` và ba tệp dự đoán. Kỳ vọng macro F1
75,37 trên DD test.

### Bước 5 — Huấn luyện

Cần GPU. Trên máy không có GPU, dùng `notebooks/99_kaggle_train.ipynb` (xem mục Kaggle
bên dưới).

```bash
python -m src.training.train --model graph --seed 42 --eval-ie
```

Các tham số dòng lệnh chính:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--model` | `flat` | `flat`, `graph`, `no_gnn`, `merge_speaker` |
| `--gnn` | `rel_gat` | `rel_gat`, `rgat`, `rgcn` |
| `--no-pair-feats` | tắt | Bỏ embedding khoảng cách và quan hệ ở bộ phân loại cặp |
| `--eval-ie` | tắt | Đánh giá thêm trên RECCON-IE |
| `--seed` | 42 | Seed ngẫu nhiên |
| `--epochs` | 5 | Số epoch |
| `--batch-pairs` | 512 | Gom batch theo số cặp, không theo số hội thoại |
| `--pos-weight` | tự tính | Mặc định lấy từ tập train |
| `--keep-ckpt` | tắt | Giữ `best.pt` thay vì xoá sau khi đánh giá |
| `--smoke` | tắt | Chạy 2 batch để kiểm code, không dùng để lấy kết quả |
| `--data-root` | `data/processed` | Đổi khi chạy trên Kaggle |

Mỗi lượt ghi một thư mục trong `experiments/runs/<model>_seed<N>/` gồm `config.json`,
`metrics.json`, `train.log` và các tệp dự đoán.

Toàn bộ thực nghiệm của báo cáo là **40 lượt**: 4 cấu hình × 5 seed × 2 điều kiện (có và
không có `--no-pair-feats`), cộng lại 16.094,9 giây tức 4,47 giờ GPU trên Tesla T4.

### Bước 6 — Tổng hợp và phân tích lỗi

```bash
python -m src.evaluation.aggregate          # -> results/tables/ket_qua.csv, ket_qua.tex
python -m src.evaluation.aggregate_ie       # -> results/tables/ket_qua_ie.csv
python -m src.evaluation.error_analysis experiments/runs/graph_seed42 --ten graph
python -m src.evaluation.error_analysis experiments/runs/flat_seed42  --ten flat
```

`error_analysis.py` ghi 5 tệp CSV cho mỗi mô hình: lát cắt theo khoảng cách, theo quan hệ
người nói, theo cảm xúc, theo số nguyên nhân, và danh sách các ca sai tự tin nhất.

> **Cẩn thận với tham số `--ten`.** Nó chỉ quyết định **tên tệp đầu ra**, còn dữ liệu lấy
> từ thư mục run truyền vào. Chạy nhầm cùng một thư mục run với hai giá trị `--ten` khác
> nhau sẽ tạo ra hai tệp tên khác nhau nhưng nội dung giống hệt. Kiểm nhanh:
> ```bash
> python -c "import hashlib;p='results/tables/%s_emotion.csv';print(hashlib.md5(open(p%'flat','rb').read()).hexdigest()==hashlib.md5(open(p%'graph','rb').read()).hexdigest())"
> ```
> Kết quả phải là `False`.

## Chạy trên Kaggle

`notebooks/99_kaggle_train.ipynb` chạy được ở chế độ *Save & Run All (Commit)*. Mười một
ô theo thứ tự: cài `torch-geometric`, clone repo, tạo symlink dữ liệu, chạy thử một lượt
smoke, chạy heuristic, chạy toàn bộ 25 lượt có resume, dọn thư mục smoke, tổng hợp, phân
tích lỗi, nén kết quả.

Hai điều dễ sai:

- **Clone lại thì phải chạy lại ô symlink.** Symlink nằm trong thư mục clone, nên `rm -rf`
  rồi clone lại sẽ xoá mất chúng và `graphs.pkl` sẽ không tìm thấy.
- **Phiên khởi động lại thì mất `pip install`.** Ô 1 có bước kiểm chứng bằng
  `subprocess` vì `train.py` chạy qua `!python -m`, không dùng chung tiến trình với
  notebook.

Kết quả tải về đặt vào `experiments/runs/` và `results/tables/` là chạy tiếp được.

## Tái lập kết quả

- Seed cố định qua `src/training/seed.py`: đặt `PYTHONHASHSEED`, `random`, `numpy`,
  `torch`, và bật chế độ xác định của cuDNN.
- Mọi con số trong báo cáo được báo cáo dưới dạng trung bình ± độ lệch chuẩn trên 5 seed,
  trừ baseline heuristic vốn không có tham số nên chỉ có một kết quả.
- Checkpoint chọn theo macro F1 cao nhất trên tập valid, sau đó đánh giá **một lần duy
  nhất** trên tập test.
- **Mã loại cạnh là cố định**: `self=0`, `intra=1`, `inter=2`. Đổi thứ tự này sẽ làm mọi
  checkpoint đã lưu trở nên vô nghĩa.
- `experiments/runs/*/best.pt` không được đưa vào Git (xem `.gitignore`).

### Con số trong báo cáo lấy từ đâu

| Nội dung | Tệp |
|---|---|
| Quy mô dữ liệu | `results/tables/scale.csv` |
| Phân bố cảm xúc, loại nguyên nhân | `labels.csv`, `cause_types.csv` |
| Khoảng cách nguyên nhân | `distance.csv` (do `figures.py` sinh) |
| Quan hệ người nói, số nguyên nhân | `speaker_relation.csv`, `n_causes.csv` |
| Độ dài câu và hội thoại | `length.csv` |
| Mất cân bằng nhãn, `pos_weight` | `quality.csv` |
| Kết quả chính và ablation | `ket_qua.csv` |
| Kết quả chuyển miền | `ket_qua_ie.csv` |
| Lát cắt lỗi | `{flat,graph}_{nhom_kc,relation,emotion,nhom_so_nn,ca_sai}.csv` |
| Thời gian huấn luyện | trường `lich_su` trong `experiments/runs/*/metrics.json` |

## Những điều cần biết về dữ liệu

**Nhãn cảm xúc chưa chuẩn hoá.** Tệp JSON gốc có song song `happiness` / `happy` /
`happines`, `sadness` / `sad`, `anger` / `angry`, `surprise` / `surprised`. Phải chạy
`src/data/normalize.py` trước mọi thống kê, nếu không số liệu sẽ lệch so với bài báo gốc.

**Ký hiệu `'b'`.** 477 ô trong trường `expanded emotion cause evidence` là chuỗi `"b"`
thay vì chỉ số lượt, đánh dấu nguyên nhân không xuất hiện trong hội thoại. Chỉ lộ ra khi
ép kiểu số tường minh. 209 phát ngôn chỉ có nguyên nhân tiềm ẩn bị loại khỏi CEE, theo
§6.1 của bài báo gốc.

**Ba fold không phải cross-validation.** Chúng có cùng tập nhãn dương và chỉ khác nhau ở
chiến lược sinh nhãn âm. Gộp ba fold sẽ nhân ba số mẫu dương. Repo này dùng fold 1.

**Tệp subtask 2 ở mức đoạn.** Một cặp phát ngôn có thể lặp nhiều dòng nếu ứng viên chứa
nhiều đoạn nguyên nhân. Phải loại trùng theo `(conv_id, target_turn, cand_turn)` trước
khi huấn luyện và trước khi đánh giá.

**Hai biến thể ngữ cảnh của cùng một fold không trùng nhau.** Với fold 1 train,
`without_context` có 27.917 dòng và 7.271 dòng dương, còn `with_context` có 27.915 dòng
và 7.269 dòng dương. Hai cặp chênh lệch là `tr_2313` (câu đích lượt 2, nguyên nhân lượt
3) và `tr_5961` (câu đích lượt 7, nguyên nhân lượt 9) — cả hai có nguyên nhân nằm **sau**
câu đích nên không hợp lệ theo phát biểu bài toán, và bị quy tắc sinh ứng viên loại đi
một cách tự nhiên.

Đối chiếu đầy đủ cho fold 1 train, không còn số dư:

```
27.917 dòng ở mức đoạn
−   242  dòng trùng của 237 cặp có nhiều đoạn
= 27.675 cặp phân biệt
−     2  cặp dương có nguyên nhân nằm sau câu đích
−   514  cặp âm thuộc 163 câu đích chỉ có nguyên nhân tiềm ẩn
= 27.159 cặp
```

## Hạn chế đã biết

- Ngưỡng phân loại cố định ở `logit > 0` trong khi `pos_weight` bằng 2,86; hai lựa chọn
  này không khớp nhau và gây dự đoán thừa 17–24% số cặp dương. Chưa quét ngưỡng trên tập
  valid.
- Khối đồ thị chỉ biết loại cạnh, chưa mã hoá khoảng cách; khoảng cách chỉ vào ở bộ phân
  loại cặp.
- Chỉ huấn luyện trên fold 1, chưa đánh giá ảnh hưởng của chiến lược sinh mẫu âm ở fold 2
  và fold 3.
- Không có tìm kiếm siêu tham số; mọi cấu hình dùng chung một bộ và chạy 5 epoch.

## Cấu trúc thư mục

```
dsktlab-reccon/
├── check_env.py                  kiểm môi trường
├── pytest.ini
├── requirements.txt              10 gói trực tiếp
├── requirements-lock.txt         bản pip freeze đầy đủ
├── data/
│   ├── raw/RECCON/               dữ liệu gốc
│   └── processed/                pairs.csv, graphs.pkl
├── src/
│   ├── data/
│   │   ├── paths.py              mọi đường dẫn tập trung ở đây
│   │   ├── normalize.py          chuẩn hoá nhãn cảm xúc
│   │   ├── load_annotation.py    đọc original_annotation/*.json
│   │   ├── load_subtask2.py      đọc subtask2/*.csv, gộp đoạn về mức cặp
│   │   ├── build_pairs.py        sinh tập cặp -> pairs.csv
│   │   ├── build_graph.py        dựng đồ thị hội thoại -> graphs.pkl
│   │   └── check_pairs.py        kiểm tính hợp lệ của tập cặp
│   ├── eda/                      thống kê và hình cho Task 1
│   ├── models/
│   │   ├── encoder.py            RoBERTa + mean pooling
│   │   ├── graph.py              khối đồ thị quan hệ
│   │   ├── pair_head.py          bộ phân loại cặp
│   │   ├── baseline_flat.py      baseline không đồ thị
│   │   └── cee_model.py          mô hình đầy đủ
│   ├── training/
│   │   ├── seed.py               cố định seed
│   │   ├── dataset.py            tập dữ liệu, gom batch theo số cặp
│   │   ├── collate.py            gộp đồ thị, dịch chỉ số
│   │   └── train.py              vòng huấn luyện
│   └── evaluation/
│       ├── metrics.py            Pos.F1, Neg.F1, macro F1
│       ├── baseline_heuristic.py baseline không tham số
│       ├── aggregate.py          tổng hợp kết quả trên RECCON-DD
│       ├── aggregate_ie.py       tổng hợp kết quả chuyển miền
│       └── error_analysis.py     các lát cắt lỗi
├── tests/test_graph.py           13 test
├── notebooks/99_kaggle_train.ipynb
├── experiments/runs/             kết quả từng lượt chạy
├── results/tables/               CSV số liệu
├── results/figures/              hình PDF
└── report/                       báo cáo (bản LaTeX đặt trên Overleaf)
```

## Nguồn

- Poria et al. (2021). *Recognizing Emotion Cause in Conversations*. Cognitive Computation
  13(5):1317–1332. Bản preprint: [arXiv:2012.11820](https://arxiv.org/abs/2012.11820)
- Mã nguồn và dữ liệu gốc: [declare-lab/RECCON](https://github.com/declare-lab/RECCON)
- Bộ dữ liệu nền: DailyDialog (Li et al., IJCNLP 2017) và IEMOCAP (Busso et al., LREC 2008)

Dữ liệu RECCON thuộc về nhóm tác giả gốc và được dùng ở đây cho mục đích học tập.
