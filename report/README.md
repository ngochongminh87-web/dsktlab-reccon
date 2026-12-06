# report/ -- khung báo cáo LaTeX

## Biên dịch trên Overleaf

- `Menu > Compiler`: **pdfLaTeX**
- `Menu > Main document`: **main.tex**

Nếu font tiếng Việt lỗi: mở `preamble.tex`, đổi sang khối XeLaTeX đã
chú thích sẵn ở đầu file, và đặt `Compiler: XeLaTeX`.

## Sinh lại bảng và hình

Chạy trên máy, từ gốc repo:

```
python -m src.eda.figures
python -m src.report.make_report_assets
```

Lệnh thứ hai sinh 8 file trong `report/tables/` và copy 7 hình PDF vào
`report/figures/`. Sau đó upload lại hai thư mục đó lên Overleaf.

**Không sửa tay file nào trong `tables/`** -- chúng được sinh từ CSV
trong `results/tables/`. Muốn đổi số thì sửa script hoặc sửa CSV.

## Đổi ngôn ngữ báo cáo VI <-> EN

Sửa đúng một dòng trong `preamble.tex`:

```
\usepackage[english,vietnamese]{babel}   % tiếng Việt là chính
\usepackage[vietnamese,english]{babel}   % tiếng Anh là chính
```

Ngôn ngữ đứng **sau** trong ngoặc vuông là ngôn ngữ chính.

## Trước khi bàn giao

1. Tìm hết `\TODO` -- không được còn chữ đỏ nào trong bản PDF.
2. Thêm `\TODOoff` vào ngay trước `\begin{document}` trong `main.tex`
   để tắt toàn bộ đánh dấu (dùng khi muốn xem bản sạch).
3. Trong `refs.bib`, xoá hết dòng `% KIEM TRA` sau khi đã xác minh.
