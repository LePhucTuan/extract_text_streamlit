"""
Trích xuất Mã sản phẩm / Size / Số lượng từ ảnh hàng loạt (Streamlit + RapidOCR).

Chạy:  streamlit run app.py
"""
import io
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from rapidocr_onnxruntime import RapidOCR

# ----------------------------------------------------------------------------
# Regex
# ----------------------------------------------------------------------------
# Mã sản phẩm: "Ms: BB139" -> BB139
CODE_RE = re.compile(r"\bM\s?S\s*[:;.,]?\s*([A-Z]{1,5}\s?\d{1,6})\b", re.I)

# Size: S5, S6... (số)  |  X, L, 3L, XL, XXL, 3XL, M, S... (chữ)
_NUM_SIZE = r"S\s*\d{1,2}"
_LETTER_SIZE = r"\d{0,2}\s?X{1,4}\s?[SML]?|\d{0,2}\s?[SML]"
# Size + dấu "-" + số lượng
SIZE_QTY_RE = re.compile(
    rf"(?<![A-Za-z0-9])({_NUM_SIZE}|{_LETTER_SIZE})\s*[-–—−_~=]\s*(\d{{1,3}})(?!\d)",
    re.I,
)


def normalize_size(raw: str) -> str:
    """S7 -> '7' ; xxl / 3 l -> 'XXL' / '3L'."""
    s = re.sub(r"\s+", "", raw).upper()
    m = re.fullmatch(r"S(\d{1,2})", s)
    return m.group(1) if m else s


# ----------------------------------------------------------------------------
# OCR
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang tải mô hình OCR...")
def get_ocr() -> RapidOCR:
    return RapidOCR()


def run_ocr(img: np.ndarray):
    """Trả về list (x1, y1, x2, y2, text) theo toạ độ của img."""
    result, _ = get_ocr()(img)
    items = []
    for box, text, _score in result or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append((min(xs), min(ys), max(xs), max(ys), text))
    return items


def group_lines(items):
    """Gộp các mảnh chữ nằm cùng một hàng thành một dòng (để 'S7' + '- 1' ghép lại)."""
    items = sorted(items, key=lambda t: (t[1] + t[3]) / 2)
    lines, cur = [], []
    for it in items:
        if cur:
            cy = sum((c[1] + c[3]) / 2 for c in cur) / len(cur)
            ch = sum(c[3] - c[1] for c in cur) / len(cur)
            if abs((it[1] + it[3]) / 2 - cy) <= 0.6 * ch:
                cur.append(it)
                continue
            lines.append(cur)
            cur = []
        cur.append(it)
    if cur:
        lines.append(cur)

    out = []
    for ln in lines:
        ln = sorted(ln, key=lambda t: t[0])
        text = " ".join(t[4] for t in ln).replace("$", "S")
        box = (min(t[0] for t in ln), min(t[1] for t in ln),
               max(t[2] for t in ln), max(t[3] for t in ln))
        out.append((box, text))
    return out


def on_white_background(gray: np.ndarray, box, thr: int = 190) -> bool:
    x1, y1, x2, y2 = (int(v) for v in box)
    region = gray[max(y1, 0):y2, max(x1, 0):x2]
    return region.size > 0 and float(np.median(region)) >= thr


def find_code(text: str):
    m = CODE_RE.search(text)
    return re.sub(r"\s+", "", m.group(1)).upper() if m else None


def extract_from_image(img: np.ndarray, max_side: int = 1400, white_thr: int = 190):
    """Trả về (mã sản phẩm, [(size, số lượng), ...])."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    lines = group_lines(run_ocr(small))

    # --- Size - Số lượng: chỉ lấy dòng chữ nằm trên nền trắng -------------
    pairs = []
    for box, text in lines:
        if not on_white_background(gray, box, white_thr):
            continue
        for size, qty in SIZE_QTY_RE.findall(text):
            pairs.append((normalize_size(size), int(qty)))

    # --- Mã sản phẩm ------------------------------------------------------
    code = None
    for _, text in lines:
        code = find_code(text)
        if code:
            break
    if not code:  # chữ nhỏ -> OCR lại vùng đáy ảnh ở độ phân giải gốc, phóng to
        crop = img[int(h * 0.80):h, :]
        crop = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        code = find_code(" ".join(t for _, t in group_lines(run_ocr(crop))))
    return code, pairs


def decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Trích xuất đơn hàng từ ảnh", layout="wide")
st.title("Trích xuất Mã sản phẩm – Size – Số lượng")

with st.sidebar:
    st.header("Tuỳ chọn")
    max_side = st.slider("Cạnh dài tối đa khi OCR (px)", 800, 2400, 1400, 100,
                         help="Nhỏ hơn = nhanh hơn. Chữ S7 - 1 rất to nên 1400 là đủ.")
    white_thr = st.slider("Ngưỡng nền trắng", 120, 250, 190, 5,
                          help="Chỉ nhận dòng chữ có nền sáng hơn ngưỡng này.")
    with_file = st.checkbox("Kèm cột tên file khi tải về", value=False)

files = st.file_uploader("Tải ảnh lên (100–500 ảnh)", type=["jpg", "jpeg", "png", "webp"],
                         accept_multiple_files=True)

if files and st.button("Bắt đầu trích xuất", type="primary"):
    rows, problems = [], []
    bar = st.progress(0.0, text="Đang xử lý...")
    for i, f in enumerate(files, 1):
        try:
            img = decode(f.getvalue())
            if img is None:
                raise ValueError("Không đọc được file ảnh")
            code, pairs = extract_from_image(img, max_side, white_thr)
        except Exception as e:  # không để 1 ảnh lỗi làm hỏng cả lô
            code, pairs = None, []
            problems.append((f.name, f"Lỗi: {e}"))
        else:
            if not code:
                problems.append((f.name, "Không tìm thấy Mã sản phẩm"))
            if not pairs:
                problems.append((f.name, "Không tìm thấy Size - Số lượng"))
        for size, qty in pairs:
            rows.append({"Mã sản phẩm": code or "", "Size": size, "Số lượng": qty, "File": f.name})
        bar.progress(i / len(files), text=f"Đang xử lý {i}/{len(files)}: {f.name}")
    bar.empty()
    st.session_state["df"] = pd.DataFrame(rows, columns=["Mã sản phẩm", "Size", "Số lượng", "File"])
    st.session_state["problems"] = problems

if "df" in st.session_state:
    df = st.session_state["df"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Số dòng kết quả", len(df))
    c2.metric("Tổng số lượng", int(df["Số lượng"].sum()) if len(df) else 0)
    c3.metric("Ảnh cần kiểm tra", len({n for n, _ in st.session_state["problems"]}))

    st.subheader("Kết quả (có thể sửa trực tiếp trước khi tải về)")
    edited = st.data_editor(df, num_rows="dynamic", use_container_width=True, height=450)

    out = edited if with_file else edited.drop(columns=["File"])
    buf = io.BytesIO()
    out.to_excel(buf, index=False)
    d1, d2, _ = st.columns([1, 1, 4])
    d1.download_button("Tải Excel", buf.getvalue(), "ket_qua.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d2.download_button("Tải CSV", out.to_csv(index=False).encode("utf-8-sig"), "ket_qua.csv", "text/csv")

    if st.session_state["problems"]:
        with st.expander(f"Ảnh cần kiểm tra lại ({len(st.session_state['problems'])})"):
            st.dataframe(pd.DataFrame(st.session_state["problems"], columns=["File", "Vấn đề"]),
                         use_container_width=True)