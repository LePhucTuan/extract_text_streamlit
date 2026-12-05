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
# Vùng ưu tiên (tỉ lệ theo chiều rộng / chiều cao ảnh, từ 0.0 đến 1.0)
# ----------------------------------------------------------------------------
# Mã sản phẩm: ưu tiên góc DƯỚI-TRÁI hoặc DƯỚI-PHẢI
CODE_Y_MIN = 0.75          # chỉ lấy chữ nằm ở 25% phía dưới ảnh
CODE_LEFT_X_MAX = 0.45     # góc trái: x từ 0% -> 45%
CODE_RIGHT_X_MIN = 0.55    # góc phải: x từ 55% -> 100%

# Size - Số lượng: ưu tiên vùng GIỮA ảnh (không quan tâm màu nền)
CENTER_X = (0.10, 0.90)
CENTER_Y = (0.15, 0.75)

# ----------------------------------------------------------------------------
# Regex
# ----------------------------------------------------------------------------
# Mã sản phẩm: "Ms: BB139" -> BB139
CODE_RE = re.compile(r"\bM\s?S\s*[:;.,]?\s*([A-Z]{1,5}\s?\d{1,6})\b", re.I)

# Mã sản phẩm KHÔNG có "Ms:" phía trước: M0037, BB132, BPL006 (1-5 chữ + 2-6 số).
# Chỉ dùng trong vùng góc dưới, vì quét cả ảnh sẽ nhầm với nhãn như "V241", "B331".
BARE_CODE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{1,5}\d{2,6})(?![A-Za-z0-9])", re.I)

# Size (không phân biệt hoa/thường, vd. "xXl" vẫn được):
#   - Số: chỉ 4 -> 10, chữ S phía trước là tuỳ chọn ("8" hoặc "S8")
#   - Chữ: S, M, L | XS, XXS, XXXS (hoặc 2XS, 3XS) | XL, XXL, XXXL (hoặc 2XL, 3XL)  -> tối đa 3XL
#   - Sau chữ X, OCR hay đọc nhầm "L" thành "I", "1", "|" (vd. "XL-1" -> "XI-1") nên cho phép các ký tự này
_NUM_SIZE = r"(?:S\s*)?(?:10|[4-9])"
_LETTER_SIZE = r"(?:[23]\s?X|X{1,3})\s?[SLI1|]|[SML]"
# Size + dấu "-" + số lượng
SIZE_QTY_RE = re.compile(
    rf"(?<![A-Za-z0-9])({_NUM_SIZE}|{_LETTER_SIZE})\s*[-–—−_~=]\s*(\d{{1,3}})(?!\d)",
    re.I,
)


def normalize_size(raw: str) -> str:
    """S7 -> '7' ; xxl / 3 xl -> 'XXL' / '3XL' ; XI / X1 (OCR nhầm) -> 'XL'."""
    s = re.sub(r"\s+", "", raw).upper()
    m = re.fullmatch(r"S(\d{1,2})", s)
    if m:
        return m.group(1)
    m = re.fullmatch(r"([23]?X{1,3})[I1|]", s)   # "XI" / "X1" / "X|" -> "XL"
    return m.group(1) + "L" if m else s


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


def in_zone(item, w, h, x_rng=(0.0, 1.0), y_rng=(0.0, 1.0)) -> bool:
    """Tâm của mảnh chữ có nằm trong vùng (tỉ lệ theo ảnh) hay không."""
    cx = (item[0] + item[2]) / 2 / w
    cy = (item[1] + item[3]) / 2 / h
    return x_rng[0] <= cx <= x_rng[1] and y_rng[0] <= cy <= y_rng[1]


# ----------------------------------------------------------------------------
# Mã sản phẩm: ưu tiên góc dưới trái / dưới phải
# ----------------------------------------------------------------------------
def find_code(text: str):
    """Mã có tiền tố "Ms:" (đáng tin nhất)."""
    m = CODE_RE.search(text)
    return re.sub(r"\s+", "", m.group(1)).upper() if m else None


def find_bare_code(text: str):
    """Mã không có tiền tố "Ms:" (chỉ dùng trong vùng góc dưới)."""
    m = BARE_CODE_RE.search(text)
    return m.group(1).upper() if m else None


def code_from_corners(items, w, h):
    """
    Tìm mã trong 2 góc dưới (trái, phải). Ưu tiên mã có "Ms:" trước, nếu không có
    thì lấy mã trần (vd. M0037); cùng loại thì lấy dòng thấp nhất.
    """
    cands = []
    for x_rng in ((0.0, CODE_LEFT_X_MAX), (CODE_RIGHT_X_MIN, 1.0)):
        zone = [it for it in items if in_zone(it, w, h, x_rng, (CODE_Y_MIN, 1.0))]
        for box, text in group_lines(zone):
            code = find_code(text)
            if code:
                cands.append((1, box[3], code))
                continue
            code = find_bare_code(text)
            if code:
                cands.append((0, box[3], code))
    return max(cands)[2] if cands else None


def code_from_bottom_crops(img: np.ndarray):
    """Chữ nhỏ -> OCR lại từng góc dưới ở độ phân giải gốc, phóng to 1.5x."""
    h, w = img.shape[:2]
    y0 = int(h * CODE_Y_MIN)
    prefixed, bare = [], []
    for x0, x1 in ((0, int(w * 0.5)), (int(w * 0.5), w)):
        crop = img[y0:h, x0:x1]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        text = " ".join(t for _, t in group_lines(run_ocr(crop)))
        c = find_code(text)
        if c:
            prefixed.append(c)
            continue
        c = find_bare_code(text)
        if c:
            bare.append(c)
    return (prefixed or bare or [None])[0]


# ----------------------------------------------------------------------------
# Size - Số lượng: ưu tiên giữa ảnh
# ----------------------------------------------------------------------------
def find_pairs(lines):
    pairs = []
    for _, text in lines:
        for size, qty in SIZE_QTY_RE.findall(text):
            pairs.append((normalize_size(size), int(qty)))
    return pairs


def extract_from_image(img: np.ndarray, max_side: int = 1400):
    """Trả về (mã sản phẩm, [(size, số lượng), ...])."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    sh, sw = small.shape[:2]

    items = run_ocr(small)
    all_lines = group_lines(items)

    # --- Size - Số lượng: ưu tiên vùng giữa ảnh, không xét màu nền ---------
    center_items = [it for it in items if in_zone(it, sw, sh, CENTER_X, CENTER_Y)]
    pairs = find_pairs(group_lines(center_items))
    if not pairs:  # không thấy ở giữa -> quét toàn ảnh
        pairs = find_pairs(all_lines)

    # --- Mã sản phẩm: ưu tiên góc dưới trái / phải --------------------------
    code = code_from_corners(items, sw, sh)
    if not code:  # OCR lại 2 góc dưới ở độ phân giải gốc
        code = code_from_bottom_crops(img)
    if not code:  # cuối cùng mới quét toàn ảnh
        for _, text in all_lines:
            code = find_code(text)
            if code:
                break
    return code, pairs


def decode(data: bytes):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Trích thông tin sản phẩm từ ảnh", layout="wide")
st.title("Trích xuất Mã sản phẩm – Size – Số lượng")

def reset_all():
    """Xóa toàn bộ ảnh đã tải + kết quả để bắt đầu lần trích xuất mới."""
    for k in ("df", "problems", "problem_previews"):
        st.session_state.pop(k, None)
    # Đổi key của file_uploader => ô tải ảnh được làm trống hoàn toàn
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1


files = st.file_uploader(
    "Tải ảnh lên (100–200 ảnh)",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.get('uploader_key', 0)}",
)

b1, b2, _ = st.columns([1, 1.3, 4])
start = b1.button("Bắt đầu trích xuất", type="primary", disabled=not files)
b2.button(
    "🗑️ Xóa tất cả / Bắt đầu lại",
    on_click=reset_all,
    disabled=not (files or "df" in st.session_state),
)

if files and start:
    rows, problems = [], []
    problem_previews = {}
    bar = st.progress(0.0, text="Đang xử lý...")
    for i, f in enumerate(files, 1):
        try:
            img = decode(f.getvalue())
            if img is None:
                raise ValueError("Không đọc được file ảnh")
            code, pairs = extract_from_image(img)
            # Tổng hợp các vấn đề của ảnh
            issues = []
            if not code:
                issues.append("Không tìm thấy Mã sản phẩm")
            if not pairs:
                issues.append("Không tìm thấy Size - Số lượng")
            if issues:
                for issue in issues:
                    problems.append((f.name, issue))
                # Tạo ảnh preview, giới hạn cạnh dài tối đa 1200px
                h, w = img.shape[:2]
                scale = min(1.0, 1200 / max(h, w))
                preview = cv2.resize(
                    img,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA
                ) if scale < 1 else img
                # Nén ảnh preview để tiết kiệm RAM
                success, encoded = cv2.imencode(
                    ".jpg",
                    preview,
                    [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                if success:
                    problem_previews[f"{i}. {f.name}"] = {
                        "image": encoded.tobytes(),
                        "issues": issues
                    }
        except Exception as e:
            code, pairs = None, []
            problems.append((f.name, f"Lỗi: {e}"))
        for size, qty in pairs:
            rows.append({
                "Mã sản phẩm": code or "",
                "Size": size,
                "Số lượng": qty,
                "File": f.name
            })
        bar.progress(
            i / len(files),
            text=f"Đang xử lý {i}/{len(files)}: {f.name}"
        )
    bar.empty()
    st.session_state["df"] = pd.DataFrame(
        rows,
        columns=["Mã sản phẩm", "Size", "Số lượng", "File"]
    )
    st.session_state["problems"] = problems
    st.session_state["problem_previews"] = problem_previews

if "df" in st.session_state:
    df = st.session_state["df"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Số dòng kết quả", len(df))
    c2.metric("Tổng số lượng", int(df["Số lượng"].sum()) if len(df) else 0)
    c3.metric("Ảnh cần kiểm tra", len({n for n, _ in st.session_state["problems"]}))

    st.subheader("Kết quả (có thể sửa trực tiếp trước khi tải về)")
    edited = st.data_editor(df, num_rows="dynamic", use_container_width=True, height=450)

    out = edited
    buf = io.BytesIO()
    out.to_excel(buf, index=False)
    d1, d2, _ = st.columns([1, 1, 4])
    d1.download_button("Tải Excel", buf.getvalue(), "ket_qua.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d2.download_button("Tải CSV", out.to_csv(index=False).encode("utf-8-sig"), "ket_qua.csv", "text/csv")

    if st.session_state["problems"]:
        problem_files = st.session_state.get("problem_previews", {})
        with st.expander(
            f"Ảnh cần kiểm tra lại ({len(problem_files)} ảnh)",
            expanded=True
        ):
            if problem_files:
                st.warning(
                    f"Có {len(problem_files)} ảnh cần kiểm tra. "
                    "Chọn ảnh để xem trực tiếp bên dưới."
                )
                selected_file = st.selectbox(
                    "Chọn ảnh cần kiểm tra",
                    options=list(problem_files.keys())
                )
                if selected_file:
                    detail = problem_files[selected_file]
                    st.markdown(f"**Tên file:** {selected_file}")
                    st.markdown("**Vấn đề phát hiện:**")
                    for issue in detail["issues"]:
                        st.write(f"- {issue}")
                    st.image(
                        detail["image"],
                        caption=selected_file,
                        use_container_width=True
                    )
            else:
                st.info("Không có ảnh hợp lệ để hiển thị Preview.")
