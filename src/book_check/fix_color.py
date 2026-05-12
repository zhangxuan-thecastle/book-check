"""裁切黑边并修正扫描页面的色偏（黄色调）。"""

import glob
import os
import concurrent.futures
import multiprocessing
from pathlib import Path

import cv2
import fitz
import numpy as np


OUTPUT_DPI = 300
JPEG_QUALITY = 95

# remove_black_borders
BLACK_THRESHOLD = 40
MIN_DARK_RATIO = 0.70
MIN_EDGE_RATIO = 0.35   # 从边缘起连续暗像素占行/列宽度的最低比例
MAX_BORDER_GAP = 2      # 允许边框扫描中最多连续 N 行/列不满足条件
MAX_BORDER_RATIO = 0.08

# linear_stretch
STRETCH_STRENGTH = 1.0
STRETCH_WHITE_ANCHOR = 0.9
BG_FLOOR_RATIO = 0.3
BG_SCALE = 8


# ── background estimation (rolling-ball) ─────────────────────────────────────

def _estimate_background(img: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(img, kernel)
    sigma = kernel_size / 2.0
    bg = cv2.GaussianBlur(dilated, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return bg.astype(np.float32)


def _iterative_bg_lowres(
    img: np.ndarray,
    kernel_size: int,
    scale: int = 8,
    content_ratio: float = 0.7,
    iterative: bool = True,
) -> np.ndarray:
    h, w = img.shape[:2]
    sw, sh = max(1, w // scale), max(1, h // scale)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    k_s = max(5, kernel_size // scale) | 1

    bg_s = _estimate_background(small, k_s)

    if iterative:
        if small.ndim == 3:
            lum = small.max(axis=2).astype(np.float32)
            bg_lum = bg_s.max(axis=2)
        else:
            lum = small.astype(np.float32)
            bg_lum = bg_s
        content = lum < content_ratio * bg_lum
        if small.ndim == 3:
            content = content[..., None]
        clean = np.where(content, bg_s, small.astype(np.float32))
        clean_u8 = np.clip(clean, 0, 255).astype(np.uint8)
        bg_s = _estimate_background(clean_u8, k_s)

    return cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)


# ── LAB chroma suppression ────────────────────────────────────────────────────

def _suppress_bg_chroma(
    img_bgr: np.ndarray,
    l_low: int = 180,
    l_high: int = 230,
    chroma_low: float = 5.0,
    chroma_high: float = 15.0,
) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    L_f = L.astype(np.float32)
    A_f = A.astype(np.float32)
    B_f = B.astype(np.float32)

    chroma = np.sqrt((A_f - 128.0) ** 2 + (B_f - 128.0) ** 2)
    mask_L = np.clip((L_f - l_low) / float(l_high - l_low), 0.0, 1.0)
    mask_C = np.clip((chroma_high - chroma) / float(chroma_high - chroma_low), 0.0, 1.0)
    mask = mask_L * mask_C

    A_new = A_f * (1.0 - mask) + 128.0 * mask
    B_new = B_f * (1.0 - mask) + 128.0 * mask
    merged = cv2.merge([
        L,
        np.clip(A_new, 0, 255).astype(np.uint8),
        np.clip(B_new, 0, 255).astype(np.uint8),
    ])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# ── main color correction ─────────────────────────────────────────────────────

def linear_stretch(
    img: np.ndarray,
    strength: float = STRETCH_STRENGTH,
    white_anchor: float = STRETCH_WHITE_ANCHOR,
    iterative: bool = True,
    desaturate_bg: bool = True,
    scale: int = BG_SCALE,
    bg_floor_ratio: float = BG_FLOOR_RATIO,
) -> np.ndarray:
    h, w = img.shape[:2]
    k = max(15, min(h, w) // 30)
    if k % 2 == 0:
        k += 1

    if scale > 1:
        bg = _iterative_bg_lowres(img, k, scale=scale, iterative=iterative)
    else:
        bg = _estimate_background(img, k)
        if iterative:
            if img.ndim == 3:
                lum = img.max(axis=2).astype(np.float32)
                bg_lum = bg.max(axis=2)
            else:
                lum = img.astype(np.float32)
                bg_lum = bg
            content = lum < 0.7 * bg_lum
            if img.ndim == 3:
                content = content[..., None]
            clean = np.where(content, bg, img.astype(np.float32))
            bg = _estimate_background(np.clip(clean, 0, 255).astype(np.uint8), k)

    if bg.ndim == 3:
        bg_lum = bg.max(axis=2).astype(np.float32)
    else:
        bg_lum = bg.astype(np.float32)
    global_white = float(np.percentile(bg_lum, 95))
    floor_hi = max(1.0, bg_floor_ratio * global_white)
    floor_lo = floor_hi * 0.7

    bg_scaled = np.maximum(bg * white_anchor, 1.0)
    img_f = img.astype(np.float32)
    normalized = np.clip(img_f / bg_scaled * 255.0, 0, 255)

    if strength >= 1.0:
        out_f = normalized
    else:
        out_f = np.clip((1.0 - strength) * img_f + strength * normalized, 0, 255)

    t = np.clip((bg_lum - floor_lo) / max(1e-6, floor_hi - floor_lo), 0.0, 1.0)
    if img.ndim == 3:
        t = t[..., None]
    out = (t * out_f + (1.0 - t) * img_f).astype(np.uint8)

    if desaturate_bg and out.ndim == 3 and out.shape[2] == 3:
        out = _suppress_bg_chroma(out)

    return out


# ── black border removal ──────────────────────────────────────────────────────

def _edge_strip_dark_ratio(
    dark_vec: np.ndarray,
    strips: tuple = (0.05, 0.10, 0.20),
) -> float:
    """多档边缘条带（左/右、顶/底）暗像素密度的最大值。

    用多个宽度（5%/10%/20%）兼容三类残留：
      - 5%：抓 linear_stretch 后仍残留的窄梯度条
      - 10%：抓中等宽度黑边
      - 20%：抓宽黑边
    """
    n = len(dark_vec)
    if n == 0:
        return 0.0
    best = 0.0
    for s in strips:
        k = max(1, int(n * s))
        best = max(best, float(dark_vec[:k].mean()), float(dark_vec[-k:].mean()))
    return best


def remove_black_borders(
    image: np.ndarray,
    black_threshold: int = BLACK_THRESHOLD,
    min_dark_ratio: float = MIN_DARK_RATIO,
    min_edge_ratio: float = MIN_EDGE_RATIO,
    max_border_ratio: float = MAX_BORDER_RATIO,
    max_gap: int = MAX_BORDER_GAP,
) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    h, w = gray.shape
    if gray.mean() <= black_threshold:
        return image
    dark_mask = gray <= black_threshold

    row_dark_ratio = dark_mask.mean(axis=1)
    col_dark_ratio = dark_mask.mean(axis=0)

    max_v = int(h * max_border_ratio)
    max_h = int(w * max_border_ratio)

    def _is_border_row(i: int) -> bool:
        if row_dark_ratio[i] >= min_dark_ratio:
            return True
        return _edge_strip_dark_ratio(dark_mask[i]) >= min_edge_ratio

    def _is_border_col(j: int) -> bool:
        if col_dark_ratio[j] >= min_dark_ratio:
            return True
        return _edge_strip_dark_ratio(dark_mask[:, j]) >= min_edge_ratio

    def _scan_border(is_border_fn, length, max_steps):
        border = 0
        gap = 0
        for k in range(max_steps):
            if is_border_fn(k):
                border = k + 1
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
        return border

    top = _scan_border(_is_border_row, h, max_v)
    bottom = h - _scan_border(lambda k: _is_border_row(h - 1 - k), h, max_v)
    left = _scan_border(_is_border_col, w, max_h)
    right = w - _scan_border(lambda k: _is_border_col(w - 1 - k), w, max_h)

    if top >= bottom or left >= right:
        return image

    if image.ndim == 3:
        return image[top:bottom, left:right, :]
    return image[top:bottom, left:right]


# ── PDF processing ────────────────────────────────────────────────────────────

def process_pdf(input_pdf_path: str, output_pdf_path: str, dpi: int = OUTPUT_DPI):
    """处理单个 PDF（横向页面逆时针旋转，去黑边，色彩校正）。"""
    file_name = os.path.basename(input_pdf_path)
    print(f"⏳ [开始] {file_name} ...")

    pdf_in = fitz.open(input_pdf_path)
    pdf_out = fitz.open()
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    for page_num in range(len(pdf_in)):
        page = pdf_in.load_page(page_num)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)

        if pix.n == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

        h, w = img_bgr.shape[:2]
        if w > h:
            img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

        processed_img = remove_black_borders(img_bgr)
        processed_img = linear_stretch(processed_img)

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        _, img_encoded = cv2.imencode('.jpg', processed_img, encode_param)
        img_bytes = img_encoded.tobytes()

        h_out, w_out = processed_img.shape[:2]
        page_w = w_out / zoom
        page_h = h_out / zoom

        new_page = pdf_out.new_page(width=page_w, height=page_h)
        new_page.insert_image(fitz.Rect(0, 0, page_w, page_h), stream=img_bytes)

    pdf_out.save(output_pdf_path)
    pdf_out.close()
    pdf_in.close()
    print(f"✅ [完成] {file_name}")

    return file_name


def _process_one(pdf_path: Path, output_dir: Path,
                 dpi: int = OUTPUT_DPI) -> tuple[str, bool]:
    """main.py 调用的单文件入口。"""
    try:
        dst = output_dir / pdf_path.name
        process_pdf(str(pdf_path), str(dst), dpi=dpi)
        return pdf_path.name, True
    except Exception as e:
        print(f"❌ [错误] {pdf_path.name}: {e}")
        return pdf_path.name, False


def batch_process_folder_concurrent(input_folder: str, output_folder: str,
                                    dpi: int = OUTPUT_DPI, max_workers: int = None):
    """并发遍历文件夹下的所有 PDF 并进行处理。"""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    pdf_files = glob.glob(os.path.join(input_folder, "*.pdf"))
    if not pdf_files:
        print(f"在 {input_folder} 中没有找到任何 PDF 文件。")
        return

    if max_workers is None:
        max_workers = max(1, multiprocessing.cpu_count() - 1)

    print(f"📂 共找到 {len(pdf_files)} 个 PDF 文件。")
    print(f"🚀 启动进程池，使用 {max_workers} 个核心进行并发处理...\n")

    tasks = []
    for pdf_path in pdf_files:
        file_name = os.path.basename(pdf_path)
        out_path = os.path.join(output_folder, file_name)
        tasks.append((pdf_path, out_path, dpi))

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_pdf = {
            executor.submit(process_pdf, task[0], task[1], task[2]): task[0]
            for task in tasks
        }
        for future in concurrent.futures.as_completed(future_to_pdf):
            pdf_path = future_to_pdf[future]
            try:
                future.result()
            except Exception as e:
                print(f"❌ [错误] 处理 {os.path.basename(pdf_path)} 时发生异常: {e}")

    print("\n🎉 所有批量任务处理完毕！")


if __name__ == "__main__":
    INPUT_DIR = "./data/raw-new"
    OUTPUT_DIR = "./data/enhanced-300dpi"

    batch_process_folder_concurrent(INPUT_DIR, OUTPUT_DIR, dpi=OUTPUT_DPI)
