"""裁切黑边并修正扫描页面的色偏（黄色调）。"""

import glob
import os
import re
import subprocess
import concurrent.futures
import multiprocessing
import tempfile
from pathlib import Path

import cv2
import click
import fitz
import numpy as np


OUTPUT_DPI = 300
JPEG_QUALITY = 95
OSD_DPI = 200      # 方向检测用的渲染 DPI，低于输出 DPI 以节省时间
OSD_WORKERS = 4    # 并行 OSD 线程数；与文件级并发（fix_only.py）叠加，不宜过大
# tesseract OSD 在密排汉字页上会误报 180°（把汉字识别为倒置日文，置信度反而偏高）。
# 实测：真正倒置页 ori_conf≈0.22，误报页 ori_conf≥0.64，阈值 0.5 可精确区分。
OSD_CONF_THRESHOLD = 0.5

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


# ── orientation detection ─────────────────────────────────────────────────────

def _osd_gray_is_180(gray: np.ndarray, dpi: int = OSD_DPI) -> bool:
    """核心 OSD：接受灰度或彩色图，判断是否需要 180° 翻转。

    只修正 180°（真正的倒置扫描），跳过 90°/270°（横排表格等有意横放的内容）。
    tesseract 不可用时返回 False。
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        tmpname = f.name
    try:
        cv2.imwrite(tmpname, gray)
        r = subprocess.run(
            ['tesseract', tmpname, '-', '--oem', '0', '--psm', '0',
             '-l', 'osd', '--dpi', str(dpi)],
            capture_output=True, text=True, timeout=30,
        )
        m = re.search(r'Rotate:\s*(\d+)', r.stdout + r.stderr)
        if m is None or int(m.group(1)) != 180:
            return False
        # 密排汉字被误识别为倒置日文时置信度偏高；真倒置页因文字少置信度极低。
        # 只有置信度低于阈值时才判定为真正倒置（避免误报）。
        m_conf = re.search(r'Orientation confidence:\s*([\d.]+)', r.stdout + r.stderr)
        conf = float(m_conf.group(1)) if m_conf else 0.0
        return conf < OSD_CONF_THRESHOLD
    except Exception:
        return False
    finally:
        try:
            os.unlink(tmpname)
        except OSError:
            pass


def _detect_upside_down(page: fitz.Page, dpi: int = OSD_DPI) -> bool:
    """单页 OSD 检测（串行调用场景）。"""
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if pix.n == 3 else img
    return _osd_gray_is_180(gray, dpi)


def _scan_page_orientation(pdf_path: str, page_idx: int, dpi: int = OSD_DPI) -> bool:
    """线程安全版 OSD：自己打开独立文档句柄，供并行预扫描使用。"""
    try:
        doc = fitz.open(pdf_path)
        page = doc.load_page(page_idx)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if pix.n == 3 else img
        doc.close()
        return _osd_gray_is_180(gray, dpi)
    except Exception:
        return False


# ── black border removal ──────────────────────────────────────────────────────

def _line_border_flags(
    mask: np.ndarray,
    min_dark_ratio: float,
    min_edge_ratio: float,
    strips: tuple = (0.05, 0.10, 0.20),
) -> np.ndarray:
    """向量化判定每一行是否为"黑边行"，返回长度 = mask.shape[0] 的布尔向量。

    一行被判为边框行，当：
      - 整行暗像素比例 ≥ min_dark_ratio（整条黑边线），或
      - 该行左/右多档边缘条带（5%/10%/20%）暗度 ≥ min_edge_ratio（窄/梯度黑边）。

    判定"列"时传入 mask.T 即可——此时每一"行"是原图的一列，
    边缘条带自然变成该列的顶/底两端。

    注意：mask 的宽度方向应只覆盖**有效内容区**（已剔除垂直侧边黑条），
    否则贯穿整高的侧边黑条会让每一行的边缘条带都偏高，把白边误判成黑边。
    """
    h, width = mask.shape
    if width == 0:
        return np.zeros(h, dtype=bool)
    dark_ratio = mask.mean(axis=1)
    es = np.zeros(h, dtype=np.float32)
    for s in strips:
        k = max(1, int(width * s))
        es = np.maximum(es, mask[:, :k].mean(axis=1))
        es = np.maximum(es, mask[:, -k:].mean(axis=1))
    return (dark_ratio >= min_dark_ratio) | (es >= min_edge_ratio)


def _scan_flags(flags: np.ndarray, max_steps: int, max_gap: int) -> int:
    """从 flags[0]（边缘）向内扫描连续黑边，容忍最多 max_gap 个间断。"""
    border = 0
    gap = 0
    for k in range(min(len(flags), max_steps)):
        if flags[k]:
            border = k + 1
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return border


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

    max_v = int(h * max_border_ratio)
    max_h = int(w * max_border_ratio)

    def _row_border(cols_lo: int, cols_hi: int) -> tuple[int, int]:
        """在列范围 [cols_lo, cols_hi) 内扫描顶/底黑边，返回 (top, bottom)。"""
        top_band = dark_mask[:max_v, cols_lo:cols_hi]
        bot_band = dark_mask[h - max_v:, cols_lo:cols_hi][::-1]
        top = _scan_flags(
            _line_border_flags(top_band, min_dark_ratio, min_edge_ratio),
            max_v, max_gap)
        bottom = h - _scan_flags(
            _line_border_flags(bot_band, min_dark_ratio, min_edge_ratio),
            max_v, max_gap)
        return top, bottom

    def _col_border(rows_lo: int, rows_hi: int) -> tuple[int, int]:
        """在行范围 [rows_lo, rows_hi) 内扫描左/右黑边，返回 (left, right)。"""
        left_band = dark_mask[rows_lo:rows_hi, :max_h].T
        right_band = dark_mask[rows_lo:rows_hi, w - max_h:].T[::-1]
        left = _scan_flags(
            _line_border_flags(left_band, min_dark_ratio, min_edge_ratio),
            max_h, max_gap)
        right = w - _scan_flags(
            _line_border_flags(right_band, min_dark_ratio, min_edge_ratio),
            max_h, max_gap)
        return left, right

    # 第一遍：在整张图上独立估出四边的粗略范围。
    top0, bottom0 = _row_border(0, w)
    left0, right0 = _col_border(0, h)
    if top0 >= bottom0 or left0 >= right0:
        return image

    # 第二遍：判定顶/底时只在已剔除左右黑条的列范围内统计，判定左/右时只在
    # 已剔除上下黑条的行范围内统计——消除垂直/水平侧边黑条对垂直方向裁切的
    # 串扰（否则贯穿整高的侧边黑条会把页顶/页底白边误判成黑边裁掉）。
    top, bottom = _row_border(left0, right0)
    left, right = _col_border(top0, bottom0)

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
    n_pages = len(pdf_in)

    # 并行预扫描所有页的方向：OSD 任务在后台线程池中运行，
    # 主循环处理当前页时，下几页的 OSD 已在并行执行，基本消除等待。
    with concurrent.futures.ThreadPoolExecutor(max_workers=OSD_WORKERS) as osd_pool:
        osd_futures = [
            osd_pool.submit(_scan_page_orientation, input_pdf_path, i)
            for i in range(n_pages)
        ]

        for page_num in range(n_pages):
            upside_down = osd_futures[page_num].result()  # 通常已完成，无需等待
            if upside_down:
                print(f"  ↺ 第 {page_num + 1} 页检测为倒置，自动翻转 180°")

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

            if upside_down:
                img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)

            processed_img = remove_black_borders(img_bgr)
            processed_img = linear_stretch(processed_img)

            h_out, w_out = processed_img.shape[:2]
            page_w = w_out / zoom
            page_h = h_out / zoom

            # 用 Pixmap 插入，避免 PyMuPDF 自动附加 ICC profile 导致部分查看器显示全白
            img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
            pix_out = fitz.Pixmap(fitz.csRGB, w_out, h_out, img_rgb.tobytes(), False)
            img_bytes = pix_out.tobytes('jpg', jpg_quality=JPEG_QUALITY)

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


@click.command("book-fix")
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("output_dir", type=click.Path(file_okay=False))
@click.option("--workers", "-w", default=None, type=int,
              help="并发进程数（默认 CPU 核数 - 1）")
@click.option("--dpi", default=OUTPUT_DPI, show_default=True, help="输出 DPI")
def main(input_dir: str, output_dir: str, workers: int, dpi: int) -> None:
    """裁黑边 + 边缘清洗 + 色彩校正（本地目录批量）。

    \b
    INPUT_DIR    已按 ISBN 命名的 PDF 所在目录
    OUTPUT_DIR   处理结果输出目录
    """
    batch_process_folder_concurrent(input_dir, output_dir, dpi=dpi, max_workers=workers)


if __name__ == "__main__":
    main()
