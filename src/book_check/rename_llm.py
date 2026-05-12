"""步骤一（LLM 方式）：从 PDF 中提取 ISBN-13。

逻辑：
  1. 若文件名已是 978/979 开头的 13 位数字，直接跳过重命名（不校验校验位）。
  2. 用 pyzbar 扫描第 1 页的条码 / 二维码：
       - 若解码值能解析为 ISBN-13（13 位 978/979 开头且校验位正确），
         或 ISBN-10（校验通过后转 ISBN-13），直接重命名，跳过 LLM。
       - 同时扫描前 QR_CHECK_PAGES 页，记录含二维码的页面以便后续删除。
  3. pyzbar 失败时回退到 LLM：将前 QR_CHECK_PAGES 页一次性送入模型：
       - 从第 1 页提取 ISBN（ISBN-10 自动转换为 ISBN-13）。
       - 识别哪些页含有二维码（后续删除）。
  4. 成功（barcode 或 LLM）→ 删除二维码页后，PDF 重命名为 <ISBN-13>.pdf 保存。
  5. 失败 → 以原文件名保存（仍删除二维码页）。

依赖：
    pyzbar（系统需安装 libzbar0：apt install libzbar0）；
    环境变量 ANTHROPIC_API_KEY，或在下方常量 DEFAULT_API_KEY 中填写。
"""

import base64
import io
import logging
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click
import fitz
from PIL import Image

from .isbn import isbn10_to_isbn13, normalize_isbn13, validate_isbn10

logger = logging.getLogger(__name__)

# ── 代理 / API 配置 ───────────────────────────────────────────────────────────
# 使用代理时填写以下字段；留空则回退到环境变量
# （ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY）及 SDK 默认超时。
DEFAULT_BASE_URL = 'https://app-hk.ppapi.ai/'
DEFAULT_API_KEY = ''
DEFAULT_TIMEOUT = 1200
# 部分代理使用 OpenAI 风格的 'Authorization: Bearer <key>' 而非
# Anthropic 默认的 'x-api-key' 头。若默认认证返回 401，请设为 True。
DEFAULT_USE_BEARER_AUTH = True
# ─────────────────────────────────────────────────────────────────────────────

RENDER_DPI = 120
QR_CHECK_PAGES = 5  # scan first N pages for QR codes to remove

MODEL = "gemini-2.5-pro"
MAX_TOKENS = 1024

_anthropic_lock = threading.Lock()
_anthropic_client = None


def _get_client():
    """懒加载 Anthropic 客户端（线程安全）。优先使用 DEFAULT_BASE_URL /
    DEFAULT_API_KEY / DEFAULT_TIMEOUT，为空时回退到环境变量 / SDK 默认值。"""
    global _anthropic_client
    if _anthropic_client is None:
        with _anthropic_lock:
            if _anthropic_client is None:
                import anthropic
                kwargs: dict = {"timeout": DEFAULT_TIMEOUT}
                base_url = DEFAULT_BASE_URL or os.environ.get("ANTHROPIC_BASE_URL")
                api_key = DEFAULT_API_KEY or os.environ.get("ANTHROPIC_API_KEY")
                if base_url:
                    kwargs["base_url"] = base_url
                if api_key:
                    kwargs["api_key"] = api_key
                    if DEFAULT_USE_BEARER_AUTH:
                        kwargs["default_headers"] = {
                            "Authorization": f"Bearer {api_key}",
                        }
                _anthropic_client = anthropic.Anthropic(**kwargs)
    return _anthropic_client


def _filename_already_isbn13_format(path: Path) -> bool:
    """文件名去掉分隔符后是否匹配 97[89]\\d{10}（不校验校验位）。"""
    stem = path.stem.replace('-', '').replace(' ', '')
    return bool(re.fullmatch(r'97[89]\d{10}', stem))


def _render_page_pil(doc: fitz.Document, page_idx: int, dpi: int = RENDER_DPI) -> Image.Image:
    page = doc[page_idx]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    return Image.frombytes('RGB', [pix.width, pix.height], pix.samples)


def _try_pyzbar_scan(pdf_path: Path) -> tuple[str | None, set[int]]:
    """用 pyzbar 扫描第 1 页提取 ISBN，同时扫描前 QR_CHECK_PAGES 页检测二维码页。

    返回 (isbn13或None, 0-based 二维码页索引集合)。
    若 pyzbar 未安装则返回 (None, set())。
    """
    try:
        from pyzbar.pyzbar import decode as pyzbar_decode
    except ImportError:
        logger.debug("pyzbar 未安装，跳过条码扫描")
        return None, set()

    doc = fitz.open(str(pdf_path))
    try:
        isbn: str | None = None
        qr_pages: set[int] = set()
        n_pages = min(QR_CHECK_PAGES, doc.page_count)

        for i in range(n_pages):
            img = _render_page_pil(doc, i)
            for obj in pyzbar_decode(img):
                text = obj.data.decode('utf-8', errors='ignore').strip()

                if i == 0 and isbn is None:
                    digits = re.sub(r'[\-\s]', '', text).upper()
                    if len(digits) == 13 and re.fullmatch(r'97[89]\d{10}', digits):
                        isbn = normalize_isbn13(digits)
                    elif len(digits) == 10 and validate_isbn10(digits):
                        isbn = isbn10_to_isbn13(digits)

                if obj.type == 'QRCODE':
                    qr_pages.add(i)
    finally:
        doc.close()

    return isbn, qr_pages


def _render_page_b64(doc: fitz.Document, page_idx: int, dpi: int = RENDER_DPI) -> str:
    img = _render_page_pil(doc, page_idx, dpi)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=80, optimize=True)
    return base64.standard_b64encode(buf.getvalue()).decode('ascii')


_PROMPT = """这是一本书前几页的扫描件（每页前面标有页码）。请完成以下两个任务：

任务1：从第1页找到 ISBN 号
ISBN 通常出现在：
- 版权页（含 "ISBN" 字样，如 ISBN 978-7-... 或 ISBN 7-...）
- 封面或封底（条形码下方的数字）
- 如找到 ISBN-13（13位，978/979 开头），直接返回
- 如只找到 ISBN-10（10位，末位可能是 X），返回原始10位号码
- 如都没找到，返回 NOT_FOUND

任务2：找出包含二维码（QR code）的页
- 返回含二维码的页码列表（从1开始计数），逗号分隔
- 如没有二维码，留空

按以下格式返回，不要添加任何解释或前缀：
ISBN: <isbn或NOT_FOUND>
QR_PAGES: <逗号分隔的页码，如无则留空>

示例：
ISBN: 9787302538257
QR_PAGES: 1,3
"""


def extract_isbn_and_qr_pages_via_llm(pdf_path: Path) -> tuple[str | None, set[int]]:
    """将前 QR_CHECK_PAGES 页一次性发给 LLM。

    返回 (isbn13或None, 二维码页索引集合（0-based）)。
    ISBN 从第 1 页提取；二维码扫描覆盖所有发送的页面。
    """
    doc = fitz.open(str(pdf_path))
    try:
        n_pages = min(QR_CHECK_PAGES, doc.page_count)
        images_b64 = [_render_page_b64(doc, i) for i in range(n_pages)]
    finally:
        doc.close()

    content: list = []
    for i, b64 in enumerate(images_b64):
        content.append({"type": "text", "text": f"[第 {i + 1} 页]"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
        })
    content.append({"type": "text", "text": _PROMPT})

    client = _get_client()
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": content}],
    )

    text = ''.join(b.text for b in response.content if b.type == 'text').strip()
    logger.debug(f"{pdf_path.name}: LLM response: {text!r}")

    isbn: str | None = None
    qr_pages: set[int] = set()

    for line in text.splitlines():
        line = line.strip()
        if line.upper().startswith('ISBN:'):
            raw = line[5:].strip()
            if raw and raw.upper() != 'NOT_FOUND':
                digits = re.sub(r'[- \s]', '', raw).upper()
                if len(digits) == 13:
                    isbn = normalize_isbn13(digits)
                elif len(digits) == 10 and validate_isbn10(digits):
                    isbn = isbn10_to_isbn13(digits)
                else:
                    logger.debug(f"{pdf_path.name}: unparseable ISBN from LLM: {raw!r}")
        elif line.upper().startswith('QR_PAGES:'):
            pages_str = line[9:].strip()
            for token in pages_str.split(','):
                token = token.strip()
                if token.isdigit():
                    qr_pages.add(int(token) - 1)  # 页码从 1 开始 → 转为 0-based 索引

    return isbn, qr_pages


def _save_pdf_without_pages(src: Path, dst: Path, pages_to_remove: set[int]) -> None:
    """将 src 保存到 dst，删除 pages_to_remove 中指定的页面。"""
    if not pages_to_remove:
        shutil.copy2(src, dst)
        return
    doc = fitz.open(str(src))
    try:
        for i in sorted(pages_to_remove, reverse=True):
            doc.delete_page(i)
        doc.save(str(dst))
    finally:
        doc.close()


def _process_one(pdf_path: Path, output_dir: Path) -> tuple[str, str | None, str]:
    """处理单个 PDF，返回 (文件名, isbn或None, 操作类型)。"""
    try:
        if _filename_already_isbn13_format(pdf_path):
            return pdf_path.name, pdf_path.stem, 'skip-already-isbn13-format'

        isbn, qr_pages = _try_pyzbar_scan(pdf_path)
        action = 'barcode-extracted'

        if isbn is None:
            isbn, qr_pages = extract_isbn_and_qr_pages_via_llm(pdf_path)
            action = 'llm-extracted'

        if isbn is None:
            dst = output_dir / pdf_path.name
            if not dst.exists():
                _save_pdf_without_pages(pdf_path, dst, qr_pages)
            return pdf_path.name, None, 'failed'

        dst = output_dir / f"{isbn}.pdf"
        if dst.exists():
            logger.warning(f"Duplicate ISBN {isbn}, skipping {pdf_path.name}")
            return pdf_path.name, isbn, 'duplicate'
        _save_pdf_without_pages(pdf_path, dst, qr_pages)
        return pdf_path.name, isbn, action

    except Exception as e:
        logger.error(f"{pdf_path.name}: {e}")
        return pdf_path.name, None, 'error'


@click.command('rename-llm')
@click.argument('input_dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output_dir', type=click.Path(file_okay=False, path_type=Path))
@click.option('--workers', '-w', default=4, show_default=True,
              help='并发数（每个 worker 消耗一份 API 配额）')
@click.option('--verbose', '-v', is_flag=True)
def main(input_dir: Path, output_dir: Path, workers: int, verbose: bool) -> None:
    """使用视觉模型将 PDF 重命名为 <ISBN-13>.pdf。

    INPUT_DIR   待处理 PDF 所在目录
    OUTPUT_DIR  重命名后 PDF 的输出目录
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
    )

    if not (DEFAULT_API_KEY or os.environ.get('ANTHROPIC_API_KEY')):
        logger.error("缺少 API Key —— 请设置 DEFAULT_API_KEY 或环境变量 ANTHROPIC_API_KEY")
        raise click.Abort()

    output_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(input_dir.glob('*.pdf'))
    if not pdfs:
        logger.warning(f"No PDFs in {input_dir}")
        return

    logger.info(f"Found {len(pdfs)} PDFs → {output_dir} (model={MODEL})")

    counters = {'skip-already-isbn13-format': 0, 'barcode-extracted': 0,
                'llm-extracted': 0, 'failed': 0, 'duplicate': 0, 'error': 0}
    failed_names: list[str] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_process_one, p, output_dir): p for p in pdfs}
        for future in as_completed(futures):
            name, isbn, action = future.result()
            counters[action] = counters.get(action, 0) + 1
            if action == 'skip-already-isbn13-format':
                click.echo(f"  SKIP    {name}  (already ISBN-13 format)")
            elif action == 'barcode-extracted':
                click.echo(f"  BARCODE {name} → {isbn}.pdf")
            elif action == 'llm-extracted':
                click.echo(f"  LLM     {name} → {isbn}.pdf")
            elif action == 'duplicate':
                click.echo(f"  DUP     {name}  (ISBN {isbn} already exists)")
            elif action == 'failed':
                failed_names.append(name)
                click.echo(f"  ----    {name}  (no ISBN found)")
            elif action == 'error':
                failed_names.append(name)
                click.echo(f"  ERR     {name}")

    if failed_names:
        (output_dir / 'failed_isbn.log').write_text('\n'.join(sorted(failed_names)))

    logger.info(
        f"Done: skip={counters.get('skip-already-isbn13-format', 0)}, "
        f"barcode={counters.get('barcode-extracted', 0)}, "
        f"llm={counters.get('llm-extracted', 0)}, "
        f"failed={counters.get('failed', 0)}, "
        f"duplicate={counters.get('duplicate', 0)}, "
        f"error={counters.get('error', 0)}"
    )
