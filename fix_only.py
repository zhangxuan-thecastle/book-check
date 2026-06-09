"""对已有 ISBN 文件名的 PDF 目录直接执行修图（裁黑边、边缘清洗、黄色调校正）。

用法（本地目录）：
    uv run python fix_only.py <INPUT_DIR> <OUTPUT_DIR> [选项]

用法（TOS 路径，以 tos:// 开头）：
    uv run python fix_only.py tos://bucket/src/prefix/ tos://bucket/dst/prefix/ [选项]
"""

import logging
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click

from book_check.fix_color import _process_one, OUTPUT_DPI

logger = logging.getLogger(__name__)


# ── TOS helpers ───────────────────────────────────────────────────────────────

def _list_tos_pdfs(tos_prefix: str) -> list[str]:
    """返回 tos_prefix 下所有 .pdf 对象的完整 tos:// 地址。"""
    result = subprocess.run(
        ["tosutil", "ls", tos_prefix],
        capture_output=True, text=True, check=True,
    )
    keys = []
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("tos://") and parts[0].lower().endswith(".pdf"):
            keys.append(parts[0])
    return keys


def _process_tos_file(
    tos_src_key: str,
    tos_dst_prefix: str,
    in_dir: Path,
    out_dir: Path,
    dpi: int,
) -> tuple[str, bool]:
    """下载 → 处理 → 上传 → 清理，返回 (filename, success)。"""
    filename = tos_src_key.rstrip("/").split("/")[-1]
    local_in = in_dir / filename
    local_out = out_dir / filename
    try:
        # 1. 下载
        subprocess.run(
            ["tosutil", "cp", tos_src_key, str(local_in)],
            check=True, capture_output=True,
        )

        # 2. 处理（写到 out_dir/filename）
        _, ok = _process_one(local_in, out_dir, dpi=dpi)
        if not ok or not local_out.exists():
            return filename, False

        # 3. 上传
        tos_dst_key = tos_dst_prefix.rstrip("/") + "/" + filename
        subprocess.run(
            ["tosutil", "cp", str(local_out), tos_dst_key],
            check=True, capture_output=True,
        )
        return filename, True

    except Exception as e:
        logger.error(f"{filename}: {e}")
        return filename, False

    finally:
        # 4. 清理本地临时文件
        local_in.unlink(missing_ok=True)
        local_out.unlink(missing_ok=True)


# ── CLI ───────────────────────────────────────────────────────────────────────

@click.command("fix-only")
@click.argument("input_path")
@click.argument("output_path")
@click.option("--workers", "-w", default=10, show_default=True, help="并发 worker 数")
@click.option("--dpi", default=OUTPUT_DPI, show_default=True, help="输出 DPI")
@click.option("--verbose", "-v", is_flag=True)
def main(input_path: str, output_path: str, workers: int, dpi: int, verbose: bool) -> None:
    """裁黑边 + 边缘清洗 + 色彩校正 PDF。

    \b
    INPUT_PATH   本地目录 或 tos://bucket/prefix/
    OUTPUT_PATH  本地目录 或 tos://bucket/prefix/
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    use_tos = input_path.startswith("tos://") or output_path.startswith("tos://")

    if use_tos:
        _run_tos(input_path, output_path, workers, dpi)
    else:
        _run_local(Path(input_path), Path(output_path), workers, dpi)


def _run_local(input_dir: Path, output_dir: Path, workers: int, dpi: int) -> None:
    if not input_dir.exists():
        raise click.BadParameter(f"本地路径不存在: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        logger.warning(f"No PDFs found in {input_dir}")
        return

    logger.info(f"Found {len(pdfs)} PDF(s), starting fix pipeline ...")
    ok, failed = 0, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_process_one, p, output_dir, dpi=dpi): p for p in pdfs}
        for future in as_completed(futures):
            name, result = future.result()
            if result:
                ok += 1
                click.echo(f"  OK   {name}")
            else:
                failed.append(name)
                click.echo(f"  FAIL {name}")

    logger.info(f"Done: {ok} OK, {len(failed)} failed")
    if failed:
        (output_dir / "failed_fix.log").write_text("\n".join(sorted(failed)))


def _run_tos(src_prefix: str, dst_prefix: str, workers: int, dpi: int) -> None:
    logger.info(f"列举 TOS 文件: {src_prefix}")
    keys = _list_tos_pdfs(src_prefix)
    if not keys:
        logger.warning("TOS 路径下未找到任何 PDF 文件。")
        return
    logger.info(f"共 {len(keys)} 个 PDF，并发 {workers} 开始处理 ...")

    with tempfile.TemporaryDirectory(prefix="fix_only_") as tmp:
        in_dir = Path(tmp) / "in"
        out_dir = Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()

        ok, failed = 0, []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_process_tos_file, key, dst_prefix, in_dir, out_dir, dpi): key
                for key in keys
            }
            for future in as_completed(futures):
                filename, result = future.result()
                if result:
                    ok += 1
                    click.echo(f"  OK   {filename}")
                else:
                    failed.append(filename)
                    click.echo(f"  FAIL {filename}")

    logger.info(f"Done: {ok} OK, {len(failed)} failed")
    if failed:
        log_path = Path("failed_fix_tos.log")
        log_path.write_text("\n".join(sorted(failed)))
        click.echo(f"\n失败文件（已写入 {log_path}）：")
        for name in sorted(failed):
            click.echo(f"  {name}")


if __name__ == "__main__":
    main()
