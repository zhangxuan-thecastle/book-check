"""流水线总入口：依次执行步骤一 → 步骤三。

用法：
    uv run python main.py <INPUT_DIR> <OUTPUT_DIR> [选项]

流水线：
    INPUT_DIR（原始扫描件）
        ↓ 步骤一  按 ISBN-13 重命名，删除二维码页
    <中间目录>/step1_renamed
        ↓ 步骤三  裁切黑边、边缘清洗、黄色调校正
    OUTPUT_DIR（干净的标准化 PDF）
"""

import logging
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import click

from book_check.rename_llm import _process_one as step1_process_one
from book_check.rename_llm import MODEL as STEP1_MODEL
from book_check.fix_color import _process_one as step2_process_one
from book_check.fix_color import OUTPUT_DPI

logger = logging.getLogger(__name__)


def _run_stage(label: str, fn, pdfs: list[Path], out_dir: Path,
               workers: int, **fn_kwargs) -> tuple[int, list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, p, out_dir, **fn_kwargs): p for p in pdfs}
        for future in as_completed(futures):
            name, result = future.result()
            if result:
                ok += 1
                click.echo(f"  [{label}] OK  {name}")
            else:
                failed.append(name)
                click.echo(f"  [{label}] -- {name}")
    return ok, failed


@click.command('book-check')
@click.argument('input_dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output_dir', type=click.Path(file_okay=False, path_type=Path))
@click.option('--workers', '-w', default=4, show_default=True,
              help='Parallel workers')
@click.option('--keep-intermediate', is_flag=True,
              help='Keep intermediate stage outputs in <output_dir>/_stages')
@click.option('--dpi', default=OUTPUT_DPI, show_default=True,
              help='Output DPI for Step 3')
@click.option('--verbose', '-v', is_flag=True)
def main(input_dir: Path, output_dir: Path, workers: int,
         keep_intermediate: bool, dpi: int, verbose: bool) -> None:
    """Run the full pipeline: rename → fix.

    \b
    INPUT_DIR    directory with original scanned PDFs (e.g. 004-0275.pdf)
    OUTPUT_DIR   directory to write final cleaned PDFs (named by ISBN-13)
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    pdfs_in = sorted(input_dir.glob('*.pdf'))
    if not pdfs_in:
        logger.warning(f"No PDFs found in {input_dir}")
        return

    logger.info(f"Pipeline start: {len(pdfs_in)} PDF(s) from {input_dir}")

    if keep_intermediate:
        stages_root = output_dir / '_stages'
        stages_root.mkdir(parents=True, exist_ok=True)
        cleanup_root = None
    else:
        cleanup_root = Path(tempfile.mkdtemp(prefix='book-check-'))
        stages_root = cleanup_root

    stage1_dir = stages_root / 'step1_renamed'

    try:
        # ── Step 1 ──
        logger.info(f"─── Step 1: rename by ISBN (skip already-named, LLM={STEP1_MODEL} otherwise) ───")
        stage1_dir.mkdir(parents=True, exist_ok=True)
        skip_n, barcode_n, llm_n, dup_n, fail_n, err_n = 0, 0, 0, 0, 0, 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(step1_process_one, p, stage1_dir): p for p in pdfs_in}
            for future in as_completed(futures):
                name, isbn, action = future.result()
                if action == 'skip-already-isbn13-format':
                    skip_n += 1
                    click.echo(f"  [1] SKIP    {name}  (already ISBN-13 format)")
                elif action == 'barcode-extracted':
                    barcode_n += 1
                    click.echo(f"  [1] BARCODE {name} → {isbn}.pdf")
                elif action == 'llm-extracted':
                    llm_n += 1
                    click.echo(f"  [1] LLM     {name} → {isbn}.pdf")
                elif action == 'duplicate':
                    dup_n += 1
                    click.echo(f"  [1] DUP     {name}  (ISBN {isbn} already exists)")
                elif action == 'error':
                    err_n += 1
                    click.echo(f"  [1] ERR     {name}")
                else:  # 'failed'
                    fail_n += 1
                    click.echo(f"  [1] FAIL    {name}  (no ISBN found)")
        logger.info(f"Step 1 done: skip={skip_n}, barcode={barcode_n}, llm={llm_n}, "
                    f"dup={dup_n}, fail={fail_n}, err={err_n}")

        stage1_pdfs = sorted(stage1_dir.glob('*.pdf'))
        if not stage1_pdfs:
            logger.error("No PDFs to continue with after Step 1")
            return

        # ── Step 3 ──
        logger.info(f"─── Step 3: crop borders + edge-wash + recolor ───")
        ok3, failed3 = _run_stage('3', step2_process_one, stage1_pdfs, output_dir,
                                   workers, dpi=dpi)
        logger.info(f"Step 3 done: {ok3} OK, {len(failed3)} failed")
        if failed3:
            (output_dir / 'failed_fix.log').write_text('\n'.join(sorted(failed3)))

        logger.info(f"Pipeline complete: final outputs in {output_dir}")

    finally:
        if cleanup_root is not None and cleanup_root.exists():
            shutil.rmtree(cleanup_root, ignore_errors=True)


if __name__ == '__main__':
    main()
