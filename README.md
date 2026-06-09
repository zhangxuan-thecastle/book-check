# Book-Check

扫描书稿 PDF 的自动化清洗流水线：**按 ISBN-13 重命名 → 删除二维码页 → 裁黑边 / 边缘清洗 / 色彩校正**，输出一批以 ISBN 命名的标准化 PDF。

整条流水线的总入口是 [`main.py`](main.py)。

---

## 流水线总览

```
INPUT_DIR（原始扫描件，如 004-0275.pdf）
    │
    │  步骤一  rename_llm._process_one
    │  · 按 ISBN-13 重命名
    │  · 删除二维码页
    ▼
<临时目录>/step1_renamed/<ISBN-13>.pdf
    │
    │  步骤二  fix_color._process_one
    │  · 方向纠正（90° / 180°）
    │  · 裁黑边 + 边缘清洗 + 黄色调校正
    ▼
OUTPUT_DIR（干净的标准化 PDF）
```

> **关于步骤编号**：本流水线实际只用到两个模块——重命名（`rename_llm`）与
> 修图（`fix_color`）。仓库里的 `step1_rename.py` / `step2_clean.py` 是早期遗留、
> **未被使用**的模块。另注意 `main.py` 的日志里修图这步仍打印为 `Step 3`（历史标签），
> 与本文档的「步骤二」是同一步。

每一步都用 `ThreadPoolExecutor` 做文件级并发；中间产物默认写入系统临时目录，
运行结束自动清理（除非加 `--keep-intermediate`）。

---

## 安装

### Python 依赖

本项目用 [uv](https://docs.astral.sh/uv/) 管理：

```bash
uv sync
```

### 系统依赖（pip 装不了，必须单独安装）

| 工具 | 用途 | 安装（Debian/Ubuntu） |
|------|------|----------------------|
| **tesseract**（含 `osd` 语言包） | 步骤二的 180° 方向检测 | `apt install tesseract-ocr` |
| **libzbar0** | 步骤一的条码 / 二维码扫描（`pyzbar` 依赖） | `apt install libzbar0` |

> ✅ **`pyzbar` 已在依赖中声明**（`uv sync` 会自动装），但它仍需系统库 `libzbar0`。
> 若 `libzbar0` 缺失，`pyzbar` 导入会失败，代码 `try/except` 兜底，直接跳过条码、
> 走 LLM 提取（更慢、消耗 API 配额）。
>
> ⚠️ 缺 `tesseract` 时方向检测会静默返回「不翻转」，不会报错，只是不纠正倒置页。

---

## 使用

```bash
uv run python main.py <INPUT_DIR> <OUTPUT_DIR> [选项]
```

| 选项 | 默认 | 说明 |
|------|------|------|
| `-w, --workers` | `4` | 文件级并发数（步骤一每个 worker 消耗一份 API 配额） |
| `--keep-intermediate` | 关 | 保留中间产物到 `<OUTPUT_DIR>/_stages/step1_renamed/`，便于排查 |
| `--dpi` | `300` | 步骤二输出 DPI |
| `-v, --verbose` | 关 | DEBUG 日志 |

示例：

```bash
# 标准跑法
uv run python main.py ./data/raw ./data/clean

# 保留中间产物 + 8 并发 + 调试日志
uv run python main.py ./data/raw ./data/clean -w 8 --keep-intermediate -v
```

输出：

- `OUTPUT_DIR/<ISBN-13>.pdf`：最终成品。
- `OUTPUT_DIR/failed_fix.log`：步骤二处理失败的文件名清单（若有）。
- 步骤一无法提取 ISBN 的文件**仍会保留**（以原文件名写出，已删二维码页），
  但**不会进入步骤二**（步骤二只处理 `step1_renamed/` 下的 `*.pdf`，而失败件
  落在 `OUTPUT_DIR` 顶层）。

---

## 步骤一：按 ISBN-13 重命名 + 删二维码页

代码：[`src/book_check/rename_llm.py`](src/book_check/rename_llm.py)（`_process_one`）

对每个 PDF 依次尝试，命中即止：

1. **文件名已是 ISBN-13 格式 → 直接跳过**
   去掉 `-`/空格后匹配 `97[89]\d{10}` 即视为已命名（**不校验校验位**），
   原样复制，不读内容、不调 LLM。对应日志 `SKIP`。

2. **`pyzbar` 扫条码（快速路径）**
   渲染前 5 页（`QR_CHECK_PAGES=5`，`RENDER_DPI=120`）：
   - **第 1 页**的条码若能解析为 ISBN-13（978/979 开头、13 位、校验位正确）
     或 ISBN-10（校验通过后转 ISBN-13），即作为文件名。对应日志 `BARCODE`。
   - 同时记录前 5 页中**含二维码（QRCODE）的页**，留待删除。

3. **LLM 兜底（条码失败时）**
   把前 5 页一次性渲染成 JPEG（base64）发给视觉模型，要求它同时：
   - 从第 1 页提取 ISBN（ISBN-10 自动转 ISBN-13）；
   - 列出含二维码的页码。
   对应日志 `LLM`。

4. **保存**
   - 成功（barcode 或 LLM）→ 删二维码页后另存为 `<ISBN-13>.pdf`。
   - 目标 ISBN 已存在 → 判为重复，跳过（日志 `DUP`）。
   - 始终找不到 ISBN → 以原名保存（仍删二维码页），日志 `FAIL`。
   - 抛异常 → 日志 `ERR`。

ISBN 的校验 / 转换逻辑见 [`src/book_check/isbn.py`](src/book_check/isbn.py)
（标准校验位算法，ISBN-10 → 978 前缀 ISBN-13）。

### LLM / 代理配置

`rename_llm.py` 顶部的常量控制接入方式：

| 常量 | 含义 |
|------|------|
| `MODEL` | 实际使用的模型（当前为 `gemini-2.5-pro`，经第三方代理转发） |
| `DEFAULT_BASE_URL` | 代理地址，留空则回退环境变量 `ANTHROPIC_BASE_URL` |
| `DEFAULT_API_KEY` | API Key，留空则回退环境变量 `ANTHROPIC_API_KEY` |
| `DEFAULT_USE_BEARER_AUTH` | 代理用 OpenAI 风格 `Authorization: Bearer` 时设 `True` |
| `DEFAULT_TIMEOUT` | 请求超时（秒），默认 1200 |

> 🔐 **安全提示**：当前源码中**硬编码了一个 API Key**。建议改为留空 `DEFAULT_API_KEY`
> 并通过环境变量 `ANTHROPIC_API_KEY` 注入，避免密钥随仓库泄露。

---

## 步骤二：方向纠正 + 裁黑边 + 色彩校正

代码：[`src/book_check/fix_color.py`](src/book_check/fix_color.py)（`process_pdf`）

逐页渲染为图（`OUTPUT_DPI=300`）→ 方向纠正 → 去黑边 → 线性拉伸去黄 →
以 JPEG（`quality=95`）重新写回 PDF 页面。

### 1. 方向纠正——分两种，机制完全不同

**① 横向页（90°）：靠长宽比，不用 OCR**

```python
if w > h:
    img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
```

宽 > 高即判为横放，逆时针转 90°。简单可靠，与 Tesseract 无关。

**② 倒置页（180°）：Tesseract OSD @ 200 DPI + 置信度阈值**

只检测并修正 **180°**，**故意跳过 90°/270°**（横排表格等是有意横放，不应纠正）。
调用：

```python
tesseract <img> - --oem 0 --psm 0 -l osd --dpi 200
```

- `--psm 0`：只做方向 / 脚本检测，不识别文字内容。
- `OSD_DPI=200`：方向检测无需 300 DPI 的清晰度，降到 200 省时间。
- 检测在后台线程池（`OSD_WORKERS=4`）**预扫描所有页**，主循环处理当前页时
  后续页的 OSD 已并行算完，基本消除等待。

**关键判据（容易被漏掉的反直觉点）**：
**不能只信 Tesseract 输出的 `Rotate: 180`**。在密排汉字页上，Tesseract 常把
汉字误识别为倒置日文而**误报 180°，且置信度反而偏高**。因此真正的判定是
**`Rotate==180` 且 `Orientation confidence < 0.5`（`OSD_CONF_THRESHOLD`）两条同时成立**才翻转：

> 实测：真正倒置页文字少、OSD 拿不准 → `conf ≈ 0.22`；
> 误报页（正常汉字被当成日文）→ `conf ≥ 0.64`。阈值 0.5 可精确区分。
> 即——**置信度越低，反而越可能是真倒置**。

Tesseract 不可用或超时（30s）一律返回「不翻转」，保证不会因环境问题误翻。

### 2. 裁黑边（`remove_black_borders`）

两遍扫描，逐边判定连续黑边：

- 一行/一列被判为「黑边」需满足：整行暗像素比例 ≥ `0.70`，**或** 左右多档边缘条带
  （5%/10%/20%）暗度 ≥ `0.35`（应对窄黑边 / 渐变黑边）。
- 扫描时容忍最多 `MAX_BORDER_GAP=2` 行/列的间断；单边最多裁掉 `MAX_BORDER_RATIO=8%`。
- **第二遍消除串扰**：判定上下边时只在「已剔除左右黑条」的列范围内统计，反之亦然，
  避免贯穿整高的侧边黑条把页顶/页底的白边误判成黑边裁掉。

### 3. 色彩校正 / 去黄（`linear_stretch`）

- **背景估计（rolling-ball）**：下采样后用膨胀 + 高斯模糊估出纸张背景光照，
  迭代一次剔除文字再估一遍，得到平滑背景场。
- **线性拉伸**：用背景场把每个像素归一化（除以背景 × `white_anchor`），
  压暗背景、提亮纸白；低于背景下限的暗区按权重保留原值，避免噪声被拉爆。
- **LAB 背景去色（`_suppress_bg_chroma`）**：在 LAB 空间把「高亮度 + 低彩度」的
  背景像素的 a/b 通道拉回中性灰，专门压扫描件的黄色调，而不动正文文字的颜色。

### 4. 写回 PDF 的坑

用 `fitz.Pixmap` 构造图像再 `insert_image`，**而非**直接塞 JPEG 流——
后者会让 PyMuPDF 自动附加 ICC profile，导致部分查看器把整页显示成全白。

---

## 关键常量速查

| 常量 | 文件 | 默认 | 含义 |
|------|------|------|------|
| `QR_CHECK_PAGES` | `rename_llm.py` | 5 | 扫描前 N 页找 ISBN / 二维码 |
| `RENDER_DPI` | `rename_llm.py` | 120 | 步骤一渲染 DPI |
| `MODEL` | `rename_llm.py` | `gemini-2.5-pro` | 视觉提取模型 |
| `OUTPUT_DPI` | `fix_color.py` | 300 | 步骤二输出 DPI |
| `OSD_DPI` | `fix_color.py` | 200 | 方向检测渲染 DPI |
| `OSD_CONF_THRESHOLD` | `fix_color.py` | 0.5 | 低于此置信度才判 180° 倒置 |
| `OSD_WORKERS` | `fix_color.py` | 4 | OSD 预扫描线程数 |
| `JPEG_QUALITY` | `fix_color.py` | 95 | 输出页 JPEG 质量 |

---

## 单步运行 / 其他入口

`uv sync` 后会安装两个 console 命令（见 `pyproject.toml` 的 `[project.scripts]`）：

| 命令 | 等价模块 | 作用 |
|------|----------|------|
| `book-rename-llm` | `book_check.rename_llm:main` | 仅步骤一：按 ISBN 重命名 + 删二维码页 |
| `book-fix` | `book_check.fix_color:main` | 仅步骤二：本地目录批量修图 |

```bash
book-rename-llm <INPUT_DIR> <OUTPUT_DIR>
book-fix <INPUT_DIR> <OUTPUT_DIR>
```

此外 `fix_only.py` 提供带 TOS（`tos://`）支持的修图入口（仅步骤二，可直接读写对象存储）：

```bash
uv run python fix_only.py <INPUT_DIR> <OUTPUT_DIR>
uv run python fix_only.py tos://bucket/src/ tos://bucket/dst/
```

---

## 已知问题 / 待办

- [ ] `rename_llm.py` 硬编码了 API Key，应迁移到环境变量；**git push 前务必勿提交**。
- [ ] `step1_rename.py` / `step2_clean.py` 为早期遗留、未被流水线使用的模块，可考虑清理。
