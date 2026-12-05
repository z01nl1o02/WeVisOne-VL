# WeVisOne-VL 本地运行环境与迁移指南

> 适用场景：Windows / 纯 CPU 推理（路径 A），所有依赖集中在本项目目录内，不污染系统全局环境。
> 本文档不包含任何机器特定绝对路径，全部使用项目相对路径。

---

## 0. 方案概述

| 项 | 说明 |
|---|---|
| 方案 | 路径 A：**纯 CPU 推理**，torch 官方 CPU wheel，全程不依赖显卡/驱动 |
| 选型原因 | 本机显卡驱动较旧（仅支持 CUDA 11.1），而项目 pin 的 torch 2.11 已无 CUDA 11 wheel，GPU 路径需要动驱动或破坏版本 pin（见 §6 路径 B） |
| 运行规格 | WeVisOne-VL-**2B**（官方最小规格，仅有 2B/4B 两档，无更小模型和量化版） |
| 备选方案 | 路径 B：torch 2.7.1+cu118 GPU 推理，**已实测可用**（见 §6），8GB 显存用 2B/fp16 |
| 已验证功能 | CLI 推理、Gradio demo、检测/指点/OCR 任务 |
| 不可用功能 | vLLM 后端、flash-attn、DeepSpeed/verl 训练（Linux + 新架构 GPU 专属） |
| 硬件要求 | 任意 x86-64 CPU（建议 ≥4 核）；**内存 ≥16GB**（模型 fp32 常驻约 9GB）；磁盘 ≥10GB |

## 1. 目录布局（全部在项目目录内）

```text
WeVisOne-VL/
├── setenv.sh / setenv.bat   # 环境变量脚本（已 gitignore，迁移时需手动一并拷走）
├── .venv/                   # 路径 A：CPU 虚拟环境（已 gitignore，新机器重建）
├── .venv-gpu/               # 路径 B：GPU 虚拟环境（torch 2.7.1+cu118，已 gitignore）
├── .uv-python/              # uv 管理的 Python 解释器（已 gitignore，新机器重建）
├── .uv-cache/               # wheel 下载缓存（可随时删，仅影响下次下载速度）
├── .hf_cache/               # HuggingFace 缓存（本地模型加载不经过它，仅备用）
├── checkpoints/
│   └── WeVisOne-VL-2B/      # 模型权重（约 4.6GB，迁移的核心资产）
└── outputs/                 # 推理输出（gitignore）
```

## 2. 前置条件

1. **uv**（推荐，负责管理 Python 解释器和虚拟环境）：
   ```powershell
   # Windows PowerShell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   任意能进 PATH 的 uv 0.12+ 均可。也可改用系统 Python 3.10–3.13 + `python -m venv`（命令见 §3.2 备选）。
2. **网络**：若 PyPI 官方源直连超时（国内常见），步骤中的命令已给出镜像源备选；模型下载同理（官方站不通时用镜像站，见 §3.4）。

## 3. 安装步骤（全新机器）

### 3.1 创建虚拟环境（含 Python 3.12，解释器落在项目内）

Git Bash：
```bash
cd <项目根目录>
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
export UV_CACHE_DIR="$PWD/.uv-cache"
uv venv .venv --python 3.12
```

备选（已有系统 Python ≥3.10 时）：
```bash
python -m venv .venv
```

### 3.2 安装依赖

> 关键点：Windows 上 PyPI 的 torch wheel **默认就是 CPU 版**，无需额外索引源，天然符合路径 A。

```bash
# 激活（Git Bash）：
source .venv/Scripts/activate          # Windows
# source .venv/bin/activate            # Linux/macOS

# 首选 PyPI 官方源：
uv pip install --python .venv/Scripts/python.exe -e ".[demo]"

# 若官方源超时，换镜像源：
uv pip install --python .venv/Scripts/python.exe \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple -e ".[demo]"
```

安装内容：torch 2.11.0+cpu、transformers 5.12.1、accelerate、gradio（demo extra）、pycocotools、supervision 等全部固定版本 pin。

说明：
- `triton`/`vllm` 在 requirements 中标记为非 Windows 平台，Windows 下自动跳过，属预期。
- 仅做评测脚本时需另装：`uv pip install opencv-python shapely`（demo 阶段不需要）。

### 3.3 环境变量（已在项目内提供）

`setenv.sh`（Git Bash：`source setenv.sh`）/ `setenv.bat`（cmd：直接运行）内容：

| 变量 | 值 | 用途 |
|---|---|---|
| `UV_PYTHON_INSTALL_DIR` | `<项目>/.uv-python` | uv 的 Python 解释器装进项目 |
| `UV_CACHE_DIR` | `<项目>/.uv-cache` | wheel 缓存进项目 |
| `HF_HOME` | `<项目>/.hf_cache` | HF 缓存进项目 |
| `HF_ENDPOINT` | `https://hf-mirror.com` | HF 国内镜像 |
| `WEVISONE_MODEL` | `<项目>/checkpoints/WeVisOne-VL-2B` | CLI/demo 的默认模型路径 |

### 3.4 模型权重下载（共 11 个文件，约 4.6GB）

**方式一：脚本下载（推荐先试，含断点续传）**
```bash
source setenv.sh
.venv/Scripts/python.exe -c "
from huggingface_hub import snapshot_download
snapshot_download('tencent/WeVisOne-VL-2B', local_dir='checkpoints/WeVisOne-VL-2B', max_workers=4)
"
```

**方式二：下载器/网盘工具（脚本下载大文件速度慢时）**

10 个小文件用方式一先拿到，最大的权重文件用外部下载器单独拉取：

- 镜像站地址：`https://hf-mirror.com/tencent/WeVisOne-VL-2B/resolve/main/model.safetensors`
- 官方站地址：`https://huggingface.co/tencent/WeVisOne-VL-2B/resolve/main/model.safetensors`
- 保存到：`checkpoints/WeVisOne-VL-2B/model.safetensors`

**完整性校验（二进制必须完全一致）**：
```text
大小:   4,883,565,184 字节
SHA256: 5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e
```

校验命令：
```bash
certutil -hashfile checkpoints/WeVisOne-VL-2B/model.safetensors SHA256   # cmd
sha256sum checkpoints/WeVisOne-VL-2B/model.safetensors                   # Git Bash
```

### 3.5 验证安装

```bash
# ① 版本确认
.venv/Scripts/python.exe -c "import torch; print(torch.__version__)"
# 期望输出: 2.11.0+cpu   （+cpu 后缀即为路径 A 正确形态）

# ② 官方 checkpoint 校验
.venv/Scripts/python.exe scripts/verify_checkpoint.py checkpoints/WeVisOne-VL-2B
# 期望: 仅报 1 条已知错误（见 §7.1），其余全部通过

# ③ 端到端推理（首次运行含冷加载，可能需数分钟）
.venv/Scripts/wevisone-vl.exe \
    --model checkpoints/WeVisOne-VL-2B \
    --image demo/examples/images/dogs.jpg \
    --task detection --query "dog" \
    --output-dir outputs/test
# 期望: 输出 <ref>dog</ref><box>...4 个坐标框...</box> 并保存可视化
```

## 4. 日常使用

### CLI 推理
```bash
source setenv.sh && source .venv/Scripts/activate
wevisone-vl --image <图片路径> --task detection --query "dog" --output-dir outputs/test
# task 可选: detection referring point count_box count_point
#           segmentation matting ocr ocr_grounding visual_prompt freeform
```

### Gradio 交互 demo
```bash
source setenv.sh
export GRADIO_ANALYTICS_ENABLED=False HF_HUB_OFFLINE=1   # 禁遥测/禁外网，加速启动
.venv/Scripts/python.exe demo/app.py \
    --model checkpoints/WeVisOne-VL-2B \
    --device cpu --server-name 127.0.0.1 --server-port 7860
# 浏览器访问 http://127.0.0.1:7860
```

GPU 环境（路径 B）：把解释器换成 `.venv-gpu/Scripts/python.exe`，并追加 `--device cuda:0 --dtype float16`（需 §7.5 补丁）。

### 批量推理（推荐：加载一次，跑多张）
```python
from wevisone_vl.engine import WeVisOneVL
engine = WeVisOneVL("checkpoints/WeVisOne-VL-2B", device="cpu")
r = engine.predict_batch(["demo/examples/images/dogs.jpg", ...], task="detection", query="dog")
```

## 5. 性能参考（实测，2B / fp32 / CPU）

| 环节 | 冷启动 | 热缓存/常驻 |
|---|---|---|
| 加载权重 | 可达 3 分钟（磁盘冷读 + 杀软扫描） | **约 7 秒** |
| 单图推理 | — | **24–101 秒**（取决于答案 token 长度：检测短、密集指点长） |
| 单图推理（路径 B，GPU fp16） | — | **4.6–10.8 秒**（检测 4.6s / OCR 6.4s / 密集指点 10.8s，提速 5–9 倍） |
| 显存占用（路径 B） | — | 约 5.1GB / 8GB（2B fp16 常驻） |

调优手段：
1. 让模型常驻（demo / `predict_batch`），避免反复加载——收益最大；
2. 引擎构造参数 `max_pixels` 调小可减少视觉 token 数（换速度，牺牲密集小目标精度）；
3. 杀软实时扫描拖慢冷加载时，可考虑给项目目录加排除项（自行权衡安全风险）。

## 6. 路径 B：不升驱动的 GPU 方案（已实测可用）

### 6.1 原理与约束

| 事实 | 推论 |
|---|---|
| 旧驱动仅支持 CUDA 11.1，但 CUDA 11.x 有小版本兼容机制（驱动 ≥456.38 即可跑任意 11.x wheel） | **cu118 wheel 可用** |
| CUDA 12.x wheel 需要驱动 ≥527.41；GeForce 无驱动向前兼容包 | torch 2.8+ 全系（cu126/cu128/cu130）**不可用** |
| torch 自 2.8 起移除 cu118 构建渠道 | 项目 pin 的 torch 2.11 **不可能**在旧驱动上用 GPU |
| cu118 构建的内核列表明确包含 sm_61 | Pascal（GTX 10 系）有 GPU 加速可能 |

结论：**把 torch 降级到 2.7.x + cu118** 是唯一不动驱动的 GPU 路径，但破坏版本 pin，需自行承担兼容风险。

### 6.2 搭建步骤（独立环境，不影响路径 A）

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python" UV_CACHE_DIR="$PWD/.uv-cache"

# ① 独立 venv
uv venv .venv-gpu --python 3.12

# ② 先装 GPU 版 torch（torchvision 版本必须与 torch 2.7 配套为 0.22.x）
#    官方源 download.pytorch.org 在国内常超时，推荐阿里云 wheel 镜像（find-links 方式，实测约 35MB/s）：
uv pip install --python .venv-gpu/Scripts/python.exe \
    --find-links https://mirrors.aliyun.com/pytorch-wheels/cu118/ \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    torch==2.7.1 torchvision==0.22.1

# ③ 项目本体跳过依赖安装（避免把 torch 又升回 2.11），其余依赖按 requirements 手动补齐（去掉 torch/torchvision 两行）
uv pip install --python .venv-gpu/Scripts/python.exe --no-deps -e ".[demo]"
uv pip install --python .venv-gpu/Scripts/python.exe \
    accelerate==1.14.0 huggingface-hub==1.21.0 matplotlib==3.11.0 numpy==2.2.6 \
    Pillow==12.2.0 pycocotools==2.0.11 qwen_vl_utils==0.0.14 safetensors==0.8.0 \
    scipy==1.18.1 supervision==0.31.0 transformers==5.12.1 gradio==6.30.0
```

### 6.3 验证与使用

```bash
# ① 架构支持确认（必须包含 sm_61）
.venv-gpu/Scripts/python.exe -c "import torch; print(torch.cuda.get_arch_list()); print(torch.cuda.is_available())"

# ② 小张量实跑
.venv-gpu/Scripts/python.exe -c "import torch; print((torch.randn(64,64,device='cuda')@torch.randn(64,64,device='cuda')).sum().item())"

# ③ CLI 推理（Pascal 不支持 bf16，必须显式 float16；显存 8GB 只够 2B）
.venv-gpu/Scripts/wevisone-vl.exe --model checkpoints/WeVisOne-VL-2B \
    --image demo/examples/images/dogs.jpg --task detection --query "dog" \
    --device cuda:0 --dtype float16 --output-dir outputs/test_gpu

# ④ Gradio demo（app.py 需带 §7.5 的 --dtype 补丁）
.venv-gpu/Scripts/python.exe demo/app.py --model checkpoints/WeVisOne-VL-2B \
    --device cuda:0 --dtype float16 --server-port 7860
```

**实测结果（2B / fp16 / GTX 1070 / 8GB）**：cuda available = True，sm_61 在 arch list 中；加载 8.3s；
dogs 检测 **4.6s**（CPU 24.1s，5.2×）、chess 密集指点 **10.8s**（CPU 101s，9.3×）、OCR **6.4s**（CPU 49.3s，7.7×）；
输出与 CPU fp32 **逐字节一致**；显存峰值约 5.1GB / 8GB。

### 6.4 风险与放弃条件

| 风险 | 说明 |
|---|---|
| transformers 5.12.1 与 torch 2.7 兼容性 | 本机**已实测通过**（import、全链路推理正常）；换机器仍建议先跑 §6.3 验证再投入 |
| 工程代码可能使用 torch 2.8+ 新 API | 需回归测试 CLI 三类任务 |
| 8GB 显存余量紧 | 大图（`max_pixels` 上限约 2000 视觉 token）时激活+KV cache 可能 OOM，需调小 `max_pixels` |
| fp16 数值 | Pascal 无 Tensor Core，fp16 仅省显存/带宽不提算力；禁止 bf16（硬件不支持） |
| 4B 模型 | fp16 权重约 9GB > 8GB 显存，GPU 路径**永远装不下** |

若 §6.3 ①② 任一步失败，放弃路径 B，继续用路径 A；两套环境互不干扰。

### 6.5 实施记录与经验教训（首机实操留档）

**实际执行顺序**（每步验证通过才进入下一步）：

```bash
# ① 建独立环境
uv venv .venv-gpu --python 3.12

# ② 安装 GPU 版 torch —— 先测速再选源！
#    官方源 download.pytorch.org 实测 45 分钟未完成 2.6GB；先用一行命令测速：
#    curl -L -s --max-time 15 -o /dev/null -w "%{speed_download} B/s\n" <wheel直链>
#    阿里云镜像实测约 35MB/s（快约 55 倍），改用 find-links 方式安装（见 §6.2 ②）

# ③ 立即做廉价可行性验证（只花 2 分钟，避免白装半小时依赖）：
#    cuda.is_available() == True 且 arch list 包含 sm_61 → 才继续

# ④ 安装其余 pinned 依赖（镜像源），装完立即 import transformers 验证兼容（§6.4 死刑判定点）

# ⑤ 项目本体用 --no-deps 安装（注意：这条命令也要带 --index-url 镜像，见教训 3）

# ⑥ CLI 推理 + 与 CPU 同图对照 → ⑦ demo 启动 → 补 --dtype 补丁（§7.5）→ 重启 → 显存验证
```

**教训清单**：

| # | 教训 | 应对/具体做法 |
|---|---|---|
| 1 | **先验证再投入**：最大的不确定性（驱动兼容、内核包含）只需装完 torch 花两分钟确认 | `torch.cuda.is_available()` + `get_arch_list()` 含 sm_61 之后才继续装其余依赖 |
| 2 | **下载源先用数据说话**：官方 pytorch 源可能超时，镜像站速度差 50 倍以上 | 安装前先 curl 测速；阿里云 pytorch-wheels 是扁平目录而非标准索引，必须用 `--find-links` 而非 `--index-url` |
| 3 | **每条联网安装命令都要显式带镜像源**：`-e .` 的构建隔离会从默认源拉 setuptools/wheel，漏带就超时 | 所有 `uv pip install` 命令统一追加 `--index-url <镜像>` |
| 4 | **安装顺序是铁律**：torch(cu118) → 其余依赖 → `--no-deps -e .` | 顺序颠倒则项目 pin 会把 torch 拉回 2.11.0，GPU 环境报废重来 |
| 5 | **bf16 陷阱**：引擎在 CUDA 设备上默认 bfloat16，Pascal 会出错 | 全程显式 `float16`；CLI 有 `--dtype`，但 demo 原版没有，需 §7.5 补丁 |
| 6 | **CPU/GPU 同图对照是免费的回归测试**：fp16 数值漂移与否一目了然 | 同一张图跑两套环境 diff 文本输出（本机实测逐字节一致） |
| 7 | **显存预算**：2B fp16 权重约 4.4GB，实测峰值 5.1GB / 8GB | 大图（高 `max_pixels`）会再涨；OOM 时先调小 `max_pixels`，勿盲目换模型 |
| 8 | **wheel 版本配对**：torch 2.7.1 ↔ torchvision 0.22.x | 混配（如 torchvision 0.26.0）会直接 import 报错 |
| 9 | **Windows 杀后台服务**：Git Bash 下 | `netstat -ano | grep ":<端口>"` 找 PID → `taskkill //F //PID <pid>`（斜杠双写转义） |

两套环境的依赖差异仅 torch/torchvision 两项，其余版本完全一致；升级普通依赖时记得两套 venv 各做一次。

## 7. 已知问题

1. **decoder 参数计数不一致**：`checkpoints/WeVisOne-VL-2B/mask_decoder.pt` 实际 296 张量 / 9,511,460 参数，而 `configs/wevisone_vl_v1_decoder.json` 契约声明 9,609,764（差 98,304）。这是官方发布物与公共配置文件的出入，**不影响运行**（引擎读 sidecar 自带 cfg），仅 `scripts/verify_checkpoint.py` 会报这一条。`seg_token_id`、`spatial_merge_size`、张量数均吻合。
2. **opencv-python 未装**：supervision 会用纯 NumPy 后备（启动 demo 时有 Warning），仅影响可视化性能，不影响正确性。
3. **首次运行极慢**：见 §5 冷启动说明。
4. **`.gitignore` 覆盖了 setenv 脚本**：git clone 不会带过来，迁移时需从旧机器目录手动拷贝（或按 §3.3 表格重写一份）。
5. **`demo/app.py` 已加本地补丁 `--dtype`**：原版构造引擎时不传 dtype，GPU 下会落到引擎默认 bfloat16（Pascal 不支持）。补丁内容：新增 `--dtype {bfloat16,float16,float32}` 参数并透传给 `WeVisOneVL`（不传 = 原默认行为，向后兼容）。若重新 clone 官方仓库，需重打此补丁或改用 `--device cpu`。

## 8. 迁移清单（新机器操作顺序）

1. 拷贝整个项目目录（至少含：代码、`checkpoints/WeVisOne-VL-2B/` 全部 11 个文件、`setenv.sh`/`setenv.bat`）；
2. 可不拷贝（新机器自动重建）：`.venv/`、`.venv-gpu/`、`.uv-python/`、`.uv-cache/`、`.hf_cache/`、`outputs/`、`demo_server*.log`；
3. 安装 uv（§2）；
4. 依次执行 §3.1 → §3.2 → §3.5 验证；
5. 需要图形界面时按 §4 启动 demo。
6. （可选）GPU 环境按 §6.2 重建 `.venv-gpu`，驱动需 ≥456.38 且 GPU 架构在 cu118 支持列表内。
