# Radiance Local AI — RX 9070 XT (16 GB) 部署与实测

在单卡 **AMD RX 9070 XT (16 GB)** + **64 GB DDR5（Linux 可用 ~59 GB）** 环境下，使用 **Radiance Omni (Linux ROCm)** 与 **Brilliance Server (Windows HIP)** 通过 `expert_tiered`（显存 + 锁页主机内存分级调度）运行大参数量 MoE / 稠密模型的配置、脚本与实测记录。

---

## 环境信息

| 项目 | Linux 环境（原生 ROCm） | Windows 环境（Brilliance HIP） |
|---|---|---|
| GPU | AMD Radeon RX 9070 XT 16 GB (`gfx1201`) | AMD Radeon RX 9070 XT 16 GB (`gfx1201`) |
| CPU / 内存 | 59 GB System RAM | Ryzen 7 9800X3D / 64 GB DDR5-6000 |
| 系统 | Ubuntu 26.04（仅使用内核自带 `amdgpu` + `/dev/kfd`，未安装系统级 ROCm） | Windows 11 Pro 26H2 |
| 推理引擎 | Radiance Omni `v3.3.0` 原生 Linux ROCm 包（自带 ROCm 运行时） | Brilliance `2026.12.31`（`radiance 2.14.0`, HIP 7.17, Mesh 优先） |
| 接口 | `http://127.0.0.1:8081/v1`（OpenAI 兼容） | `http://127.0.0.1:8081/v1`（OpenAI 兼容，单卡互斥按需切换） |

---

## 模型与实测性能

### 总览

| 模型名称 | 本机模型 ID / 别名 | 运行环境 | 量化与投机解码 | 上下文长度 | KV Cache | 显存 / 主机内存池 | 解码均速 |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4-35b-a3b` (`claude-sonnet-4-5`) | Linux / Omni v3.3.0 | IQ4R-v4 + DFlash2 (d=7) | 262,144 | `int8` | 12 GiB VRAM / 13 GiB Host（n-gram 盘读） | **140–209 tok/s** |
| **Nano-95B (IQ3R-L, 50.5G)** | `nemochonk-nano` (`nano`) | Linux / Omni v3.3.0 | IQ3R-L + Serial-MTP (d=3) | 131,072 | `fp8` | 12 GiB VRAM / 41 GiB Host | **39–50 tok/s** |
| **Nano-95B (IQ3R-L, 50.5G)** | `nemochonk-nano-iq3r-l` | Win11 / Brilliance 12.31 | IQ3R-L + MTP (d=2) | 32,768 | `fp8` | 11.45 GiB VRAM / 34.72 GiB Host（全内存） | **59.7 tok/s**（峰 160.7） |
| **Nano-95B (IQ3R-XS, 41.1G)** | `nemochonk-nano-iq3r` | Win11 / Brilliance 12.31 | IQ3R-XS + MTP (d=2) | 32,768 | `fp8` | 10.95 GiB VRAM / 26.26 GiB Host（全内存） | **75.1 tok/s**（峰 180.1） |
| **Nano-95B (BreadChonk v5 37G)** | `breadchonk-v5-37g` | Win11 / Brilliance 12.31 | `w8a8_fwht128` Downboost + MTP (d=2) | 32,768 | `fp8` | 10.95 GiB VRAM / 22.39 GiB Host（全内存） | **88.9 tok/s**（峰 185.7） |
| **Glimmer-1.5-Coder393** | `glimmer-1.5-coder393` | Win11 / Brilliance 12.31 | `IQ4R-S-v4-calib-i8head`（52L Dense） | 32,768 | `int8` | 11.31 GiB VRAM / 2.50 GiB Host（词表） | **43.5 tok/s**（峰 74.4） |

---

### Nano-95B 三款量化版本同台对比：IQ3R-L (50.5G) vs IQ3R-XS (41.1G) vs BreadChonk v5 (37G)（2027-01-02 实测）

> **核心问题**：将 **Nano-95B**（72 层 MoE + MTP）从 **50.5 GiB (IQ3R-L)** → **41.1 GiB (IQ3R-XS)** → **37.1 GiB (BreadChonk v5 37G Downboost)** 压缩后，**速度提升多少？智能程度有没有下降？**
>
> **测试口径**：Windows 11 + Brilliance `2026.12.31`（HIP 7.17），三款模型独立干净冷启并依次卸载，全内存无磁盘回退（`weights-disk-tier: false`）、纯文本（`mm-max-patches: 0`）、`32K` FP8 KV、MTP=2、`reasoning-effort: low`（思考上限 128 tok）、`temperature=0.1`，统一跑 10 项评测（含 T1/T7 共 22 组自动单元测试与 T2/T10 严格格式自动校验）。

#### 1. 速度与资源对比（分开统计首字延迟 / 解码均速 / 端到端速度 / 峰值）

| 性能指标 | Nano-95B (IQ3R-L, 50.5G) | Nano-95B (IQ3R-XS, 41.1G) | Nano-95B (BreadChonk v5 37G) | 37G 相对 IQ3R-L / XS 变化 |
|---|---:|---:|---:|---|
| 模型文件体积 | 50.48 GiB | 41.10 GiB | **37.13 GiB** | **-26.4%** / -9.7% |
| 冷加载耗时 (`load_seconds`) | 15.89 s | **13.47 s** | 13.95 s | 快 12.2% / 持平 |
| 实测 VRAM / Host 权重池 | 11.45 / 34.72 GiB | 10.95 / 26.26 GiB | **10.95 / 22.39 GiB** | 主机权重直省 **12.33 GiB** |
| 进程锁页内存 (Pinned RAM) | 37.20 GiB（余 9.38 GiB） | 30.70 GiB（余 14.76 GiB） | **29.20 GiB（余 16.25 GiB）** | **省 8.00 GiB** / 省 1.50 GiB |
| 短题首字延迟 (TTFT 均, 9 题) | 1.27 s（正文 3.92 s） | 1.00 s（正文 3.20 s） | **0.81 s（正文 2.56 s）** | **快 36.2%** / 快 19.0% |
| ~7.6K 长上下文 TTFT / Prefill | 24.08 s / 317.2 tok/s | 18.27 s / 418.4 tok/s | **13.38 s / 571.7 tok/s** | **Prefill +80.2%** / **+36.6%** |
| **解码均速 (Decode, 10 题均)** | 59.74 tok/s（引擎 59.33） | 75.12 tok/s（引擎 74.49） | **88.87 tok/s（引擎 87.95）** | **+48.8%** / **+18.3%** |
| **端到端速度 (E2E, 短 9 题 / 全 10 题)** | 53.73 / 49.31 tok/s | 67.41 / 61.97 tok/s | **78.85 / 72.51 tok/s** | **+46.8%** / **+17.0%** |
| **峰值解码速度 (Peak, 最高 / 10 题均)** | 160.7 / 107.1 tok/s | 180.1 / 132.0 tok/s | **185.7 / 145.5 tok/s** | **均峰 +35.8%** / **+10.2%** |

> 注：当桌面空闲显存更高时（如 12.78 GiB 空闲、`gpu-headroom-mib: 2560`），`Nano-95B (BreadChonk v5 37G)` 在 6 题短测中可进一步跑到 **97.0 tok/s**（单题最高 109.5 tok/s）。

#### 2. 智能程度 10 项同台横评（检验激进量化是否降智）

| 测试项 | Nano-95B (IQ3R-L, 50.5G) | Nano-95B (IQ3R-XS, 41.1G) | Nano-95B (BreadChonk v5 37G) | 智能度结论 |
|---|---|---|---|---|
| **T1 Python RFC4180 状态机**（禁 `csv` 库，10 项单测） | **10/10 PASS**（71.1 tok/s） | **10/10 PASS**（92.9 tok/s） | **10/10 PASS**（104.8 tok/s） | **无下降** |
| **T2 Agent 规划 + 严格 JSON**（禁围栏，自动 Schema 校验） | **PASS**（62.1 tok/s） | **PASS**（73.2 tok/s） | **PASS**（98.2 tok/s） | **无下降** |
| **T3 代码审查**（PowerShell 5.1 + `openpyxl` `.xlsm`） | 3/4 核心隐患（漏 PS 5.1 `&&`，代码含 3 处 f-string 引号小笔误） | **4/4 核心隐患全抓**（但修复过度复杂且含字面 `\n` 笔误） | **4/4 核心隐患全抓 + 零语法错误完整输出**（含 PS 5.1 `&&` 与原子替换） | **无下降（37G 本题最干净）** |
| **T4 KV Cache 显存计算 + 逻辑推理** | **PASS**（`4 GiB`, `9.75 GiB`, 乙真） | **PASS** | **PASS** | **无下降** |
| **T5 OQC 专业中英双向技术翻译** | **PASS**（术语地道，含邮件头尾） | **PASS**（术语地道，含邮件头尾） | **PASS**（术语地道，正文精炼） | **无下降** |
| **T6 ~7.6K 长日志 3 点提取** | **3/3 PASS**（24.1s TTFT） | **3/3 PASS**（18.3s TTFT） | **3/3 PASS**（13.4s TTFT） | **无下降（快 80%）** |
| **T7 高难区间优先级合并算法**（12 组自动单测） | **12/12 PASS**（54.8 tok/s） | **12/12 PASS**（68.5 tok/s） | **12/12 PASS**（79.7 tok/s） | **无下降** |
| **T8 隐蔽 Bug 挖掘**（时钟/默认参数/遍历删键/并发） | **6/6 全抓**（含多线程竞态与 `threading.Lock`） | **6/6 全抓**（含多线程竞态与 `threading.Lock`） | **5/6（轻微下降）**：抓全 4 个核心单线程 Bug，**漏掉多线程并发竞态/加锁**，且“向前/向后跳变”措辞有 1 处小瑕疵 | **轻微下降（并发视角略弱）** |
| **T9 贝叶斯检测 + 6 步状态位运算追踪** | **PASS**（`95/291 ≈ 32.65%`, `x6=1, 30, y=2`） | **PASS** | **PASS** | **无下降** |
| **T10 矛盾排期识别 + 4 行 ≤ 45 字约束** | **PASS（最精准）**：精确算出周三 12:00 组装完、OQC 至 18:00、**无打包余量** | **基本 PASS**：算准 12:00/18:00 并判出矛盾，但称“缺口 6 小时”略夸大 | **算错（轻微下降）**：格式全对，但把 `12:00+6h` 误算成“周三 16:00 完成，余 2 小时”，漏判矛盾 | **轻微下降（细粒度时间推理掉点）** |

> **Nano-95B 选型总结**：
> - **速度**：**BreadChonk v5 37G 全面大幅领先**——相比 IQ3R-L 解码提速 **+48.8%**、长文本预填充提速 **+80.2%**、少锁 **8 GiB RAM**；相比 IQ3R-XS 解码也快 **+18.3%**、预填充快 **+36.6%**。
> - **智能程度**：在 **8/10 项常规及高难编码/数学/翻译/长上下文任务上几乎无损**（T1 10/10、T7 12/12、T9 贝叶斯+位运算全对）；仅在极细颗粒度的**排期算术矛盾推演（T10）**和**多线程并发防御审查（T8）**上相比 IQ3R-L / XS 出现约 5–10% 的轻微退化。
> - **建议**：日常高频使用、内存余量紧张时优先选 **Nano-95B (BreadChonk v5 37G)**；复杂严谨推理/深度并发审查优先用 **Nano-95B (IQ3R-L)**，纯代码审查与长代码分析可切 **Glimmer-1.5-Coder393**。

---

### 2027-01-01 补充对照：`Glimmer-1.5-Coder393`（52L Dense, 17.9G, `effort=low`）

在同款 Windows 11 / Brilliance `2026.12.31` 环境下，与 Nano-95B 形成明显架构互补（全显存稠密模型，仅锁 10.16 GiB RAM）：

| 指标 | 实测表现 | 适用场景对比 |
|---|---|---|
| 冷加载 / 资源 | **8.54 s**（首次冷盘 14.83 s），11.31 GiB VRAM + 2.50 GiB 词表池 | 内存压力远低于 95B MoE |
| 短 Prompt TTFT / 解码 / 峰值 | **0.27 s**（正文 5.86 s）/ **43.50 tok/s** / **74.36 tok/s** | 解码约为 Nano-95B 37G 的一半 |
| ~7.7K 长上下文 TTFT / Prefill | **3.31 s** / **2,410.3 tok/s** | **Prefill 比 Nano-95B 37G 快 4.2 倍** |
| T1–T6 能力实测 | **6/6 全优**（T1 10/10、T2 严格 JSON、T3 6/6 排错含备份+原子替换、T4/T5/T6 全对） | 本地 OpenCode 编程与长代码审查主力 |

> **Windows 部署避坑记录**：
> 1. **Nano-95B 桌面显存占用 OOM**：在 16 GB 显卡上若浏览器/桌面图形进程占用 2–3 GiB 显存，全局 `gpu-headroom-mib: 768` 会导致调度器按独占卡超额分配（如 `13.90 GiB`）引发反复 OOM。建议将 `gpu-headroom-mib` 设为 `2560–3072`（或把浏览器/非推理软件图形首选项切至核显），同时确保加载 **IQ3R-L** 前系统可用物理内存 ≥ 45 GiB（锁页约 37.2 GiB）。
> 2. **`glimmer-1.5-coder393` 默认思考档位**：其模板在未传 `reasoning_effort` 时默认走 `xhigh`（且 `none`/`minimal` 会映射为 `low`，不能关闭思考），极易耗尽常规 `max_tokens`。建议服务端显式配置 `reasoning-effort: low`，复杂重构由客户端按需调高。

---

### `qwen4-35b-a3b` 长上下文衰减与大海捞针实测（Linux / Omni v3.3.0）

使用 [`scripts/bench.py`](scripts/bench.py) 实测（`reasoning_effort=none`，在上下文中部植入随机验证码并要求召回）：

| 测试场景 | Prompt Tokens（Cache 命中） | 生成 Tokens | TTFT | 解码速度 | 大海捞针召回 |
|---|---:|---:|---:|---:|:---:|
| ~6k 冷 Prefill | 6,355 (0) | 116 | 1.94 s | **144.7 tok/s** | PASS |
| ~22k 冷 Prefill | 22,162 (2,048) | 122 | 5.83 s | **140.3 tok/s** | PASS |
| ~43k 冷 Prefill | 43,282 (0) | 117 | 12.63 s | **155.2 tok/s** | PASS |
| ~43k 前缀缓存命中 | 43,424 (43,008) | 78 | **0.17 s** | **209.2 tok/s** | PASS |
| ~85k 冷 Prefill | 85,659 (0) | 118 | 25.60 s | **154.5 tok/s** | PASS |

> 亮点：在 **85.6k 上下文**下解码速度几乎无衰减（保持 154.5 tok/s），且 43k 上下文命中前缀缓存后 TTFT 从 12.63 s 骤降至 **0.17 s**（提速约 74 倍）。

### 编程与双轮工具调用横评（Linux / Omni v3.3.0，`reasoning_effort=high`）

模拟真实 Agent 调试任务（Turn 1 调用 `read_file` 读取有 Bug 的 `TokenBucket` 限流器代码 → Turn 2 定位 Bug 并给出修复）：

| 模型 | Turn 1 工具调用 | Turn 1 速度 / 耗时 | Turn 2 速度 / 耗时 |
|---|:---:|---|---|
| `qwen4-35b-a3b` | **PASS** | **146.1 tok/s** / 0.71 s (TTFT 0.46 s) | **204.7 tok/s** / 4.92 s（920 tok，含 381 思考，完整修复 PASS） |
| `nemochonk-nano` (IQ3R-L) | **PASS** | **53.2 tok/s** / 2.30 s (TTFT 0.57 s) | **49.2 tok/s** / 5.15 s（216 tok） |

### `Nano-95B (IQ3R-L)` 长上下文衰减实测（50.39 GiB 容器，Linux / Omni v3.3.0）
- **模型加载**：约 **12.6 秒**（磁盘顺序读取 50.46 GiB，6.9 GB/s，耗时 7.9 s）
- **长上下文与常规推理表现**：

| 测试场景 | Prompt Tokens（Cache 命中） | 生成 Tokens | TTFT | 解码速度 |
|---|---:|---:|---:|---:|
| 短提示长推理 | 330 (0) | 2,305 | 0.87 s | **45.0 tok/s** |
| ~5k 冷 Prefill | 5,283 (0) | 128 | 7.34 s | **52.5 tok/s** |
| 12 Tools 冷 Prefill | 6,223 (0) | 884 | 13.15 s | **39.0 tok/s** |
| 12 Tools 前缀缓存命中 | 7,116 (6,144) | 1,109 | 1.50 s | **40.1 tok/s** |
| ~21k 长上下文 | 20,925 (2,048) | 128 | 24.95 s | **48.8 tok/s** |
| ~34k 长上下文冷 Prefill | 34,035 (0) | 90 | 31.59 s | **49.5 tok/s** |
| ~42k 长上下文 | 41,781 (8,192) | 128 | 44.69 s | **41.0 tok/s** |

---

## 核心调优策略

16 GB 显存无法完整放下 35B–95B 级模型权重，核心思路是利用 Radiance 的 `expert_tiered` 分级调度（完整配置见 [`config/radiance.yaml`](config/radiance.yaml)）：

- **显存预算**：Linux 侧全局 `gpu-memory-mib: 12288`，Windows 侧按桌面图形显存占用预留足够 `gpu-headroom-mib`（实测三款 Nano-95B 建议 `2560–3072 MiB`）。
- **主机内存池**：路由专家分层驻留在锁页主机内存（`qwen4-35b-a3b` 13 GiB / `Nano-95B IQ3R-L` 34–41 GiB / `Nano-95B IQ3R-XS` 27 GiB / `Nano-95B BreadChonk 37G` 25 GiB）。
- **磁盘直读与视觉塔**：`qwen4-35b-a3b` 的 19 GiB PLE n-gram 表采用 `ngram-placement: disk` 直接按需读取，视觉塔放主机内存（`vision-tower-placement: ram`）。
- **前缀缓存与投机解码**：按模型特性开启前缀缓存与 DFlash2 / MTP 投机解码。

---

## 客户端接入（OpenCode）

在 `~/.config/opencode/opencode.json` 中配置 `openai-compatible` provider 指向 `http://127.0.0.1:8081/v1` 即可。

**避坑提示**：
- OpenCode 默认会发送 `reasoning_effort: medium`，但 Radiance 的 Qwen4 模板仅接受 `low` / `high` / `xhigh` / `none`，直接调用会返回 400。在配置中显式声明 `variants` 为上述四档即可解决（默认推荐 `#high`，轻量任务用 `#none`）。
- `glimmer-1.5-coder393` 模板缺省为 `xhigh` 且不支持完全关闭思考，建议服务端默认设为 `low`，由客户端按任务复杂度上调。

---

## 仓库结构

```text
.
├── config/
│   └── radiance.yaml   # Radiance 多模型配置文件
├── scripts/
│   ├── bench.py        # 长上下文与工具调用评测脚本
│   ├── radiance.sh     # 服务启停、状态与测试脚本
│   └── publish.sh      # 一键提交并推送到 GitHub
└── README.md
```
