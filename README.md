# Radiance Local AI — RX 9070 XT (16 GB) 部署与实测

在单卡 **AMD RX 9070 XT (16 GB)** + **64 GB DDR5（Linux 可用 ~59 GB）** 环境下，使用 **Radiance Omni (Linux ROCm)** 与 **Brilliance Server (Windows HIP)** 通过 `expert_tiered`（显存 + 锁页主机内存分级调度）运行本地大模型的配置、脚本与全量实测记录。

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

## 当前主力 5 模型总览（全线 128K / 256K 满血实测）

> 注：`Qwen4-35B-A3B Flux (IQ6R)` 因在 32K 10 项横评中速度落后 Unbound IQ4R 约 40% 且低温易触发思考复读（详见下方历史 6 模型横评），已于 2027-01-02 淘汰移除；剩余 5 款主力模型全部升级并实测验证 **128K / 256K**。

| 模型名称 | 本机模型 ID / 别名 | 架构与文件体积 | 量化与投机解码 | 实测生效上下文 | KV Cache | Windows 实测 VRAM / 锁页 RAM | 短题解码均速 | 72K–98K 解码均速 |
|---|---|---|---|---:|---|---|---:|---:|
| **Qwen4-35B-A3B (IQ4R)** | `qwen4-35b-a3b` (`claude-sonnet-4-5`) | MoE (39.35 GiB) | Unbound v1.4 IQ4R-v4 + DFlash2 | **262,144 (256K)** | `int8` (2.81 GiB) | 12.94 / 33.64 GiB | **291.5 tok/s**（峰 554.6） | **117.0 tok/s** (@98.2K) |
| **Glimmer-1.5-Coder393** | `glimmer-1.5-coder393` | 52L Dense (16.67 GiB) | `IQ4R-S-v4-calib-i8head`（无投机） | **131,072 (128K)** | `int8` (895 MiB) | **11.93 / 10.16 GiB** | 44.7 tok/s（峰 73.0） | **43.4 tok/s** (@71.9K) |
| **Nano-95B (BreadChonk v5 37G)** | `breadchonk-v5-37g` | 72L MoE (37.13 GiB) | `w8a8_fwht128` Downboost + MTP (d=2) | **131,072 (128K)** | `fp8` (858 MiB) | 12.95 / 27.26 GiB | **107.3 tok/s**（峰 236.9） | **93.0 tok/s** (@74.0K) |
| **Nano-95B (IQ3R-XS, 41.1G)** | `nemochonk-nano-iq3r` | 72L MoE (41.10 GiB) | IQ3R-XS + MTP (d=2) | **131,072 (128K)** | `fp8` (858 MiB) | 12.95 / 32.37 GiB | 98.7 tok/s（峰 199.4） | 75.2 tok/s (@74.0K) |
| **Nano-95B (IQ3R-L, 50.5G)** | `nemochonk-nano-iq3r-l` | 72L MoE (50.48 GiB) | IQ3R-L + MTP (d=2) | **131,072 (128K)** | `fp8` (858 MiB) | 12.95 / 37.26 GiB | 73.7 tok/s（峰 153.5） | 59.8 tok/s (@74.0K) |

---

## 128K / 256K 满血上下文与 36K–98K 长程衰减实测（2027-01-02 · Windows 11 / Brilliance 2026.12.31）

> **测试条件**：释放桌面/客户端显存占用（测试前独显占用 ~1.09 GiB，可用物理内存 ~47.3 GiB），`gpu-headroom-mib: 1536`，全内存无权重掉盘（`weights-disk-tier: false`），单并发，`reasoning_effort=low`（Nano-95B 思考上限 128 tok），冷 Prefill（无前缀缓存）。5 款模型**全部 100% 实测达到目标上下文（零 OOM、零上下文降级）**。

### 1. 加载、显存/内存占用与短题表现（T1 / T2 / T7 / T8 / T9）

| 模型（实测生效上下文） | 冷加载 | VRAM / 锁页 RAM | 短题 TTFT (正文) | 短题解码均速 | 短题 E2E 均速 | 峰值解码 (最高/均) | 核心能力与单测 |
|---|---:|---|---:|---:|---:|---:|---|
| **Qwen4-35B (IQ4R · 256K)** | 22.6 s | 12.94 / 33.64 GiB | **0.14 s** (1.68 s) | **291.5 tok/s** | **279.4 tok/s** | **554.6 / 472.3** | T1 **10/10** · T7 **12/12** · T2/T8/T9 全过 |
| **Glimmer-1.5-Coder393 (128K)** | **11.9 s** | **11.93 / 10.16 GiB** | 0.24 s (7.17 s) | 44.7 tok/s | 44.1 tok/s | 73.0 / 64.8 | T1 9/10 · T7 **12/12** · T2/T8/T9 全过 |
| **Nano-95B BreadChonk 37G (128K)** | 17.9 s | 12.95 / 27.26 GiB | 0.46 s (2.07 s) | **107.3 tok/s** | **98.4 tok/s** | **236.9 / 172.9** | T1 **10/10** · T7 **12/12** · T2/T8(含锁)/T9 全过 |
| **Nano-95B IQ3R-XS (128K)** | 20.9 s | 12.95 / 32.37 GiB | 0.59 s (2.54 s) | 98.7 tok/s | 91.9 tok/s | 199.4 / 178.3 | T1 **10/10** · T7 **12/12** · T2/T8/T9 全过 |
| **Nano-95B IQ3R-L (128K)** | 17.3 s | 12.95 / 37.26 GiB | 0.78 s (3.32 s) | 73.7 tok/s | 68.5 tok/s | 153.5 / 131.8 | T1 **10/10** · T7 **12/12** · T2/T8/T9 全过 |

### 2. 超长上下文衰减与大海捞针实测（36K–49K 与 72K–98K 冷 Prefill）

在超长集群审计日志的前（14%）、中（51%）、后（87%）三处分别植入随机校验码、回退端口与配置变更，实测冷 Prefill 速度、解码衰减与 3 点召回率：

| 模型 | 36K–49K 档位（Prompt / TTFT / Prefill / 解码 / 召回） | 72K–98K 档位（Prompt / TTFT / Prefill / 解码 / 召回） | 72K–98K 相对短题解码保持率 |
|---|---|---|---:|
| **Qwen4-35B (256K)** | 49.1K / **4.82 s** / **10,227 tok/s** / **143.2 tok/s** / **3/3 PASS** | 98.2K / **10.41 s** / **9,462 tok/s** / **117.0 tok/s** / **3/3 PASS** | 40.1%（绝对速度仍全场第一） |
| **Glimmer-1.5-Coder393 (128K)** | 36.1K / 16.59 s / 2,188 tok/s / 44.1 tok/s / **3/3 PASS** | 71.9K / 36.77 s / 1,961 tok/s / 43.4 tok/s / **3/3 PASS** | **97.1%（几乎零衰减）** |
| **Nano-95B BreadChonk 37G (128K)** | 37.1K / 45.24 s / 821 tok/s / 93.7 tok/s / **3/3 PASS** | 74.0K / 87.70 s / 845 tok/s / **93.0 tok/s** / **3/3 PASS** | **86.7%（95B 长程最实用）** |
| **Nano-95B IQ3R-XS (128K)** | 37.1K / 65.64 s / 565 tok/s / 82.5 tok/s / **3/3 PASS** | 74.0K / 130.56 s / 567 tok/s / 75.2 tok/s / **3/3 PASS** | 76.2% |
| **Nano-95B IQ3R-L (128K)** | 37.1K / 97.47 s / 381 tok/s / 58.6 tok/s / **3/3 PASS** | 74.0K / 191.02 s / 388 tok/s / 59.8 tok/s / **3/3 PASS** | 81.2% |

> **128K 实战亮点**：
> - **显存宽裕带来二次提速**：释放桌面/客户端显存后，单卡可用 VRAM 从 11.4 GiB 增至 12.95 GiB，哪怕上下文扩容 4 倍至 128K，5 款模型的解码速度仍比此前 32K 高桌面占用时普遍提升 **20%–30%**。
> - **长会话体感分化明显**：70K–98K 冷 Prefill 下，`Qwen4-35B`（10.4s）与 `Glimmer-1.5-Coder393`（36.8s，且解码零衰减、仅锁 10.16 GiB RAM）最适合多文件长会话；三款 95B 中，**`Nano-95B BreadChonk 37G`** 74K 预填充比 `IQ3R-L` 快 **2.18 倍**（省 103 秒）且解码稳在 **93.0 tok/s**，128K 下实用性优势进一步放大。

---

## 32K 6 模型 10 项全量能力横评（2027-01-02 · 含已淘汰 Flux IQ6R 避坑对照）

> **测试口径**：统一 `32K`、单并发、纯文本、`reasoning_effort=low`、`temperature=0.1`，执行 T1–T10 共 10 项评测（含 T1/T7 共 22 组自动单测，及 T3 代码审查、T4/T9 显存与贝叶斯数学、T5 OQC 中英翻译、T6 7.6K 日志、T8 隐蔽 Bug、T10 矛盾排期约束）。

### 1. 速度与资源对比（32K，桌面占 ~3 GiB 显存环境）

| 性能指标 | Qwen4-35B (IQ4R) | Qwen4-35B Flux (IQ6R, 已移除) | Nano-95B (IQ3R-L) | Nano-95B (IQ3R-XS) | Nano-95B (BreadChonk 37G) | Glimmer-1.5-Coder393 |
|---|---:|---:|---:|---:|---:|---:|
| 进程锁页内存 (Pinned RAM) | 33.81 GiB | 19.73 GiB (n-gram 盘读) | 37.20 GiB | 30.70 GiB | 29.20 GiB | **10.16 GiB** |
| 短题首字延迟 (TTFT 均, 9 题) | **0.22 s** | 0.43 s | 1.27 s | 1.00 s | 0.81 s | 0.27 s |
| 7.6K–9.9K Prefill | **9,349 tok/s** (1.06s) | 3,328 tok/s (2.97s) | 317 tok/s (24.1s) | 418 tok/s (18.3s) | 572 tok/s (13.4s) | 2,378 tok/s (3.35s) |
| 解码均速 (Decode, 10 题均) | **240.1 tok/s** | 134.7* / 160.7 tok/s | 59.7 tok/s | 75.1 tok/s | 88.9 tok/s | 42.5 tok/s |
| 峰值解码速度 (Peak 最高) | **579.0 tok/s** | 278.6* / 494.2 tok/s | 160.7 tok/s | 180.1 tok/s | 185.7 tok/s | 75.1 tok/s |

> \* `Flux (IQ6R)` 在低温 `temp=0.1` 下 T4/T8 陷入思考复读导致 DFlash2 速度虚高，剔除异常后有效 8 题均速为 **134.7 tok/s**（有效峰 278.6 tok/s）。

### 2. 智能程度 10 项全量横评

| 测试项 | Qwen4-35B (IQ4R) | Qwen4-35B Flux (IQ6R) | Nano-95B (IQ3R-L) | Nano-95B (IQ3R-XS) | Nano-95B (BreadChonk 37G) | Glimmer-1.5-Coder393 |
|---|---|---|---|---|---|---|
| **T1 Python RFC4180 状态机**（10 单测） | 9/10 | **10/10** | **10/10** | **10/10** | **10/10** | **10/10** |
| **T2 Agent 规划 + 严格 JSON** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **T3 代码审查**（PS 5.1 + `openpyxl`） | **极优 (8 项)** | 一般 (3/4) | 较优 (3/4) | 较优 (4/4) | **优 (4/4 零笔误)** | **极优 (6 项)** |
| **T4 KV Cache 显存计算 + 逻辑推理** | **PASS** | **FAIL (复读 0 字)** | **PASS** | **PASS** | **PASS** | **PASS** |
| **T5 OQC 专业中英双向技术翻译** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **T6 ~7.6K–9.9K 长日志提取** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** |
| **T7 高难区间优先级合并**（12 单测） | **12/12** | **5/12 FAIL** | **12/12** | **12/12** | **12/12** | **12/12** |
| **T8 隐蔽 Bug + 并发锁挖掘** | **6/6 极优** | **FAIL (枚举 95 条 0 字)** | **6/6 优** | **6/6 优** | 5/6 (32K 漏锁 / 128K 复测有锁) | **6/6 极优** |
| **T9 贝叶斯检测 + 6 步位运算追踪** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **T10 矛盾排期识别 + ≤45 字约束** | **优 (算准零缓冲)** | **优 (算准零缓冲)** | **全场最准 (指出无打包余量)** | 良 | 算错时间漏判矛盾 | **优 (算准缺口 0h)** |

> **选型总结**：
> - **日常主力 / OpenCode 默认首选**：**`Qwen4-35B-A3B (IQ4R · 256K)`** —— 291 tok/s 断层速度 + 9.5K–10.2K tok/s 超长文本预填充 + 视觉支持。
> - **硬核代码审查 / 最小内存占用首选**：**`Glimmer-1.5-Coder393 (128K)`** —— 仅锁 **10.16 GiB RAM**，72K 零衰减，排错深度全场顶尖。
> - **95B 大参数量主力**：日常优先 **`Nano-95B (BreadChonk v5 37G · 128K)`**（107 tok/s 短题、93 tok/s @74K，相比 IQ3R-L 省 10 GiB RAM 且 74K 预填充快 2.18 倍，主体能力基本无损）；极严谨细粒度推理再切 **`Nano-95B (IQ3R-L)`** 或 **`IQ3R-XS`**。
> - **淘汰说明**：**`Flux (IQ6R)`** 相比 `Qwen4-35B Unbound IQ4R` 体积更大、速度慢 ~40% 且低温易复读死循环，已移除释放 51 GB 空间。

---

## 历史记录：Linux 原生 ROCm 环境实测（Radiance Omni v3.3.0）

### `qwen4-35b-a3b` 长上下文衰减与大海捞针实测（Linux / Omni v3.3.0）

使用 [`scripts/bench.py`](scripts/bench.py) 实测（`reasoning_effort=none`，在上下文中部植入随机验证码并要求召回）：

| 测试场景 | Prompt Tokens（Cache 命中） | 生成 Tokens | TTFT | 解码速度 | 大海捞针召回 |
|---|---:|---:|---:|---:|:---:|
| ~6k 冷 Prefill | 6,355 (0) | 116 | 1.94 s | **144.7 tok/s** | PASS |
| ~22k 冷 Prefill | 22,162 (2,048) | 122 | 5.83 s | **140.3 tok/s** | PASS |
| ~43k 冷 Prefill | 43,282 (0) | 117 | 12.63 s | **155.2 tok/s** | PASS |
| ~43k 前缀缓存命中 | 43,424 (43,008) | 78 | **0.17 s** | **209.2 tok/s** | PASS |
| ~85k 冷 Prefill | 85,659 (0) | 118 | 25.60 s | **154.5 tok/s** | PASS |

### 编程与双轮工具调用横评（Linux / Omni v3.3.0，`reasoning_effort=high`）

| 模型 | Turn 1 工具调用 | Turn 1 速度 / 耗时 | Turn 2 速度 / 耗时 |
|---|:---:|---|---|
| `qwen4-35b-a3b` | **PASS** | **146.1 tok/s** / 0.71 s (TTFT 0.46 s) | **204.7 tok/s** / 4.92 s（920 tok，含 381 思考，完整修复 PASS） |
| `Nano-95B (IQ3R-L)` (`nemochonk-nano`) | **PASS** | **53.2 tok/s** / 2.30 s (TTFT 0.57 s) | **49.2 tok/s** / 5.15 s（216 tok） |

### `Nano-95B (IQ3R-L)` 长上下文衰减实测（50.39 GiB 容器，Linux / Omni v3.3.0）
- **模型加载**：约 **12.6 秒**（磁盘顺序读取 50.46 GiB，6.9 GB/s，耗时 7.9 s）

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

## 核心调优策略与 Windows 避坑

16 GB 显存运行 35B–95B 模型的核心思路是 `expert_tiered` 分级调度 + 显存预留动态适配（完整 Linux 配置见 [`config/radiance.yaml`](config/radiance.yaml)）：

- **显存预留 (`gpu-headroom-mib`)**：Windows 侧干净桌面约占 1.1 GiB 显存，`gpu-headroom-mib: 1536` 可让 5 款模型全线跑满 128K/256K；若同时打开浏览器/图形客户端占用 2–3 GiB 显存，将 headroom 上调至 `2048–3072 MiB`（或把非推理软件图形首选项指定到核显）即可避免 OOM 重试。
- **128K 主机内存池配置**：`Qwen4-35B` 11 GiB（+19.1G n-gram） / `Nano-95B BreadChonk 37G` 24 GiB / `Nano-95B XS` 26 GiB / `Nano-95B L` 34 GiB（64 GB 内存加载 L 前确认可用 RAM ≥ 45 GiB）/ `Glimmer-1.5-Coder393` 6 GiB（实际仅锁 10.16 GiB RAM）。
- **思考档位避坑**：
  - OpenCode 默认发送 `reasoning_effort: medium`，Qwen4 模板仅接受 `low` / `high` / `xhigh` / `none`，需在 `opencode.json` 显式映射。
  - `Glimmer-1.5-Coder393` 模板缺省为 `xhigh` 且不可关闭思考，务必在服务端配置 `reasoning-effort: low`。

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
