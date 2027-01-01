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

| 模型 ID | 别名 / 架构 | 运行环境 | 量化与投机解码 | 上下文长度 | KV Cache | 显存 / 主机内存池 | 解码均速 |
|---|---|---|---|---|---|---|---|
| `qwen4-35b-a3b` | `claude-sonnet-4-5` | Linux / Omni v3.3.0 | IQ4R-v4 + DFlash2 (depth 7) | 262,144 | `int8` | 12 GiB VRAM / 13 GiB Host（n-gram 盘读） | **140–209 tok/s** |
| `nemochonk-nano` | `nano` | Linux / Omni v3.3.0 | IQ3R-L + Serial-MTP (d=3) | 131,072 | `fp8` | 12 GiB VRAM / 41 GiB Host | **39–50 tok/s** |
| `breadchonk-v5-37g` | `mistrallarge5` (72L MoE, 39.87 GB) | Win11 / Brilliance 12.31 | `w8a8_fwht128` + MTP (d=2) | 32,768 | `fp8` | 11.95 GiB VRAM / 21.39 GiB Host（全内存） | **85.6–109.5 tok/s**（峰 173.1） |
| `glimmer-1.5-coder393` | `museglimmer` (52L Dense, 17.90 GB) | Win11 / Brilliance 12.31 | `IQ4R-S-v4-calib-i8head`（无投机） | 32,768 | `int8` | 11.31 GiB VRAM / 2.50 GiB Host（词表） | **43.2–44.2 tok/s**（峰 74.4） |

---

### 2027-01-01 新增模型横评：`breadchonk-v5-37g` vs `glimmer-1.5-coder393`（Windows 11 / Brilliance 2026.12.31）

> **测试口径**：单并发、32K 上下文、流式 OpenAI 接口（`stream_options.include_usage=true`），相同 6 项代表性能力测试（T1–T5 短 Prompt 约 168–465 tok；T6 长日志约 7.6K–7.7K tok）。`breadchonk-v5-37g` 采用 `gpu-headroom-mib: 2560`、`host-pool-mib: 25600`、`reasoning-effort: low`（思考上限 128 tok）；`glimmer-1.5-coder393` 显式传入 `reasoning_effort=low`。

#### 性能对比（分开统计首字延迟 / 解码均速 / 端到端速度 / 峰值）

| 性能指标 | `breadchonk-v5-37g` (MoE + MTP) | `glimmer-1.5-coder393` (Dense, `effort=low`) |
|---|---|---|
| 冷加载耗时 (`load_seconds`) | **14.71 s** | **8.54 s**（首次冷盘 14.83 s） |
| 实测 VRAM / Host 占用 | 11.95 GiB VRAM + 21.39 GiB 权重池（锁页 28.20 GiB RAM） | **11.31 GiB VRAM + 2.50 GiB 词表**（锁页 10.16 GiB RAM） |
| 实际生效上下文 (`max_model_len`) | 32,768（KV 255 MiB） | 32,768（KV 325 MiB，缓存余量可达 42,688） |
| 短 Prompt 首字延迟 (TTFT 均, T1–T5) | 0.81 s（0.50–0.96 s） | **0.27 s**（0.25–0.30 s） |
| 短 Prompt 正文首字延迟 (Content TTFT 均) | **2.25 s**（1.58–2.72 s） | 5.86 s（0.85–11.62 s） |
| 长 Prompt (~7.6K tok) TTFT / Prefill | 12.18 s（正文 13.35 s）/ 627.5 tok/s | **3.31 s**（正文 5.88 s）/ **2,410.3 tok/s** |
| 解码均速 (Decode, 6 题均值) | **97.04 tok/s**（引擎 `timings` 96.26 tok/s） | 43.50 tok/s（引擎 `timings` 43.19 tok/s） |
| 端到端速度 (E2E) | 短 5 题均 **87.00 tok/s** / 全 6 题 **75.29 tok/s** | 短 5 题均 42.79 tok/s / 全 6 题 40.57 tok/s |
| 峰值解码速度 (Peak, 滑动窗口) | **173.11 tok/s**（6 题均值 **151.81 tok/s**） | 74.36 tok/s（6 题均值 67.52 tok/s） |

#### 分题速度与能力实测明细

| 测试任务 | `breadchonk-v5-37g`（TTFT / 解码 / E2E / 峰值） | `breadchonk-v5-37g` 质量评估 | `glimmer-1.5-coder393`（TTFT / 解码 / E2E / 峰值） | `glimmer-1.5-coder393` 质量评估 |
|---|---|---|---|---|
| **T1 Python 状态机编程**（禁 `csv` 库实现 RFC4180 解析与聚合） | 0.96s / **109.5** / 93.8 / 168.9 tok/s | **PASS（10/10 单元测试全过）**，66 行极简干净 | **0.26s** / 43.3 / 42.9 / 73.8 tok/s | **PASS（10/10 单元测试全过）**，类型注解与边界封装更细 |
| **T2 Agent 规划 + 严格 JSON**（禁用 Markdown 围栏） | 0.80s / **101.3** / 87.9 / 170.3 tok/s | **PASS**（严格 JSON 解析通过、无围栏、安全核查完整） | **0.28s** / 43.5 / 42.3 / 62.5 tok/s | **PASS**（严格 JSON 解析通过、无围栏、核查项更细致） |
| **T3 代码审查与排错**（PowerShell 5.1 + `openpyxl` 处理 `.xlsm`） | 0.50s / **98.6** / 90.2 / **173.1** tok/s | **部分通过（2/4 核心缺陷）**：抓出丢宏与 `data_only=True` 毁公式；漏掉 PS 5.1 不支持 `&&` 与无备份原地覆写 | **0.25s** / 43.2 / 42.9 / 65.4 tok/s | **显著胜出（4/4 核心缺陷 + 2 项加分）**：全抓所有隐患并给出备份 + 临时文件原子替换方案 |
| **T4 显存计算 + 逻辑推理**（64L GQA FP8 32K KV + 真假话证明） | 0.86s / **99.5** / 89.0 / 126.5 tok/s | **PASS**（`4096 MiB = 4 GiB`、`9.75 GiB`、乙说真话全对） | **0.27s** / 44.2 / 43.7 / 67.1 tok/s | **PASS**（数值与分情况证明全对） |
| **T5 OQC 中英双向技术翻译**（抽检批退通报 + ECN 变更） | 0.92s / **87.8** / 74.1 / 163.1 tok/s | **PASS**（术语准确地道、简练直给） | **0.30s** / 43.4 / 42.1 / 74.4 tok/s | **PASS**（术语准确，自动补全邮件主题与落款） |
| **T6 ~7.6K 长日志多点提取**（3 处分散关键事件召回） | 12.18s / **85.6** / 16.8 / 109.0 tok/s | **PASS（3/3 全准）** | **3.31s** / 43.3 / **29.4** / 61.9 tok/s | **PASS（3/3 全准）**，预填充快近 4 倍 |

> **选型结论**：
> - **`glimmer-1.5-coder393`**：更适合 **本地 Agent 编程、代码审查与长文本/长日志分析**——深度排错明显更强，全显存稠密架构带来近 4 倍的预填充优势，且主机内存占用仅 ~10 GiB。
> - **`breadchonk-v5-37g`**：更适合 **日常高频对话、快速脚本生成与中英翻译**——MoE + MTP 带来 2.2 倍解码速度（均值 97 tok/s、峰值 173 tok/s），配合 128 tok 思考上限体感极快。

> **Windows 部署避坑记录**：
> 1. **`breadchonk-v5-37g` 桌面显存占用导致 OOM**：当桌面与前台图形进程占用约 2.1 GiB 显存（空闲 ~12.78 GiB）时，若 `gpu-headroom-mib` 仅为 `768`，调度器按独占卡分配 `13.90 GiB` 会触发反复 OOM。将 `gpu-headroom-mib` 调至 `2048–2560`（并将 `host-pool-mib` 调至 `25600`），或将非推理图形应用指定到核显，即可 14.7 s 稳定加载。
> 2. **`glimmer-1.5-coder393` 默认思考档位过高**：该模型模板在请求未指定 `reasoning_effort` 时默认按 `xhigh` 渲染（且 `none`/`minimal` 会被映射为 `low`，无法关闭思考），易在思考阶段打满常规 `max_tokens`。建议在服务端配置显式增加 `reasoning-effort: low`，复杂重构再按需切高档位。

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
| `nemochonk-nano` | **PASS** | **53.2 tok/s** / 2.30 s (TTFT 0.57 s) | **49.2 tok/s** / 5.15 s（216 tok） |

### `nemochonk-nano` 长上下文衰减实测（50.39 GiB 容器，Linux / Omni v3.3.0）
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

16 GB 显存无法完整放下 35B–50B+ 级模型权重，核心思路是利用 Radiance 的 `expert_tiered` 分级调度（完整配置见 [`config/radiance.yaml`](config/radiance.yaml)）：

- **显存预算**：Linux 侧全局 `gpu-memory-mib: 12288`，Windows 侧按桌面图形显存占用预留足够 `gpu-headroom-mib`（实测加载 `breadchonk-v5-37g` 建议 `2048–2560 MiB`）。
- **主机内存池**：路由专家分层驻留在锁页主机内存（`qwen4-35b-a3b` 13 GiB / `nemochonk-nano` 41 GiB / `breadchonk-v5-37g` 25 GiB）。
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
