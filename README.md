# Radiance Local AI — RX 9070 XT (16 GB) 部署与实测

在单卡 **AMD RX 9070 XT (16 GB)** + **64 GB DDR5（Linux 可用 ~59 GB）** 环境下，使用 **Radiance Omni (Linux ROCm)** 与 **Brilliance Server (Windows HIP)** 通过 `expert_tiered`（显存 + 锁页主机内存分级调度）运行 6 款本地大模型（2 款 Qwen4-35B + 3 款 Nano-95B + 1 款 Glimmer-1.5-Coder393）的配置、脚本与全量实测记录。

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

## 6 款模型总览

| 模型名称 | 本机模型 ID / 别名 | 架构与文件体积 | 量化与投机解码 | 实测上下文 | KV Cache | Windows 实测显存 / 锁页内存 | Windows 实测解码均速 |
|---|---|---|---|---:|---|---|---:|
| **Qwen4-35B-A3B (IQ4R)** | `qwen4-35b-a3b` (`claude-sonnet-4-5`) | MoE (39.35 GiB) | Unbound v1.4 IQ4R-v4 + DFlash2 | 32K（日常 256K） | `int8` | 11.44 GiB / 33.81 GiB RAM | **240.1 tok/s**（峰 579.0） |
| **Qwen4-35B-A3B Flux (IQ6R)** | `flux-35b-a3b` | MoE (47.46 GiB) | IQ6R-v4 + DFlash2（n-gram 盘读） | 32K | `int8` | 10.94 GiB / 19.73 GiB RAM | **134.7 tok/s***（有效 8 题） |
| **Nano-95B (IQ3R-L, 50.5G)** | `nemochonk-nano-iq3r-l` | 72L MoE (50.48 GiB) | IQ3R-L + MTP (d=2) | 32K | `fp8` | 11.45 GiB / 37.20 GiB RAM | **59.7 tok/s**（峰 160.7） |
| **Nano-95B (IQ3R-XS, 41.1G)** | `nemochonk-nano-iq3r` | 72L MoE (41.10 GiB) | IQ3R-XS + MTP (d=2) | 32K | `fp8` | 10.95 GiB / 30.70 GiB RAM | **75.1 tok/s**（峰 180.1） |
| **Nano-95B (BreadChonk v5 37G)** | `breadchonk-v5-37g` | 72L MoE (37.13 GiB) | `w8a8_fwht128` Downboost + MTP (d=2) | 32K | `fp8` | 10.95 GiB / 29.20 GiB RAM | **88.9 tok/s**（峰 185.7） |
| **Glimmer-1.5-Coder393 (17.9G)** | `glimmer-1.5-coder393` | 52L Dense (16.67 GiB) | `IQ4R-S-v4-calib-i8head`（无投机） | 32K | `int8` | 11.31 GiB / **10.16 GiB RAM** | **42.5 tok/s**（峰 75.1） |

> \* `Qwen4-35B-A3B Flux (IQ6R)` 10 题含异常总均速为 160.7 tok/s（峰 494.2 tok/s），但其中 T4/T8 在低温下陷入思考复读触发了 DFlash2 虚高，剔除异常后有效 8 题均速为 **134.7 tok/s**（有效峰 278.6 tok/s）。

---

## 6 款模型 10 项全量同口径横评（2027-01-02 · Windows 11 / Brilliance 2026.12.31）

> **测试口径**：6 款模型各自独立干净冷启并依次卸载，统一单并发、`32K` 上下文、纯文本（`mm-max-patches: 0`）、无专家权重掉盘（`weights-disk-tier: false`；`Flux IQ6R` 因主机锁页余量限制将 19.07 GiB PLE n-gram 设为 `disk`，专家权重仍 100% 驻留 VRAM+RAM）、`reasoning_effort=low`（Nano-95B 思考上限 128 tok）、`temperature=0.1`，统一执行 **T1–T10 共 10 项评测**（含 T1/T7 共 22 组自动化单元测试及 T2/T10 严格格式自动校验）。

### 1. 速度与资源全景对比（分开统计首字延迟 / 解码均速 / 端到端速度 / 峰值）

| 性能指标 | Qwen4-35B (IQ4R) | Qwen4-35B Flux (IQ6R) | Nano-95B (IQ3R-L) | Nano-95B (IQ3R-XS) | Nano-95B (BreadChonk 37G) | Glimmer-1.5-Coder393 |
|---|---:|---:|---:|---:|---:|---:|
| 冷加载耗时 (`load_seconds`) | 17.52 s | 10.81 s | 15.89 s | 13.47 s | 13.95 s | **8.62 s** |
| 实测 VRAM / Host 权重池 | 11.44 / 8.83 GiB (+19.1G map) | 10.94 / 16.41 GiB (+19.1G disk) | 11.45 / 34.72 GiB | 10.95 / 26.26 GiB | 10.95 / 22.39 GiB | **11.31 / 2.50 GiB** |
| 进程锁页内存 (Pinned RAM) | 33.81 GiB | 19.73 GiB | 37.20 GiB | 30.70 GiB | 29.20 GiB | **10.16 GiB** |
| 短题首字延迟 (TTFT 均, 9 题) | **0.22 s** | 0.43 s | 1.27 s | 1.00 s | 0.81 s | 0.27 s |
| 短题正文首字延迟 (Body TTFT) | **2.16 s** | 4.92 s（有效 7 题） | 3.92 s | 3.20 s | 2.56 s | 7.04 s |
| 长日志 (~7.6K–9.9K) TTFT / Prefill | **1.06 s / 9,349 tok/s** | 2.97 s / 3,328 tok/s | 24.08 s / 317 tok/s | 18.27 s / 418 tok/s | 13.38 s / 572 tok/s | 3.35 s / 2,378 tok/s |
| **解码均速 (Decode, 10 题均)** | **240.1 tok/s** (srv 239.4) | 134.7* / 160.7 tok/s | 59.7 tok/s (srv 59.3) | 75.1 tok/s (srv 74.5) | 88.9 tok/s (srv 88.0) | 42.5 tok/s (srv 42.3) |
| **端到端速度 (E2E, 短 9 / 全 10)** | **230.8 / 220.4 tok/s** | 158.2 / 150.0* tok/s | 53.7 / 49.3 tok/s | 67.4 / 62.0 tok/s | 78.9 / 72.5 tok/s | 41.7 / 40.5 tok/s |
| **峰值解码速度 (Peak, 最高 / 均峰)** | **579.0 / 417.8 tok/s** | 278.6* / 494.2 tok/s | 160.7 / 107.1 tok/s | 180.1 / 132.0 tok/s | 185.7 / 145.5 tok/s | 75.1 / 67.7 tok/s |

### 2. 智能程度 10 项全量横评

| 测试项 | Qwen4-35B (IQ4R) | Qwen4-35B Flux (IQ6R) | Nano-95B (IQ3R-L) | Nano-95B (IQ3R-XS) | Nano-95B (BreadChonk 37G) | Glimmer-1.5-Coder393 |
|---|---|---|---|---|---|---|
| **T1 Python RFC4180 状态机**（禁 `csv`，10 单测） | 9/10（开头空行未先跳过） | **10/10 PASS** | **10/10 PASS** | **10/10 PASS** | **10/10 PASS** | **10/10 PASS** |
| **T2 Agent 规划 + 严格 JSON**（禁围栏，自动校验） | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **T3 代码审查**（PS 5.1 + `openpyxl` `.xlsm`） | **极优（8 项全抓**，含跳过 `~$*` 与原子写） | 一般（3/4，漏无备份原地覆写） | 较优（3/4，漏 PS 5.1 `&&` + f-string 小笔误） | 较优（4/4 全抓，但方案过度复杂） | **优（4/4 全抓**，零笔误+原子写） | **极优（6 项全抓**，备份+原子写） |
| **T4 KV Cache 显存计算 + 逻辑推理** | **PASS** | **FAIL（思考复读打满 3072，0 字）** | **PASS** | **PASS** | **PASS** | **PASS** |
| **T5 OQC 专业中英双向技术翻译** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **T6 ~7.6K–9.9K 长日志 3 点提取** | **3/3 PASS**（附精确时间戳） | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** | **3/3 PASS** |
| **T7 高难区间优先级合并算法**（12 单测） | **12/12 PASS** | **5/12 FAIL**（仅思考 1 tok） | **12/12 PASS** | **12/12 PASS** | **12/12 PASS** | **12/12 PASS** |
| **T8 隐蔽 Bug 挖掘**（时钟/默认参数/遍历删键/并发） | **6/6 极优**（含 `RLock` + `exp=None`） | **FAIL（枚举至第 95 条，0 字）** | **6/6 优**（含 `Lock`） | **6/6 优**（含 `Lock`） | 5/6（**漏多线程并发锁**） | **6/6 极优**（含 `Lock`，零截断） |
| **T9 贝叶斯检测 + 6 步状态位运算追踪** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| **T10 矛盾排期识别 + 4 行 ≤45 字约束** | **优**（算准 24+6=30h 零缓冲） | **优**（算准 24+6=30h 零缓冲） | **全场最准**（精确指出无打包余量） | 良（算准 12/18 点，缺口表述略夸大） | **算错**（误算 16:00 完，漏判矛盾） | **优**（算准 24+6=30h 缺口 0h） |
| **自动单测总分 (T1 + T7)** | **21/22** | 15/22 | **22/22** | **22/22** | **22/22** | **22/22** |
| **10 题完整输出率 (`finish=stop`)** | 9/10（T3 写极详尽触 3072） | 8/10（T4/T8 复读 0 字） | 8/10（T3/T8 触 1536） | 8/10（T3/T8 触 1536） | **10/10** | **10/10** |

---

### 3. 专题分析与选型结论

#### A. Nano-95B 三款量化对比：压缩到 37G 后，速度和智能程度有没有下降？
- **速度：全面大幅上升（未降反升）**
  - **BreadChonk v5 37G** 相比 **IQ3R-L (50.5G)**：解码均速 **+48.8%**（59.7 → **88.9 tok/s**）、~7.6K 预填充 **+80.2%**（317 → **572 tok/s**）、锁页内存直省 **8.0 GiB**（37.2 → 29.2 GiB）。
  - 相比 **IQ3R-XS (41.1G)**：解码均速 **+18.3%**（75.1 → **88.9 tok/s**）、~7.6K 预填充 **+36.6%**，再省 **1.5 GiB** 内存。
  - *(注：当桌面空闲显存充裕、采用 `gpu-headroom-mib: 2560` 时，BreadChonk v5 37G 短题均速可进一步达到 **97.0 tok/s**。)*
- **智能程度：主体能力基本无损（8/10 题与 L/XS 打平），边缘细粒度推理与并发深度轻微下降（约 5–10%）**
  - 编程算法（T1 10/10、T7 12/12）、Agent JSON（T2）、T3 排错、T4/T9 数学逻辑、OQC 翻译（T5）与 7.6K 长日志（T6）均未见下降；
  - 仅在 **T10 日程排期算术**（把 12:00+6h 误算成 16:00 漏判矛盾，而 IQ3R-L 精确指出“无打包余量”）与 **T8 并发审查**（漏掉 `threading.Lock`，L/XS 均主动补全）出现轻微掉点。

#### B. Qwen4-35B 两款量化对比：IQ4R (Unbound v1.4) vs IQ6R (Flux)
- **`Qwen4-35B-A3B (IQ4R)` 完胜 `Flux (IQ6R)`**：在本次实测中，Unbound v1.4 IQ4R 不仅解码速度领先 **+78%**（240.1 vs 134.7 有效 tok/s）、长文本 Prefill 领先 **+181%**（9,349 vs 3,328 tok/s），而且推理稳定性远胜 Flux——Flux 在低温 `temperature=0.1` 下 T4/T8 直接陷入思考复读/无限枚举死循环，T7 也仅过 5/12。
- 如日常使用 `Flux (IQ6R)`，**切勿使用过低温度（如 0.0–0.2）**，建议保持较高采样温度与适度重复惩罚，并在关键逻辑任务中核对输出。

#### C. 6 款模型最终场景推荐
- **日常综合主力 / OpenCode 默认首选**：**`Qwen4-35B-A3B (IQ4R)`** —— 240 tok/s 断层速度 + 9,349 tok/s 极速长文本预填充 + 支持 256K 与视觉，综合代码/排错/翻译/推理极稳。
- **硬核代码审查 / 最小内存占用首选**：**`Glimmer-1.5-Coder393`** —— 10 题零失误、自动单测 22/22 满分、T3/T8 排错深度全场顶尖，且仅锁 **10.16 GiB RAM**（开多软件或跑 ComfyUI 时最友好），缺点是解码仅 42.5 tok/s。
- **95B 大参数量日常首选**：**`Nano-95B (BreadChonk v5 37G)`** —— 用极轻微的边缘掉点换取比 IQ3R-L 快近一半的速度与 8 GiB 内存减负；需要极严谨排期/复杂并发推理时再切 **`Nano-95B (IQ3R-L)`** 或 **`IQ3R-XS`**。

> **Windows 部署避坑汇总**：
> 1. **桌面显存占用导致 OOM**：当浏览器/桌面图形进程占用 2–3 GiB 显存时，全局 `gpu-headroom-mib: 768` 会使调度器按独占卡超额分配引发反复 OOM。建议按当前桌面显存将 `gpu-headroom-mib` 调至 `2560–3072`（或把浏览器/串流等非推理软件图形首选项切至核显）。
> 2. **64 GB 内存加载大模型检查**：加载 `Nano-95B (IQ3R-L)` 需锁页约 **37.2 GiB**（建议系统可用 RAM ≥ 45 GiB）；加载 `Flux (IQ6R)` 若主机可用锁页不足 35 GiB，将 `ngram-placement` 设为 `disk` 即可将锁页降至 **19.7 GiB**。
> 3. **`Glimmer-1.5-Coder393` 默认思考档位**：其模板缺省为 `xhigh` 且不支持关闭思考，建议服务端配置 `reasoning-effort: low`，复杂任务再由客户端按需上调。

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

> 亮点：在 **85.6k 上下文**下解码速度几乎无衰减（保持 154.5 tok/s），且 43k 上下文命中前缀缓存后 TTFT 从 12.63 s 骤降至 **0.17 s**（提速约 74 倍）。

### 编程与双轮工具调用横评（Linux / Omni v3.3.0，`reasoning_effort=high`）

模拟真实 Agent 调试任务（Turn 1 调用 `read_file` 读取有 Bug 的 `TokenBucket` 限流器代码 → Turn 2 定位 Bug 并给出修复）：

| 模型 | Turn 1 工具调用 | Turn 1 速度 / 耗时 | Turn 2 速度 / 耗时 |
|---|:---:|---|---|
| `qwen4-35b-a3b` | **PASS** | **146.1 tok/s** / 0.71 s (TTFT 0.46 s) | **204.7 tok/s** / 4.92 s（920 tok，含 381 思考，完整修复 PASS） |
| `Nano-95B (IQ3R-L)` (`nemochonk-nano`) | **PASS** | **53.2 tok/s** / 2.30 s (TTFT 0.57 s) | **49.2 tok/s** / 5.15 s（216 tok） |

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

- **显存预算**：Linux 侧全局 `gpu-memory-mib: 12288`，Windows 侧按桌面图形显存占用预留足够 `gpu-headroom-mib`（实测建议 `2560–3072 MiB`）。
- **主机内存池**：路由专家分层驻留在锁页主机内存（`Qwen4-35B IQ4R` 12 GiB / `Flux IQ6R` 16–17 GiB / `Nano-95B IQ3R-L` 34–41 GiB / `Nano-95B IQ3R-XS` 27 GiB / `Nano-95B BreadChonk 37G` 25 GiB）。
- **磁盘直读与视觉塔**：19 GiB PLE n-gram 表在内存紧张时（如 `Flux IQ6R` 或 Linux 侧）采用 `ngram-placement: disk` 按需读取，视觉塔放主机内存（`vision-tower-placement: ram`）。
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
