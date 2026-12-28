# Radiance Local AI — RX 9070 XT (16 GB) 部署与实测

在单卡 **AMD RX 9070 XT (16 GB)** + **59 GB RAM** 的 Linux 环境下，使用 **Radiance Omni (ROCm)** 通过 `expert_tiered`（显存 + 锁页主机内存分级调度）运行大参数量 MoE 模型的配置、脚本与实测记录。

---

## 环境信息

| 项目 | 配置 |
|---|---|
| GPU | AMD Radeon RX 9070 XT 16 GB (`gfx1201`) |
| 内存 | 59 GB System RAM |
| 系统 | Ubuntu 26.04（仅使用内核自带 `amdgpu` + `/dev/kfd`，未安装系统级 ROCm） |
| 推理引擎 | Radiance Omni `v3.3.0` 原生 Linux ROCm 包（自带 ROCm 运行时） |
| 接口 | `http://127.0.0.1:8081/v1`（OpenAI 兼容） |

---

## 模型与实测性能

### 总览

| 模型 ID | 别名 | 量化与投机解码 | 上下文长度 | KV Cache | 显存 / 主机内存池 | 解码速度 |
|---|---|---|---|---|---|---|
| `qwen4-35b-a3b` | `claude-sonnet-4-5` | IQ4R-v4 + DFlash2 (depth 7) | 262,144 | `int8` | 12 GiB VRAM / 13 GiB Host（n-gram 盘读） | **140–209 tok/s** |
| `nemochonk-nano` | `nano` | IQ3R-L + Serial-MTP (d=3) | 131,072 | `fp8` | 12 GiB VRAM / 41 GiB Host | **39–50 tok/s** |

### `qwen4-35b-a3b` 长上下文衰减与大海捞针实测（v3.3.0）

使用 [`scripts/bench.py`](scripts/bench.py) 实测（`reasoning_effort=none`，在上下文中部植入随机验证码并要求召回）：

| 测试场景 | Prompt Tokens（Cache 命中） | 生成 Tokens | TTFT | 解码速度 | 大海捞针召回 |
|---|---:|---:|---:|---:|:---:|
| ~6k 冷 Prefill | 6,355 (0) | 116 | 1.94 s | **144.7 tok/s** | PASS |
| ~22k 冷 Prefill | 22,162 (2,048) | 122 | 5.83 s | **140.3 tok/s** | PASS |
| ~43k 冷 Prefill | 43,282 (0) | 117 | 12.63 s | **155.2 tok/s** | PASS |
| ~43k 前缀缓存命中 | 43,424 (43,008) | 78 | **0.17 s** | **209.2 tok/s** | PASS |
| ~85k 冷 Prefill | 85,659 (0) | 118 | 25.60 s | **154.5 tok/s** | PASS |

> 亮点：在 **85.6k 上下文**下解码速度几乎无衰减（保持 154.5 tok/s），且 43k 上下文命中前缀缓存后 TTFT 从 12.63 s 骤降至 **0.17 s**（提速约 74 倍）。

### 编程与双轮工具调用横评（`reasoning_effort=high`）

模拟真实 Agent 调试任务（Turn 1 调用 `read_file` 读取有 Bug 的 `TokenBucket` 限流器代码 → Turn 2 定位 Bug 并给出修复）：

| 模型 | Turn 1 工具调用 | Turn 1 速度 / 耗时 | Turn 2 速度 / 耗时 |
|---|:---:|---|---|
| `qwen4-35b-a3b` | **PASS** | **146.1 tok/s** / 0.71 s (TTFT 0.46 s) | **204.7 tok/s** / 4.92 s（920 tok，含 381 思考，完整修复 PASS） |
| `nemochonk-nano` | **PASS** | **53.2 tok/s** / 2.30 s (TTFT 0.57 s) | **49.2 tok/s** / 5.15 s（216 tok） |

### `nemochonk-nano` 长上下文衰减实测（50.39 GiB 容器，v3.3.0）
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

- **显存预算**：全局 `gpu-memory-mib: 12288`，预留足够空间给 KV Cache 与系统图形开销。
- **主机内存池**：路由专家分层驻留在锁页主机内存（`qwen4-35b-a3b` 13 GiB / `nemochonk-nano` 41 GiB）。
- **磁盘直读与视觉塔**：`qwen4-35b-a3b` 的 19 GiB PLE n-gram 表采用 `ngram-placement: disk` 直接按需读取，视觉塔放主机内存（`vision-tower-placement: ram`）。
- **前缀缓存与投机解码**：开启 3 GiB 前缀缓存与 `auto / adaptive / draft-hybrid` 投机解码。

---


## 客户端接入（OpenCode）

在 `~/.config/opencode/opencode.json` 中配置 `openai-compatible` provider 指向 `http://127.0.0.1:8081/v1` 即可。

**避坑提示**：OpenCode 默认会发送 `reasoning_effort: medium`，但 Radiance 的 Qwen4 模板仅接受 `low` / `high` / `xhigh` / `none`，直接调用会返回 400。在配置中显式声明 `variants` 为上述四档即可解决（默认推荐 `#high`，轻量任务用 `#none`）。

---

## 仓库结构

```text
.
├── config/
│   └── radiance.yaml   # Radiance 多模型配置文件
├── scripts/
│   ├── radiance.sh     # 服务启停、状态与测试脚本
│   └── publish.sh      # 一键提交并推送到 GitHub
└── README.md
```
