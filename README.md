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
| `qwen4-35b-a3b` | `claude-sonnet-4-5` | IQ4R-v4 + DFlash2 (depth 7) | 262,144 | `int8` | 12 GiB VRAM / 13 GiB Host（n-gram 盘读） | **~87 tok/s** |
| `nemochonk-nano` | `nano` | IQ3R-L + Serial-MTP (d=3) | 131,072 | `fp8` | 12 GiB VRAM / 41 GiB Host | **39–45 tok/s** |

### `qwen4-35b-a3b` 实测
- **冷启动到就绪**：约 5–6 秒
- **生成速度**：约 **87 tok/s**（183 tokens / 2.55 s，含 1,106 token 冷 Prefill）

### `nemochonk-nano` 实测（50.39 GiB 容器，v3.3.0）
- **模型加载**：约 **12.6 秒**（磁盘顺序读取 50.46 GiB，6.9 GB/s，耗时 7.9 s）
- **推理表现**：

| 测试场景 | Prompt Tokens（Cache 命中） | 生成 Tokens | TTFT | 解码速度 |
|---|---:|---:|---:|---:|
| 短提示长推理 | 330 (0) | 2,305 | 0.87 s | **45.0 tok/s** |
| 常规对话 | 455 (0) | 69 | 0.84 s | **42.7 tok/s** |
| 12 Tools 冷 Prefill | 6,223 (0) | 884 | 13.15 s | **39.0 tok/s** |
| 12 Tools 前缀缓存命中 | 7,116 (6,144) | 1,109 | 1.50 s | **40.1 tok/s** |

---

## 核心调优策略

16 GB 显存无法完整放下 35B–50B+ 级模型权重，核心思路是利用 Radiance 的 `expert_tiered` 分级调度（完整配置见 [`config/radiance.yaml`](config/radiance.yaml)）：

- **显存预算**：全局 `gpu-memory-mib: 12288`，预留足够空间给 KV Cache 与系统图形开销。
- **主机内存池**：路由专家分层驻留在锁页主机内存（`qwen4-35b-a3b` 13 GiB / `nemochonk-nano` 41 GiB）。
- **磁盘直读与视觉塔**：`qwen4-35b-a3b` 的 19 GiB PLE n-gram 表采用 `ngram-placement: disk` 直接按需读取，视觉塔放主机内存（`vision-tower-placement: ram`）。
- **前缀缓存与投机解码**：开启 3 GiB 前缀缓存与 `auto / adaptive / draft-hybrid` 投机解码。

---

## 快速使用

服务通过 `systemd` 用户单元（`radiance-qwen4.service`）管理，常用命令封装在 [`scripts/radiance.sh`](scripts/radiance.sh)：

```bash
./scripts/radiance.sh start    # 启动并等待就绪
./scripts/radiance.sh stop     # 优雅停止
./scripts/radiance.sh restart  # 重启服务
./scripts/radiance.sh status   # 查看服务状态
./scripts/radiance.sh logs     # 查看最近日志
./scripts/radiance.sh test     # 发送一条测试请求
```

> 如需开机未登录时自动启动，可执行 `loginctl enable-linger $USER`。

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
