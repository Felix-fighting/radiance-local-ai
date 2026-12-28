# Radiance 本地 AI 部署与实测（RX 9070 XT 16 GB / ROCm）

> 2026-12-29：升级至 **Radiance Omni v3.3.0 原生 Linux ROCm 包**，新增 `nemochonk-nano`（Mistral Large 5 架构，50.4 GiB）分级显存实测结果。

本机硬件环境：**AMD RX 9070 XT 16 GB（gfx1201）+ 59 GB RAM / Ubuntu 26.04**，通过 **Radiance Omni v3.3.0** 运行多款大模型（`expert_tiered` 显存/内存分级调度）。

## 已部署模型

| 模型 ID | 别名 | 量化与投机解码 | 上下文长度 | 显存 / 主机内存池 |
|---|---|---|---|---|
| `qwen4-35b-a3b` | `claude-sonnet-4-5` | IQ4R-v4 + DFlash2 (depth 7) | 262,144 (int8 KV) | 12 GiB VRAM / 13 GiB Host Pool（n-gram 盘读） |
| `nemochonk-nano` | `nano` | IQ3R-L + Serial-MTP (d=3) | 131,072 (fp8 KV) | 12 GiB VRAM / 41 GiB Host Pool |

## 实测性能

### 1. `qwen4-35b-a3b`
- 冷启动到 `listening`：约 **5–6 秒**
- 解码速度：约 **87 tok/s**（183 tokens / 2.55 s，含 1106 token 前缀缓存未命中的 prefill）

### 2. `nemochonk-nano`（50.39 GiB 容器，v3.3.0 实测）
- 模型加载：约 **12.6 秒**（磁盘顺序读取 50.46 GiB，6.9 GB/s，耗时 7.9 s）
- 推理速度（含工具调用与长上下文前缀缓存）：

| 场景 | Prompt Tokens（Cache 命中） | 生成 Tokens | TTFT | 解码速度 |
|---|---:|---:|---:|---:|
| 短提示长推理 | 330 (0) | 2,305 | 0.87 s | **45.0 tok/s** |
| 常规对话 | 455 (0) | 69 | 0.84 s | **42.7 tok/s** |
| 12 Tools 冷 Prefill | 6,223 (0) | 884 | 13.15 s | **39.0 tok/s** |
| 12 Tools 前缀缓存命中 | 7,116 (6,144) | 1,109 | 1.50 s | **40.1 tok/s** |

## 文件位置

| 内容 | 路径 |
|---|---|
| 引擎与自带 ROCm 库 | `/home/felix/radiance/radiance-omni/`（`bin/radiance`，`lib/`，`share/radiance/`） |
| 配置 | `/home/felix/radiance/config/radiance.yaml` |
| 启停脚本 | `/home/felix/radiance/scripts/radiance.sh` |
| 日志 | `/home/felix/radiance/logs/radiance.log` |
| systemd 用户单元 | `~/.config/systemd/user/radiance-qwen4.service`（已 enable，随登录启动） |

## 使用

```bash
scripts/radiance.sh start    # 启动并等待就绪
scripts/radiance.sh stop     # 优雅停止
scripts/radiance.sh restart
scripts/radiance.sh status
scripts/radiance.sh logs
scripts/radiance.sh test     # 发一条测试请求
```

接口：`http://127.0.0.1:8081/v1`（OpenAI 兼容），模型 id `qwen4-35b-a3b`，别名 `claude-sonnet-4-5`。
最大上下文 262144 tokens，int8 KV，DFlash2 投机解码（depth 7），单请求（max-num-seqs 1）。

## 关键配置（与 Windows Brilliance 的 fast profile 对齐）

- 显存预算 14 GiB（`gpu-memory-mib: 14336`），路由专家分层在 13 GiB 锁页主机内存（`placement: expert_tiered`、`host-pool-mib: 13312`）
- 19 GiB 的 PLE n-gram 表直接从 NTFS 盘上的容器按磁盘读取（`ngram-placement: disk`），视觉塔在主机内存（`vision-tower-placement: ram`）
- 前缀缓存 3 GiB，checkpoint 槽 4，投机解码 `auto / adaptive / draft-hybrid on`

## 实测

- 冷启动到 `listening`：约 5–6 秒
- 解码速度：约 87 tok/s（183 tokens / 2.55 s，含 1106 token 前缀缓存未命中的 prefill）

## 备注

- 未安装系统级 ROCm/驱动包：ROCm 运行时随原生包自带（`libamdhip64.so.7`、`libhsa-runtime64.so.1`、`libamd_comgr.so.3` 等），系统侧只需要内核自带的 amdgpu 驱动（已有 `/dev/kfd`）。
- 服务是 systemd **用户**单元：开机未登录时不会自启，如需开机即启可执行 `loginctl enable-linger felix`。
- 日志里 `memlock-limited` 提示是因为用户态 RLIMIT_MEMLOCK 上限 8 MiB，不影响锁页池（实际已 pin 18 GiB）；如想启用 RAM 版 n-gram 表需要更高 memlock 权限。

## opencode 桌面客户端（deb 版，已配置）

- 安装：`opencode` deb 包（v2.6.7），桌面入口 `/usr/bin/opencode`，自带 CLI 在 `/usr/share/opencode/opencode-cli`，自带运行所需 CLI 缓存在 `~/.local/share/rune-opencode.stable/cli/`
- 配置：`~/.config/opencode/opencode.json`
  - provider `radiance`（openai-compatible）→ `http://127.0.0.1:8081/v1`
  - 模型 `qwen4-35b-a3b`，上下文 262144 / 输出 16384
  - 推理档位（`variants`）显式定义为 Radiance 聊天模板支持的四档：`high` / `xhigh` / `low` / `none`（none=关闭思考）
  - 默认模型 `radiance/qwen4-35b-a3b#high`，小模型 `#none`
- 之前失败的原因：OpenCode 默认会发 `reasoning_effort: medium`，Radiance 的 Qwen4 模板只接受 low/high/xhigh/none，因此 400 报错。改为显式 variants 后解决。
- 终端：旧的 `~/.opencode` 独立安装已移除（备份在 `/tmp/opencode-terminal-backup`），入口改为 `~/.local/bin/opencode` → `/usr/share/opencode/opencode-cli`，终端里仍可直接 `opencode` / `opencode run`。
- 后台服务：桌面端首次使用会自动拉起 `opencode-cli serve --service`（127.0.0.1:49374），无需手动管理。
