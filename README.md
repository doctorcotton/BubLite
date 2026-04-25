# BubLite

培养皿气泡实时计数与性质分析（原理验证 + 工程化骨架）。

当前仓库实现了：

- 伪标注数据生成与人工复核
- 模型基准评分与主模型选择逻辑
- 实时计数、重叠分裂修正、性质统计（尺寸/生命周期）
- 事件总线、API 服务、WebSocket 事件流
- Fail-Fast 测试矩阵（禁止兜底、禁止静默错误）

## 1. 环境说明（统一 uv 工作流）

本项目代码基于：

- Python `>=3.10`（当前在本机验证过 `3.11` 与 `3.13`）
- 依赖定义在 `pyproject.toml`

主要运行依赖（服务 + 检测）：

- `fastapi`
- `uvicorn`
- `httpx`（用于测试客户端）
- `ultralytics`（YOLO）

主要测试/开发依赖：

- `pytest`

主要模型依赖（单独分组安装）：

- `torch`
- `torchvision`
- `sam2`（官方仓库安装）

## 2. 为什么使用 uv

本项目统一使用 `uv` 管理环境与依赖，避免污染全局/conda 环境，并保证新机器可复现。

## 3. 快速开始（推荐：uv）

### 3.1 安装 uv

参考官方文档：<https://docs.astral.sh/uv/getting-started/installation/>

### 3.2 创建并同步环境（推荐）

在仓库根目录执行：

```bash
uv sync --group dev --group ml
```

说明：

- `dev` 组包含测试工具（如 `pytest`）
- `ml` 组包含 `torch/torchvision/sam2`

### 3.3 显式检查模型与环境（Fail-Fast）

```bash
uv run python scripts/check_env.py
```

校验脚本会逐项检查 `python/torch/ultralytics/sam2`。任一依赖缺失或导入失败即返回非零退出码，不兜底、不静默。

### 3.4 一键开发启动（Windows PowerShell）

```powershell
.\scripts\dev.ps1
```

启动脚本执行顺序：

1. `uv sync --group dev --group ml`
2. `uv run python scripts/check_env.py`
3. `uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload`

任何一步失败都会立即停止（fail-fast）。

### 3.5 一键开发启动（Linux/macOS）

```bash
chmod +x scripts/dev.sh
./scripts/dev.sh
```

启动脚本执行顺序与 `dev.ps1` 一致：

1. `uv sync --group dev --group ml`
2. `uv run python scripts/check_env.py`
3. `uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload`

任一步失败会立即退出（fail-fast）。

### 3.6 运行测试

```bash
uv run pytest
```

### 3.7 手动启动服务

```bash
uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload
```

服务启动后可访问：

- `GET /health`
- `GET /summary`
- `GET /metrics/window`
- `POST /events`
- `WS /ws/events`

## 4. 备选：pip + venv

```bash
python -m venv .venv
# Windows PowerShell:
.\\.venv\\Scripts\\Activate.ps1
pip install -e .
pip install pytest
pytest
uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload
```

## 5. 项目结构

```text
src/
  core/      # 契约、错误码、抽象接口
  data/      # 伪标注生成与复核
  train/     # 模型基准与选择
  infer/     # 跟踪、计数、重叠修正、性质统计
  service/   # 事件总线、API、契约校验、展示快照
  deploy/    # FP16/INT8 优化评估
  eval/      # 计数评估指标
tests/       # Fail-Fast 与功能回归测试
```

## 6. 开发约束（必须遵守）

- 不兜底、不静默错误：异常必须显式抛出并可追踪。
- 事件发布前必须做契约校验（字段缺失即失败）。
- 模型与策略更新必须通过回归测试（计数与性质双门禁）。

## 7. 当前验证状态

- 运行 `uv run pytest` 可做回归验证
- 运行 `uv run python scripts/check_env.py` 可验证 YOLO/SAM2 依赖
- 已包含服务化入口（FastAPI + WebSocket）

## 8. YOLO / SAM2 安装与排障

### 8.1 常见安装方式

优先使用：

```bash
uv sync --group dev --group ml
```

如网络或 Git 访问受限，`sam2`（官方仓库源）可能失败，建议：

- 检查是否可访问 GitHub
- 确认本机 `git` 可用
- 重试 `uv sync --group ml`

### 8.2 如何确认已安装

```bash
uv run python -c "import ultralytics, sam2, torch; print('ok')"
uv run python scripts/check_env.py
```

只要有任一模块无法导入，`check_env.py` 会直接失败并打印缺失项。

## 9. CI 双层门禁（Fast + ML）

- `ci-fast`（快速门禁）
  - 触发：`pull_request`、`push`
  - 依赖：`uv sync --group dev`
  - 执行：`uv run pytest`
  - 目标：给 PR 提供更快反馈
- `ci-ml`（重依赖门禁）
  - 触发：关键路径变更的 `pull_request` + `workflow_dispatch` 手动触发
  - 路径：`pyproject.toml`、`scripts/**`、`src/infer/**`、`src/train/**`、`tests/**`
  - 依赖：`uv sync --group dev --group ml`
  - 执行：`uv run python scripts/check_env.py` + `uv run pytest`
  - 目标：对 ML 依赖和环境完整性做严格校验

两层都启用了并发取消与超时控制；任何一步命令失败都会直接失败，不做静默忽略。
