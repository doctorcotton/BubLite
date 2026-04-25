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

- `torch>=2.3.1`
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

额外说明（SAM2 large 必须满足）：

- `torch` 版本必须 `>=2.3.1`
- `CUDA` 必须可用（不支持 CPU 静默降级）
- `sam2._C` 扩展必须可导入（若失败请在 `sam2` 源码目录执行 `python setup.py build_ext --inplace`）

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

WS 事件流约定（统一审计）：

- 服务端会主动推送增量事件，客户端无需先发送文本才可接收。
- 每条 WS 事件都包含协议元字段：`event_id`（严格递增）、`published_at`（UTC 时间戳）、`dedupe_key`（服务端幂等键）。
- 服务端支持基于 `cursor`（最后已消费的 `event_id`）的断点续传：仅下发 `event_id > cursor` 的事件。
- 连接参数：
  - 兼容模式（默认）：`/ws/events?mode=compat[&cursor=N]`，适配旧客户端并提供新字段。
  - 严格模式：`/ws/events?mode=strict&cursor=N`，要求显式游标；可发送 `{"ack_event_id": N}` 进行游标确认。
- 严格模式下，非法 `mode/cursor/ack_event_id` 会直接关闭连接（协议错误），不做静默兜底。
- 任务取消后会连续发布两条事件：
  - `pipeline.error`（`stage=pipeline.cancel`，用于统一错误审计流）
  - `pipeline.cancel`（用于显式表达取消状态）
- `pipeline.cancel` 负载字段：`task_id`、`status`、`cancel_reason`、`cancelled_at`、`stage`。
- 建议前端优先按 `event_id` 做游标续传、按 `dedupe_key` 做幂等去重；旧逻辑可作为兼容回退。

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
  io/        # 视频文件输入（FrameSource 实现）
  data/      # 伪标注生成与复核
  train/     # 模型基准与选择
  infer/     # 跟踪、计数、重叠修正、性质统计
  pipeline/  # 视频推理闭环编排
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

如首次安装 SAM2 后报原生扩展导入错误，请执行：

```bash
cd sam2
python setup.py build_ext --inplace
```

### 8.2 如何确认已安装

```bash
uv run python -c "import ultralytics, sam2, torch; print('ok')"
uv run python scripts/check_env.py
```

只要有任一模块无法导入，`check_env.py` 会直接失败并打印缺失项。

### 8.3 视频闭环运行（YOLO + Tracker + Counter，异步任务）

服务启动：

```bash
uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload
```

提交一次视频文件闭环任务（非阻塞）：

```bash
curl -X POST "http://127.0.0.1:8000/pipeline/video/run" \
  -H "Content-Type: application/json" \
  -d '{
    "video_path": "E:/data/demo.mp4",
    "model_path": "E:/models/yolo-seg.pt",
    "source_id": "cam-1",
    "start_frame": 0,
    "max_frames": 200,
    "conf_threshold": 0.25,
    "iou_threshold": 0.45
  }'
```

返回示例（接口立即返回）：

```json
{"ok": true, "task_id": "8b5f...2f2a", "status": "queued"}
```

按 `task_id` 查询任务状态：

```bash
curl "http://127.0.0.1:8000/pipeline/video/status/8b5f...2f2a"
```

查询最近任务历史：

```bash
curl "http://127.0.0.1:8000/pipeline/video/history?limit=20"
curl "http://127.0.0.1:8000/pipeline/video/history?limit=20&status=failed"
```

取消任务（`queued` 立即取消，`running` 协作取消）：

```bash
curl -X POST "http://127.0.0.1:8000/pipeline/video/cancel/8b5f...2f2a" \
  -H "Content-Type: application/json" \
  -d '{"reason":"manual stop"}'
```

兼容状态入口（最新任务快照）：

```bash
curl "http://127.0.0.1:8000/pipeline/video/status"
```

说明：

- `model_path` 必须是可读取的本地模型文件，缺失会直接失败。
- 当前推理适配要求分割掩码输出；若模型仅返回检测框会直接失败（不做静默降级）。
- 任务状态流转：`queued -> running -> succeeded|failed|cancelled`，失败详情包含 `error_code/stage/frame_id/message`。
- 协作取消语义：`running` 任务不会被强制杀线程，而是在帧处理检查点尽快安全退出并落为 `cancelled`。
- 提交保护：当 `running + queued` 达到 `max_workers + max_queue_size` 时，`/pipeline/video/run` 返回 `429`，并携带 `TASK_QUEUE_FULL`。
- 读取到视频尾、坏帧、模型推理异常都会显式失败并记录在任务错误字段，同时发布 `pipeline.error` 事件。

### 8.4 SAM2 large 标注任务（首帧提示 + 视频传播）

SAM2 路由用于高质量回标/标注，默认强制 `CUDA`，不支持 CPU 兜底。

```bash
curl -X POST "http://127.0.0.1:8000/pipeline/video/run" \
  -H "Content-Type: application/json" \
  -d '{
    "video_path": "E:/data/bubbles.mp4",
    "infer_backend": "sam2",
    "sam2_model_cfg": "E:/models/sam2/sam2.1_hiera_l.yaml",
    "sam2_checkpoint": "E:/models/sam2/sam2.1_hiera_large.pt",
    "sam2_prompt_points": [[210.0, 350.0]],
    "sam2_prompt_labels": [1],
    "sam2_obj_id": 1,
    "sam2_device": "cuda",
    "source_id": "cam-1",
    "start_frame": 0,
    "max_frames": 200
  }'
```

参数约束（fail-fast）：

- `infer_backend` 仅允许 `yolo` 或 `sam2`
- 当 `infer_backend=sam2` 时，`sam2_model_cfg/sam2_checkpoint/sam2_prompt_points/sam2_prompt_labels` 必填
- `sam2_device` 必须是 `cuda`
- 首帧提示参数与标签数量不一致会直接失败

### 8.5 线上与回标闭环建议

- 线上实时推理主链路使用 `YOLO-seg`
- 将低置信度、高重叠、异常轨迹帧打入疑难样本池
- 疑难样本通过 `SAM2 large` 回标后重新进入训练集
- 训练回归不达标时禁止替换线上模型（不静默放行）

### 8.6 三人气泡标注流程（CVAT + SAM + COCO）

推荐使用 CVAT 建立气泡实例分割项目，标签先只保留 `bubble`。SAM/SAM2 只做预分割提效，所有 mask 必须经人工修边和复核后才能进入训练集。

协作规则：

- A、B 两人各负责约 45% 主标；C 负责约 10% 难例标注、规则维护和批次抽检。
- 每批至少抽检 15% 图片，优先抽检高密度、贴边、粘连、低对比度样本。
- 最小面积阈值默认 `16 px^2`；低于阈值的目标不进入训练 COCO。
- 边缘截断气泡只标可见部分；重叠气泡按可见边界拆成独立实例。
- 模糊到无法判断边界的样本进入人工 review，不强行猜。

CVAT 导出格式以 COCO instance segmentation 为唯一源格式；如训练需要 YOLO-seg，应从 COCO 生成，不反向维护两套真值。

导出后先运行仓库校验：

```bash
uv run python scripts/validate_coco_annotations.py E:/data/bubbles/annotations.json --image-root E:/data/bubbles/images
```

校验会 fail-fast 检查 JSON 结构、图片路径、类别、空 mask、过小 mask，并输出每张图的实例数量、面积分布和覆盖率统计，用于优先暴露标注偏差。

视频先抽帧生成 CVAT 初始包：

```bash
uv run python scripts/prepare_cvat_video_annotations.py tests/fixtures/videos/20260425-144827.mp4 --output-dir data/cvat/20260425-144827 --every-n-frames 30
```

然后执行 SAM2 图像级预标注（默认强制 GPU 和 sam2 可用）：

```bash
uv run python scripts/preannotate_cvat_frames_sam2.py data/cvat/20260425-144827 --min-area 16 --max-area-ratio 0.75
```

可通过以下方式提供 SAM2 权重路径（二选一）：

- 命令行参数：`--model-cfg-path <sam2_yaml> --checkpoint-path <sam2_pt>`
- 环境变量：`SAM2_MODEL_CFG_PATH`、`SAM2_CHECKPOINT_PATH`

若未提供路径、`torch/sam2` 导入失败或 CUDA 不可用，脚本会直接失败并打印明确错误，不会静默生成空标注。

输出目录包含 `images/`、`annotations.coco.json`、`manifest.json` 和 `sam2_preannotate_report.json`。其中 `annotations.coco.json` 为 SAM2 初版，导入 CVAT 后仍需人工修正。

## 9. CI 双层门禁（Fast + ML）

- `ci-fast`（快速门禁）
  - 触发：`pull_request`、`push`
  - 依赖：`uv sync --group dev`
  - 执行：`uv run pytest` + `uv run pytest -q tests/test_pipeline_real_video_regression.py`
  - 目标：给 PR 提供更快反馈
- `ci-ml`（重依赖门禁）
  - 触发：关键路径变更的 `pull_request` + `workflow_dispatch` 手动触发
  - 路径：`pyproject.toml`、`scripts/**`、`src/io/**`、`src/infer/**`、`src/pipeline/**`、`src/service/**`、`src/train/**`、`tests/**`、`tests/fixtures/videos/**`
  - 依赖：`uv sync --group dev --group ml`
  - 执行：`uv run python scripts/check_env.py` + `uv run pytest`
  - 目标：对 ML 依赖和环境完整性做严格校验

两层都启用了并发取消与超时控制；任何一步命令失败都会直接失败，不做静默忽略。
