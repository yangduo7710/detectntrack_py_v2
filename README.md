# DetectNTrack v2

面向可见光/红外无人机的单目标检测与跟踪。v2 在原 `detectntrack_py` 备份之上增加 **track 态 YOLO 周期验证**，参数分 **主控 / advanced** 两层。

原工程备份：`../detectntrack_py/`（未改动）。

## 默认资产

- 默认 YAML：`config/run.yaml`，参数与已完成输出 `outputs/mt11/mt11_visible_v93_aligned_loose.mp4` 的运行参数一致。
- 默认可见光检测权重：`config/v9.3.pt`；SHA-256 为 `b472309e3112c94073ee165ec1415cfbdacad7f7369627db37ee5f9c9b08e14f`。
- NanoTrack：`config/configv3.yaml`、`config/nanotrackv3.pth`，并保留配置引用的 `config/mobilenetv3_small_1.0.pth`。
- 红外任务：保留 `config/run_mt11_ir_rgbt.yaml` 与 `config/rgbt.pt`，不与可见光默认权重混用。

## 工作流程

```text
detect ──窗口确认入轨──> track ──每 N 帧 YOLO verify──┐
  ▲                         │                         │
  │                         │ J 硬失败（可连丢几帧）     │ 对齐 → 只确认
  │                         ▼                         │ 偏离 → 纠偏重 init
  └──局部恢复超时────── lost_recovery <──连续 verify 未命中─┘
```

## 面板字段说明（调试）

图例：`D=detect T=track L=local R=redetect V=verify`

| 字段 | 含义 | 会不会改框 |
|------|------|------------|
| `STATE` | `detect` / `track` / `lost_recovery` | — |
| `T0 J/T/S/K` | 跟踪综合分与分量；`reject:` 为失败原因 | 否（仅显示） |
| `V: miss=a/b` | 周期验证连续未命中 / 上限；到 `b` 进 `lost_recovery` | 到满才影响 |
| `V: since=c/d` | 距下次验证倒计时；稳定时 d=20/15，`miss>=1` 时切到 fast 10/8 | 本身不改框 |
| `LOST: ... roi= Cgate=` | 局部重检进度；roi 随 attempt 膨胀，Cgate 随 attempt 放松 | 重检中 |

`since` 分母：稳定跟踪用 `interval`/`small_interval`；YOLO 已开始 miss（`miss>=1`）改用 `fast_interval`/`fast_small_interval`，更快进 `lost_recovery`。局部重检用 Kalman 锚点，`search_range` 按 `range_step` 膨胀；**接受**时要求 `accept_conf`（默认 0.25，拒低分背景），`high_conf`（默认 0.45）可全图放行、不卡 center/ROI（救错锚点下的清晰真机）。

**未命中是否三次就退出？** 现为连续 **`miss_frames`（默认 5）次验证未命中** 才进恢复。图例须为英文（`cv2.putText` 不支持中文）。

`since` 涨满清零会「跳」，正常，不等于框在抖。

## 入轨 / 退出阈值怎么理解

| 参数 | 作用 | 建议 |
|------|------|------|
| `detect.conf_threshold` | YOLO 是否输出框（更低更多候选） | 0.25 可保留 |
| `target_selection.detect_conf` | 计入「入轨命中」的最低 conf | 小目标宜 **0.45~0.55**；过高（如 0.7+）大量真目标进不了 track |
| `confirm_frames` / `confirm_window` | 窗口内需几次命中 | 默认 3/5；仍难进可试 2/5 |
| `track.score_threshold` | NanoTrack 自洽 `J` 下限 | 有 verify 后宜 **0.85~0.92**；0.95 过严（显示 0.95 实际可能 0.948 被拒） |

当前可见光配置：`detect_conf: 0.5`，`score_threshold: 0.85`，`miss_frames: 5`，`loose_conf: 0.1`。

## track_verify 频率与算力

默认（可见光 yaml）：

- 普通目标：每 **20** 帧 YOLO 一次（约 30fps 时 ~1.5 次/秒）
- 小目标：每 **15** 帧一次
- 对齐良好：**不**重 init，几乎无额外跟踪开销
- 只有验证帧跑检测；其余帧纯 NanoTrack

这与「每隔十几/几十帧 detect 一次、中间靠 NanoTrack」一致。当前实现就是该思路，并多了：

- **miss 累计**：连续几次验证落空才进重检，抗单帧漏检
- **IoU 门控纠偏**：避免「每次命中都重 init」导致闪烁

部署若还要更省：把 `interval` 提到 **30**，或以后做「仅灰区才 verify」（`J` 落在中间带才跑检测）。不建议 track 态每帧 detect。

## 参数分层

| 层 | 内容 |
|---|---|
| 主控 | conf、入轨、`score_threshold`、verify 间隔/miss、`search_range` |
| `advanced` | T/S/K 权重、硬门限、history、guard 细项 |

## 目录结构（轻量）

```text
detectntrack_py_v2/
  detect_and_track.py   # 核心：FSM + NanoTrack + verify
  models.py / data_loader.py
  run_from_config.py    # 主入口
  run_visible_eval.py   # 批量评测入口（保留根目录便于调用）
  config/               # yaml + 跟踪权重配置
  tools/                # 对比/汇总辅助脚本
  tests/
  outputs/mt11/         # 当前对比视频 + events
  outputs/mt11/archive_events/  # 历史实验 events 归档
```

对比三路竖拼示例：

```powershell
python tools/stack_compare_videos.py `
  --top outputs/mt11/compare_top_v91_current.mp4 `
  --mid outputs/mt11/compare_mid_v9keep_current.mp4 `
  --bot "../detectntrack_py/outputs/mt11/mt11_visible_v9_1280x736_rerun_20260730.mp4" `
  --out outputs/compare_v91_v9keep_v1_novarify_stack.mp4
```

## 运行

```powershell
conda activate yolo
cd "C:\work\7.6单模态红外\detectntrack_py_v2"

python run_from_config.py --check --config config/run.yaml
python run_visible_eval.py config/run.yaml
```
