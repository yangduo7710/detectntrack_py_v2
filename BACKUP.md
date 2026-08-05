# 工程备份与回退说明

## 目录角色

| 目录 | 含义 | 可否改 |
|------|------|--------|
| `detectntrack_py/` | **原工程备份**（2026-07-30，无 track_verify） | 尽量别改 |
| `detectntrack_py_v2/` | **当前开发版**（验证/纠偏迭代中） | 日常改这里 |
| `detectntrack_py_v2_snapshot_20260804/` | **v2 快照**（2026-08-04：loose_conf、miss=5、score=0.85） | 只读回退用 |

## 怎么回退

### 回到完全无 verify 的旧版
```powershell
cd "C:\work\7.6单模态红外\detectntrack_py"
python run_from_config.py --config config/run_mt11_visible_v9.yaml
```

### 回到今天这份 v2 快照（覆盖当前 v2 前请先再拷一份）
```powershell
# 可选：先把坏掉的 v2 另存
# robocopy detectntrack_py_v2 detectntrack_py_v2_broken /E /XD outputs __pycache__ .pytest_cache

Remove-Item -Recurse -Force ".\detectntrack_py_v2"
robocopy ".\detectntrack_py_v2_snapshot_20260804" ".\detectntrack_py_v2" /E
```

## 原则
- 大改前先再打一份 `detectntrack_py_v2_snapshot_YYYYMMDD`
- 不要在 `detectntrack_py/` 上做实验
