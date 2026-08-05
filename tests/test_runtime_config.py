from pathlib import Path

import pytest
import yaml

from run_from_config import read_runtime_config


def _write_config(tmp_path: Path, imgsz):
    config = {
        "paths": {
            "video_path": "input.mp4",
            "detect_weights": "detector.pt",
            "track_config": "tracker.yaml",
            "track_weights": "tracker.pth",
            "track_repo": ".",
        },
        "detect": {"imgsz": imgsz},
        "output": {"output_dir": "outputs"},
    }
    config_path = tmp_path / "run.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_runtime_config_preserves_scalar_imgsz(tmp_path):
    config_path = _write_config(tmp_path, 960)

    runtime_config = read_runtime_config(str(config_path))

    assert runtime_config["imgsz"] == 960


def test_runtime_config_accepts_rectangular_imgsz(tmp_path):
    config_path = _write_config(tmp_path, [736, 1280])

    runtime_config = read_runtime_config(str(config_path))

    assert runtime_config["imgsz"] == [736, 1280]


@pytest.mark.parametrize("imgsz", [[736], [736, 1280, 1920]])
def test_runtime_config_rejects_imgsz_sequences_without_two_values(tmp_path, imgsz):
    config_path = _write_config(tmp_path, imgsz)

    with pytest.raises(ValueError, match=r"detect\.imgsz"):
        read_runtime_config(str(config_path))
