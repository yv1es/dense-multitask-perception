import numpy as np
import pytest

from dense_perception import train
from dense_perception.vis import colorize_depth, compose_panel, has_ffmpeg, write_gif, write_video


def test_train_wiring_on_random_tensors(tmp_path):
    trainer = train.main(["configs/smoke.yaml", f"trainer.out_dir={tmp_path}"])
    assert trainer.state.finished


def test_colorize_depth_marks_invalid_black():
    colors = colorize_depth(np.array([[0.0, 5.0, 50.0]]))
    assert (colors[0, 0] == 0).all() and colors[0, 1].sum() > colors[0, 2].sum()


@pytest.mark.skipif(not has_ffmpeg(), reason="ffmpeg not installed")
def test_video_and_gif(tmp_path):
    rgb = np.zeros((32, 64, 3), np.uint8)
    frames = [compose_panel(rgb, np.full((32, 64), i, np.uint8), np.full((32, 64), 10.0)) for i in range(4)]
    write_video(frames, tmp_path / "a.mp4", fps=10)
    write_gif(frames, tmp_path / "a.gif", fps=10, width=200)
    assert (tmp_path / "a.mp4").stat().st_size > 0 and (tmp_path / "a.gif").stat().st_size > 0
