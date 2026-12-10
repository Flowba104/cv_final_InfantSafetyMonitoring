"""합성 영상을 만들어 probe / iter_frames 동작 확인 (실제 데이터셋 불필요)."""
import cv2
import numpy as np
import pytest

from ism.io.video import iter_frames, probe


@pytest.fixture
def tiny_video(tmp_path):
    path = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(20):
        w.write(np.full((48, 64, 3), i * 10, np.uint8))
    w.release()
    return path


def test_probe(tiny_video):
    info = probe(tiny_video)
    assert (info.width, info.height) == (64, 48)
    assert info.fps == pytest.approx(10.0)
    assert info.frame_count == 20
    assert info.duration_s == pytest.approx(2.0)


def test_iter_frames_step_gray_resize(tiny_video):
    frames = list(iter_frames(tiny_video, step=5, gray=True, resize=(32, 24)))
    assert [i for i, _ in frames] == [0, 5, 10, 15]
    assert frames[0][1].shape == (24, 32)


def test_missing_file_raises(tmp_path):
    with pytest.raises(IOError):
        probe(tmp_path / "nope.mp4")
