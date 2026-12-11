"""합성 영상 + 합성 HDF5로 AIR 로더 동작 확인 (실제 데이터셋 불필요)."""
import cv2
import h5py
import numpy as np
import pytest

from ism.io.air import find_label, list_clips, load_clip, load_gt, mean_saturation

FPS, N, W, H = 10.0, 30, 64, 48


def _write_video(path, color: bool, n=N):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(n):
        if color:   # 채도가 높은 단색 (BGR = 파랑 계열)
            fr = np.zeros((H, W, 3), np.uint8); fr[..., 0] = 200; fr[..., 2] = 30 + i
        else:       # 회색조 (IR 흉내)
            fr = np.full((H, W, 3), 60 + i, np.uint8)
        w.write(fr)
    w.release()


def _write_h5(path, n=N, impulse_at=(3, 13, 23)):
    imp = np.zeros(n); imp[list(impulse_at)] = 1
    with h5py.File(path, "w") as f:
        f["filename"] = b"orig_recording.mp4"
        f["impulse"] = imp
        f["respiration"] = np.convolve(imp, np.hanning(7), mode="same") * 0.2


@pytest.fixture
def subject_dir(tmp_path):
    s = tmp_path / "AIR" / "S01"; s.mkdir(parents=True)
    _write_video(s / "001.avi", color=False); _write_h5(s / "001.hdf5")
    _write_video(s / "002.avi", color=True); _write_h5(s / "002.hdf5")
    return s


def _mp4(p):  # list_clips는 *.mp4만 찾으므로 이름만 바꿔 둔다 (컨테이너는 OpenCV가 내용으로 판별)
    q = p.with_suffix(".mp4"); p.rename(q); return q


def test_load_gt(subject_dir):
    imp, resp, name = load_gt(subject_dir / "001.hdf5")
    assert imp.dtype == bool and imp.shape == resp.shape == (N,)
    assert np.flatnonzero(imp).tolist() == [3, 13, 23]
    assert name == "orig_recording.mp4"


def test_load_clip_sync_and_modality(subject_dir):
    ir = load_clip(subject_dir / "001.avi")
    rgb = load_clip(subject_dir / "002.avi")
    assert ir.n_frames == ir.impulse.size == N
    assert ir.fps == pytest.approx(FPS)
    assert ir.impulse_times_s.tolist() == pytest.approx([0.3, 1.3, 2.3])
    assert ir.modality == "IR" and rgb.modality == "RGB"
    # 회색조도 MJPG 압축 색 잡음 때문에 S가 0은 아니다 (실측 ~7). 임계값(28)과의 거리만 본다
    assert mean_saturation(subject_dir / "001.avi") < 15 < 100 < mean_saturation(subject_dir / "002.avi")


def test_length_mismatch_raises(subject_dir):
    _write_h5(subject_dir / "001.hdf5", n=N + 5, impulse_at=(3,))
    with pytest.raises(ValueError):
        load_clip(subject_dir / "001.avi")
    assert load_clip(subject_dir / "001.avi", strict=False).impulse.size == N + 5


def test_list_clips_skips_unlabeled_and_finds_out_dir(subject_dir):
    _mp4(subject_dir / "001.avi"); _mp4(subject_dir / "002.avi")
    _write_video(subject_dir / "003.avi", color=False); _mp4(subject_dir / "003.avi")   # 라벨 없음
    s2 = subject_dir.parent / "S02"; (s2 / "out").mkdir(parents=True)                    # AIR-400식 out/N.hdf5
    _write_video(s2 / "10.avi", color=False); _mp4(s2 / "10.avi")
    _write_video(s2 / "2.avi", color=False); _mp4(s2 / "2.avi")
    _write_h5(s2 / "out" / "10.hdf5"); _write_h5(s2 / "out" / "2.hdf5")
    ids = [c for c, _, _ in list_clips(subject_dir.parent)]
    assert ids == ["S01/001", "S01/002", "S02/2", "S02/10"]
    assert find_label(s2 / "2.mp4") == s2 / "out" / "2.hdf5"
    assert [c for c, _, _ in list_clips(subject_dir.parent, subjects=["S02"])] == ["S02/2", "S02/10"]
