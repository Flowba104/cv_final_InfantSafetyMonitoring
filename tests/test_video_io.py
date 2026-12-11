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


def _box(typ: bytes, payload: bytes) -> bytes:
    import struct
    return struct.pack(">I", 8 + len(payload)) + typ + payload


def _fake_mp4(path, handler: bytes, stss: list[int] | None):
    """moov/trak/mdia/(hdlr, minf/stbl/stss) 만 있는 최소 MP4 구조 (keyframe_indices 파서 검증용)."""
    import struct
    hdlr = _box(b"hdlr", b"\0" * 4 + b"\0" * 4 + handler + b"\0" * 12 + b"\0")
    stbl_kids = _box(b"stss", b"\0" * 4 + struct.pack(f">I{len(stss)}I", len(stss), *stss)) if stss is not None else b""
    stbl = _box(b"stbl", stbl_kids)
    mdia = _box(b"mdia", hdlr + _box(b"minf", stbl))
    path.write_bytes(_box(b"ftyp", b"isom" + b"\0" * 4) + _box(b"moov", _box(b"trak", mdia)) + _box(b"mdat", b"\0" * 16))
    return path


def test_keyframe_indices(tmp_path):
    from ism.io.video import keyframe_indices
    assert keyframe_indices(_fake_mp4(tmp_path / "a.mp4", b"vide", [1, 13, 25])) == [0, 12, 24]   # 1부터 → 0부터
    assert keyframe_indices(_fake_mp4(tmp_path / "b.mp4", b"vide", None)) is None                # stss 없음 = 전부 키프레임
    with pytest.raises(ValueError):
        keyframe_indices(_fake_mp4(tmp_path / "c.mp4", b"soun", [1]))                            # 영상 트랙 없음
