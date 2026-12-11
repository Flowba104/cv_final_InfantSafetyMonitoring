"""영상 입력: MP4 파일 / 웹캠 공통 인터페이스.

source 가 int 이면 웹캠 번호, str/Path 이면 파일 경로.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    fourcc: str

    def to_dict(self) -> dict:
        return asdict(self)


def _open(source) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없음: {source}")
    return cap


def probe(source) -> VideoInfo:
    """해상도, FPS, 프레임 수, 길이. 컨테이너 메타데이터 기준이라 실제 디코딩 프레임 수와 다를 수 있음."""
    cap = _open(source)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).strip("\x00")
        return VideoInfo(str(source), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps, n,
                         n / fps if fps > 0 else float("nan"), fourcc)
    finally:
        cap.release()


def iter_frames(source, step: int = 1, max_frames: int | None = None, start: int = 0,
                gray: bool = False, resize: tuple[int, int] | None = None
                ) -> Iterator[tuple[int, np.ndarray]]:
    """(프레임 번호, BGR 또는 gray uint8 프레임)을 순서대로 반환."""
    cap = _open(source)
    try:
        if start and not isinstance(source, int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx, yielded = start, 0
        while max_frames is None or yielded < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - start) % step == 0:
                if resize:
                    frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
                if gray:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                yield idx, frame
                yielded += 1
            idx += 1
    finally:
        cap.release()


def keyframe_indices(path) -> list[int] | None:
    """MP4/MOV 영상 트랙의 키프레임(sync sample) 번호 목록 (0부터). 설치 없이 표준 라이브러리로 `stss` box를 읽는다.

    - 위치: moov/trak/mdia/minf/stbl/stss, 영상 트랙은 mdia/hdlr의 handler_type == 'vide'
    - stss 항목은 1부터 세는 샘플 번호 → 0부터로 바꿔 반환. 샘플 순서는 디코딩 순서라서 B-frame이 있으면
      표시 순서와 조금 다를 수 있다 (AIR 영상은 Step 3에서 확인, #12)
    - stss가 없으면 "모든 샘플이 키프레임"이라는 뜻(MP4 규격) → None 반환
    용도: RGB 15 fps 움직임 신호의 1 Hz(60 bpm) 피크가 GOP(키프레임 간격) 때문인지 확인 (#12)
    """
    import struct

    def boxes(buf: bytes, start: int = 0, end: int | None = None):
        i, end = start, len(buf) if end is None else end
        while i + 8 <= end:
            size, typ = struct.unpack(">I4s", buf[i:i + 8])
            hdr = 8
            if size == 1:
                size = struct.unpack(">Q", buf[i + 8:i + 16])[0]; hdr = 16
            elif size == 0:
                size = end - i
            if size < hdr:
                break
            yield typ.decode("latin-1"), i + hdr, i + size
            i += size

    def child(buf, s, e, name):
        return next(((a, b) for t, a, b in boxes(buf, s, e) if t == name), None)

    with open(path, "rb") as f:
        data = f.read()   # AIR 클립은 수 MB라 통째로 읽는다
    moov = child(data, 0, len(data), "moov")
    if moov is None:
        raise ValueError(f"moov box 없음: {path}")
    for t, s, e in boxes(data, *moov):
        if t != "trak":
            continue
        mdia = child(data, s, e, "mdia")
        hdlr = mdia and child(data, *mdia, "hdlr")
        if not hdlr or data[hdlr[0] + 8:hdlr[0] + 12] != b"vide":   # version/flags 4 + pre_defined 4
            continue
        minf = child(data, *mdia, "minf")
        stbl = minf and child(data, *minf, "stbl")
        stss = stbl and child(data, *stbl, "stss")
        if not stss:
            return None
        n = struct.unpack(">I", data[stss[0] + 4:stss[0] + 8])[0]
        return [v - 1 for v in struct.unpack(f">{n}I", data[stss[0] + 8:stss[0] + 8 + 4 * n])]
    raise ValueError(f"영상 트랙 없음: {path}")
