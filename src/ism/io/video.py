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
