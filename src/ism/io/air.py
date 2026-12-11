"""AIR-125 / AIR-400 클립 로더: 영상(MP4) + 호흡 GT(HDF5)를 같은 프레임 축으로 읽는다.

실제 구조 (2026-12-11, AIR-125 S01~S05 99개 전수 확인, docs/DATASET.md):
- 파일 쌍: `S0N/NNN.mp4` + 같은 이름 `S0N/NNN.hdf5` (AIR-400 확장분은 `SNN/N.mp4` + `SNN/out/N.hdf5`, 서버 목록 기준)
- HDF5 key: `filename`(원본 녹화 파일명, 예: `nooie_20230116-095602@300000-3.mp4` — 클립 파일명이 아님),
  `impulse`(N,) 0/1 숨 마커, `respiration`(N,) 0~0.1995 파형
- 99개 전부 GT 길이 N = 디코딩 프레임 수 = 컨테이너 frame_count → **GT 샘플 i = 영상 프레임 i**, fs = 영상 fps
- impulse=1 위치 = `respiration`의 극대 (내부 극대 100% 일치, 경계 프레임 0/N-1에만 있는 6건도 값이 최대 0.1995)

IR/RGB 판정은 HSV 채도(S) 평균으로 한다. IR 영상은 거의 회색조라 채도가 낮다.
- dev 실측: IR(10 fps) S = 5.7~22.7, RGB(15 fps) S = 33.3~53.5 → 임계값 28 (두 분포 사이 중간 근처)
- fps로도 지금은 완벽히 갈리지만(IR 10 / RGB 15), 그것은 이 데이터셋의 녹화 설정 우연이라 판정 근거로 쓰지 않는다
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import h5py
import numpy as np

from .video import probe

IR_SATURATION_THRESHOLD = 28.0


@dataclass
class AirClip:
    clip_id: str              # 예: "S01/001" (데이터셋 접두어는 호출 쪽에서 붙임, D009)
    video_path: Path
    h5_path: Path
    fps: float                # 영상 컨테이너 기준
    n_frames: int
    width: int
    height: int
    impulse: np.ndarray = field(repr=False)       # (N,) bool, 숨 마커
    respiration: np.ndarray = field(repr=False)   # (N,) float 파형
    source_filename: str = ""                     # HDF5 `filename` (원본 녹화 이름)
    modality: str | None = None                   # "IR" / "RGB" / None(판정 안 함)

    @property
    def impulse_frames(self) -> np.ndarray:
        return np.flatnonzero(self.impulse)

    @property
    def impulse_times_s(self) -> np.ndarray:
        return self.impulse_frames / self.fps

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps


def find_label(video_path: str | Path) -> Path:
    """영상에 대응하는 HDF5 경로. 같은 폴더의 `<stem>.hdf5` → 없으면 `out/<stem>.hdf5`."""
    v = Path(video_path)
    for cand in (v.with_suffix(".hdf5"), v.parent / "out" / f"{v.stem}.hdf5"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"라벨 HDF5 없음: {v}")


def list_clips(root: str | Path, subjects: list[str] | None = None) -> list[tuple[str, Path, Path]]:
    """(clip_id, mp4, hdf5) 목록. 라벨이 없는 영상(예: AIR-400 S02의 41~60)은 건너뛴다.

    root는 피험자 폴더(S01, ...)를 담은 폴더 (예: `<air125>/AIR_125`).
    """
    root = Path(root)
    out = []
    for sdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.upper().startswith("S")):
        if subjects and sdir.name not in subjects:
            continue
        for mp4 in sorted(sdir.glob("*.mp4"), key=lambda p: (len(p.stem), p.stem)):
            try:
                out.append((f"{sdir.name}/{mp4.stem}", mp4, find_label(mp4)))
            except FileNotFoundError:
                continue
    return out


def load_gt(h5_path: str | Path) -> tuple[np.ndarray, np.ndarray, str]:
    """(impulse bool (N,), respiration float (N,), 원본 filename)."""
    with h5py.File(h5_path, "r") as f:
        impulse = np.asarray(f["impulse"][:], float) > 0.5
        resp = np.asarray(f["respiration"][:], float)
        name = f["filename"][()] if "filename" in f else b""
    name = name.decode() if isinstance(name, bytes) else str(name)
    if impulse.shape != resp.shape:
        raise ValueError(f"impulse/respiration 길이 불일치: {impulse.shape} vs {resp.shape} ({h5_path})")
    return impulse, resp, name


def mean_saturation(video_path: str | Path, n_samples: int = 10) -> float:
    """영상 전체에 고르게 뽑은 n_samples 프레임의 HSV 채도 평균 (0~255)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없음: {video_path}")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idxs = np.linspace(0, max(n - 1, 0), n_samples).astype(int) if n > 0 else [0]
        sats = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok:
                sats.append(float(cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)[..., 1].mean()))
        if not sats:
            raise IOError(f"프레임을 읽을 수 없음: {video_path}")
        return float(np.mean(sats))
    finally:
        cap.release()


def detect_modality(video_path: str | Path, threshold: float = IR_SATURATION_THRESHOLD) -> str:
    """채도 평균 < threshold 이면 "IR", 아니면 "RGB"."""
    return "IR" if mean_saturation(video_path) < threshold else "RGB"


def load_clip(video_path: str | Path, h5_path: str | Path | None = None, clip_id: str | None = None,
              modality: bool = True, strict: bool = True) -> AirClip:
    """영상 메타데이터 + GT를 읽어 AirClip으로. 프레임 자체는 `ism.io.video.iter_frames`로 따로 읽는다.

    strict=True 이면 GT 길이 ≠ 영상 frame_count 일 때 ValueError (동기화가 깨진 클립을 조용히 쓰지 않기 위해).
    """
    v = Path(video_path)
    h = Path(h5_path) if h5_path else find_label(v)
    info = probe(v)
    impulse, resp, name = load_gt(h)
    if strict and impulse.size != info.frame_count:
        raise ValueError(f"GT 길이 {impulse.size} ≠ 영상 프레임 수 {info.frame_count}: {v}")
    return AirClip(clip_id or f"{v.parent.name}/{v.stem}", v, h, info.fps, info.frame_count,
                   info.width, info.height, impulse, resp, name,
                   detect_modality(v) if modality else None)
