"""Streamlit 앱 smoke test: 가짜 streamlit 모듈 + 합성 캐시로 세 탭 코드가 끝까지 실행되는지 확인.

streamlit이 설치되어 있지 않아도 돌아간다 (위젯은 기본값을 돌려주고 출력 호출은 기록만).
"""
import json
import runpy
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
h5py = pytest.importorskip("h5py")

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


class FakeSt(types.ModuleType):
    def __init__(self, overrides=None):
        super().__init__("streamlit")
        self.calls = []
        self.overrides = overrides or {}
        self.session_state = {}

    def _rec(self, name, *a, **k):
        self.calls.append(name)

    def __getattr__(self, name):           # 출력 함수(title, caption, metric, line_chart, dataframe, image, ...)
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: self._rec(name, *a, **k)

    def cache_data(self, f):
        return f

    def tabs(self, names):
        return [nullcontext() for _ in names]

    def container(self, **k):
        return nullcontext()

    def columns(self, spec):
        return [self] * (spec if isinstance(spec, int) else len(spec))

    def empty(self):                       # placeholder: container() + 모든 출력 함수 (image, altair_chart, ...)
        fake = self

        class _Slot:
            container = staticmethod(nullcontext)

            def __getattr__(self, name):
                return getattr(fake, name)
        return _Slot()

    def selectbox(self, label, options, format_func=str, key=None, **k):
        [format_func(o) for o in options]
        return options[0]

    def radio(self, label, options, index=0, key=None, **k):
        return self.overrides.get(key, options[index])

    @property
    def sidebar(self):
        return self

    def checkbox(self, label, value=False, key=None, **k):
        return self.overrides.get(key, value)

    def select_slider(self, label, options, value=None, key=None, **k):
        return value

    def slider(self, label, lo, hi, value=None, step=None, key=None, **k):
        return value

    def stop(self):
        raise RuntimeError("st.stop")


def _make_cache(tmp: Path, n=300, fps=10.0):
    root = tmp / "AIR125" / "AIR_125" / "S01"; root.mkdir(parents=True)
    cache = tmp / "cache"; (cache / "roi").mkdir(parents=True); (cache / "motion").mkdir()
    t = np.arange(n) / fps
    imp = np.zeros(n); imp[np.arange(5, n, 30)] = 1; imp[150:220] = 0          # 7 s 간격 → 경보 사건
    with h5py.File(root / "001.hdf5", "w") as f:
        f["impulse"] = imp; f["respiration"] = imp * 0.1; f["filename"] = b"001.mp4"
    s = np.sin(2 * np.pi * 0.33 * t).astype(np.float32)
    m = {f"{k}_{a}": (s if a == "fy" else 0.1 * s) for k in ("body", "torso", "official") for a in ("fx", "fy")}
    m |= {"bg_fx": np.zeros(n, np.float32), "bg_fy": np.zeros(n, np.float32)}
    np.savez(cache / "motion" / "air125_S01_001.npz", **m, fps=fps, n_frames=n, scale=0.25)
    import cv2                                               # 합성 영상 320x180 (원본 좌표계 = 이 크기)
    vw = cv2.VideoWriter(str(root / "001.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    rng = np.random.default_rng(0); base = (rng.random((180, 320, 3)) * 255).astype(np.uint8)
    for k in range(n):
        vw.write(np.roll(base, int(round(2 * np.sin(2 * np.pi * 0.33 * k / fps))), axis=0))
    vw.release()
    body, torso = [60.0, 40.0, 260.0, 170.0], [120.0, 80.0, 220.0, 150.0]
    roi = {"clip": "S01/001", "modality": "IR", "fps": fps, "n_frames": n, "frame_shape": [180, 320],
           "bg": [270, 10, 315, 60], "bg_ok": True,
           "dets": [{"body": body, "face": None}] * 30, "torso_rule": ["fallback"] * n,
           "body": [body] * n, "torso": [torso] * n, "official": [torso] * n, "face": [[70.0, 45.0, 110.0, 85.0]] * n}
    (cache / "roi" / "air125_S01_001.json").write_text(json.dumps(roi), encoding="utf-8")
    local = tmp / "local.yaml"
    local.write_text(f"paths:\n  air125: '{(tmp / 'AIR125').as_posix()}'\n  cache: '{cache.as_posix()}'\n", encoding="utf-8")
    return local


def _metrics(tmp: Path):
    d = tmp / "metrics"; d.mkdir()
    grp = {"n_clips": 1, "body_rate_mean": 1.0, "face_rate_mean": 0.5, "frac_fallback_mean": 0.2,
           "jitter_smooth_px_median": 5.0, "bg_ok": 1}
    (d / "step3_roi_stats.json").write_text(json.dumps({"all": grp, "by_modality": {"IR": grp}}), encoding="utf-8")
    row = {"subject_mean_mae": 1.0, "subject_sd_mae": 0.1,
           "all": {"acc_within_3bpm": 0.9, "breath_f1": 0.5, "mae_bpm": 1.0, "alarm_false_per_hour": 2.0},
           "by_modality": {"IR": {"mae_bpm": 1.0, "acc_within_3bpm": 0.9, "breath_f1": 0.5}}}
    res = {"chosen": {"roi": "body", "bg": True, "method": "peak", "win_s": 20.0},
           "exp002_roi": {"variable": "roi", "chosen": "body", "rows": {"torso": row, "body": row}}}
    (d / "step4_rr_results.json").write_text(json.dumps(res), encoding="utf-8")
    (d / "step4_test_S05.json").write_text(json.dumps(row), encoding="utf-8")
    one = {"clip": "S01/001", "mae_bpm": 1.0, "breath_f1": 0.9, "face_rate": 1.0, "n_candidates": 1}
    demo = {"day": one, "night": one, "noise": {**one, "mae_vel_bpm": 9.0, "mae_disp_bpm": 1.0, "comb2s_threshold_p75": 0.1}}
    (d / "step6_demo_clips.json").write_text(json.dumps(demo), encoding="utf-8")
    return d


PAGES = ["Demo Reel", "How It Works", "Live Monitor", "Alert Cases", "Experiment Cases", "Experiments", "Analysis", "Video"]


@pytest.mark.parametrize("with_metrics,play", [(False, False), (True, True)])
def test_app_runs_all_tabs(tmp_path, monkeypatch, with_metrics, play):
    local = _make_cache(tmp_path)
    monkeypatch.setenv("ISM_LOCAL_CONFIG", str(local))
    monkeypatch.setenv("ISM_METRICS_DIR", str(_metrics(tmp_path) if with_metrics else tmp_path / "none"))
    fake = FakeSt({"mon_play": play, "vid_play": play, "ac_auto": play, "ac_loop": False, "dr_auto": play, "dr_loop": False, "hw_auto": play, "hw_loop": False})
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.setattr("time.sleep", lambda s: None)
    for page in PAGES:                                       # 사이드바 메뉴: 화면마다 따로 실행
        fake.overrides["page"] = page
        runpy.run_path(str(APP), run_name="__main__")
    assert fake.calls.count("line_chart") >= 4                  # 모니터 1+ / 분석 4
    assert "altair_chart" in fake.calls and "error" not in fake.calls   # 영상 탭: 신호 그래프, 영상 열기 성공
    assert fake.calls.count("image") >= (20 if play else 2)     # Video + Alert Cases 프레임 (재생 시 여러 장)
    assert fake.calls.count("altair_chart") >= 2                # Video + Alert Cases 신호 그래프
    assert "button" in fake.calls                               # Alert Cases 대표 사례 버튼
    assert "metric" in fake.calls
    if with_metrics:
        assert fake.calls.count("markdown") >= 3                # Demo Reel 제목·설명
        assert fake.calls.count("dataframe") >= 4               # ROI 위치 + exp001 + exp002 + test
    else:
        assert fake.calls.count("info") >= 2                    # 실험 결과 없음 안내
