"""ROI crop flow + 호흡수 파이프라인 검증 (합성 영상·신호, 실제 데이터 불필요)."""
import numpy as np
import pytest

from ism.metrics import breath_matching, rate_errors, windowed_rates_from_events
from ism.motion.flow import roi_motion
from ism.respiration.rr import (bandpass, detect_breaths, estimate_rr, long_gap_alarm, periodic_comb_ratio,
                                principal_signal, subtract_reference, to_displacement)

FS, H, W = 10.0, 270, 480


def _breathing_video(seconds=20, bpm=30.0, amp=3.0, seed=0):
    """정지한 잡음 배경 + 가운데 잡음 패치가 세로로 amp·sin(2π f t) px 움직임. 패치 = '아기 몸통'."""
    rng = np.random.default_rng(seed)
    bg = (rng.random((H, W)) * 255).astype(np.uint8)
    import cv2
    bg = cv2.GaussianBlur(bg, (5, 5), 0)
    patch = cv2.GaussianBlur((rng.random((120, 160)) * 255).astype(np.uint8), (5, 5), 0)
    n = int(seconds * FS)
    for i in range(n):
        fr = bg.copy()
        dy = int(round(amp * np.sin(2 * np.pi * bpm / 60 * i / FS)))
        y0, x0 = 75 + dy, 160
        fr[y0:y0 + 120, x0:x0 + 160] = patch
        yield fr


def _rois(n):
    body = np.tile([150, 60, 330, 210], (n, 1)).astype(float)
    torso = np.tile([190, 100, 290, 170], (n, 1)).astype(float)
    return {"body": body, "torso": torso, "official": torso.copy(), "bg": np.array([10, 10, 120, 120], float)}


def test_roi_motion_recovers_breathing_and_static_bg():
    n = 200
    m = roi_motion(_breathing_video(20), _rois(n), n, scale=1.0)
    assert set(m) == {f"{k}_{a}" for k in ("body", "torso", "official", "bg") for a in ("fx", "fy")}
    assert m["torso_fy"].shape == (n,) and m["torso_fy"][0] == 0
    # 움직임은 세로: |fy| 진폭 ≫ |fx|, 배경은 거의 0
    assert np.std(m["torso_fy"]) > 5 * np.std(m["torso_fx"])
    assert np.std(m["bg_fy"]) < 0.1 * np.std(m["torso_fy"])
    x = bandpass(principal_signal(m["torso_fx"], m["torso_fy"]), FS)
    _, r, _ = estimate_rr(x, FS, "fft", win_s=10)
    assert np.nanmedian(r) == pytest.approx(30.0, abs=2.0)


def test_box_too_small_gives_nan():
    n = 20
    rois = _rois(n); rois["bg"] = np.array([0, 0, 5, 5], float)
    m = roi_motion(_breathing_video(2), rois, n, scale=1.0)
    assert np.isnan(m["bg_fy"][1:]).all()


def test_principal_signal_picks_dominant_axis_and_fixes_sign():
    t = np.arange(300) / FS
    s = np.sin(2 * np.pi * 0.4 * t)
    # 움직임이 x 방향이고 fy는 아주 작은 같은 위상 성분
    p = principal_signal(3 * s, 0.1 * s)
    assert abs(np.corrcoef(p, s)[0, 1]) > 0.99
    assert np.dot(p, 0.1 * s) >= 0          # 부호: fy와 같은 방향
    assert np.allclose(principal_signal(np.full(10, np.nan), np.full(10, np.nan)), 0)


def test_subtract_reference_removes_common_spikes():
    t = np.arange(600) / FS
    breath = np.sin(2 * np.pi * (24 / 60) * t)
    spikes = np.zeros_like(t); spikes[::20] = 40.0         # 2 s 주기 전역 잡음 (0.5 Hz = 30 bpm 빗살). 에너지가 고조파로 퍼지므로 크게
    x = breath + spikes
    ref = 0.8 * spikes + 0.01 * np.random.default_rng(1).standard_normal(t.size)
    y, a = subtract_reference(x, ref)
    assert a == pytest.approx(1.25, rel=0.05)
    assert np.corrcoef(y, breath)[0, 1] > 0.99
    # 보정 전 FFT는 잡음 쪽(30 bpm 계열)에, 보정 후에는 24 bpm에
    _, r0, _ = estimate_rr(bandpass(x, FS), FS, "fft", win_s=30)
    _, r1, _ = estimate_rr(bandpass(y, FS), FS, "fft", win_s=30)
    assert abs(np.nanmedian(r1) - 24) < 1.0 and abs(np.nanmedian(r0) - 24) > 3


def test_detect_breaths_and_peak_rate_match_gt():
    t = np.arange(600) / FS
    x = bandpass(np.sin(2 * np.pi * (20 / 60) * t) + 0.05 * np.random.default_rng(2).standard_normal(t.size), FS)
    pk = detect_breaths(x, FS)
    gt = np.arange(int(0.75 * FS), 600, int(3 * FS))       # sin 피크 = 0.75 s + 3 s·k
    m = breath_matching(pk / FS, gt / FS, tol_s=0.5)
    assert m["f1"] > 0.95
    _, r, _ = estimate_rr(x, FS, "peak", win_s=30)
    _, g = windowed_rates_from_events(gt, FS, 600, 30, 1)
    e = rate_errors(r, g)
    assert e["mae_bpm"] < 0.5 and e["coverage"] == 1.0


def test_long_gap_alarm():
    fs = 10.0
    ev = [0, 20, 40, 100, 120]                 # 40→100 = 6 s 간격
    a = long_gap_alarm(ev, 150, fs, thr_s=4.0)
    assert a[:80].sum() == 0 and a[80:100].all() and a[100:].sum() == 0   # 40 + 4 s = 80부터 다음 숨 100 전까지
    assert long_gap_alarm(ev, 150, fs, thr_s=7.0).sum() == 0
    assert long_gap_alarm([], 50, fs).sum() == 0


def test_periodic_comb_ratio_separates_2s_spikes_from_breathing():
    t = np.arange(600) / FS
    breath = np.sin(2 * np.pi * (22 / 60) * t)
    spikes = np.zeros_like(t); spikes[::20] = 1.0
    noise = 0.05 * np.random.default_rng(3).standard_normal(t.size)
    assert periodic_comb_ratio(breath + noise, FS) < 0.1
    assert periodic_comb_ratio(spikes + noise, FS) > 0.6
    assert np.isnan(periodic_comb_ratio(np.zeros(50), FS))


def _asym_breathing(bpm, fs, n, rise=0.2):
    """빨리 들이쉬고(주기의 rise) 천천히 내쉬는 비대칭 변위 파형."""
    ph = (np.arange(n) / fs * bpm / 60) % 1.0
    return np.where(ph < rise, ph / rise, (1 - ph) / (1 - rise)) ** 3


def test_displacement_fixes_harmonic_doubling_of_velocity():
    fs, n, bpm = 10.0, 600, 20.0
    d = _asym_breathing(bpm, fs, n)
    v = np.diff(d, prepend=d[0])                              # flow = 속도
    assert np.allclose(to_displacement(v) - to_displacement(v).mean(), d - d.mean(), atol=1e-3)   # 평균 제거로 생기는 아주 작은 선형 표류 허용
    _, r_vel, _ = estimate_rr(bandpass(v, fs), fs, "fft", win_s=30)
    _, r_disp, _ = estimate_rr(bandpass(to_displacement(v), fs), fs, "fft", win_s=30)
    assert abs(np.nanmedian(r_disp) - bpm) < 1.0
    assert abs(np.nanmedian(r_vel) - 2 * bpm) < 1.0            # 속도 신호는 2차 고조파를 고른다 (D019의 원인 재현)


def test_analyze_clip_signal_option():
    from ism.respiration.rr import analyze_clip
    fs, n, bpm = 10.0, 600, 20.0
    d = _asym_breathing(bpm, fs, n); v = np.diff(d, prepend=d[0]).astype(np.float32)
    m = {f"{k}_{a}": (v if a == "fy" else 0.05 * v) for k in ("torso", "body", "official") for a in ("fx", "fy")}
    m |= {"bg_fx": np.zeros(n, np.float32), "bg_fy": np.zeros(n, np.float32)}
    imp = np.arange(int(0.2 * 3 * fs), n, int(3 * fs))
    r = analyze_clip(m, imp, fs, n, bg=True)
    assert r["rate"]["mae_bpm"] < 1.0
    assert analyze_clip(m, imp, fs, n, signal="vel")["rate"]["mae_bpm"] > 10
