"""움직임 신호 → 호흡수 (Step 4, #13).

파이프라인: ROI 평균 flow (fx, fy) → 1D 신호(주성분) → [bg 빼기] → 대역통과 → 호흡수
- (A) FFT: 창마다 스펙트럼 피크 (`ism.metrics.windowed_rates`)
- (B) 피크 간격: 숨 = 신호 피크 → 창 안 피크 간격 평균 (`ism.metrics.windowed_rates_from_events`, GT와 같은 D012 식)
경보: 숨 사이 간격 > 4 s 구간 (`long_gap_alarm`), GT도 impulse로 같은 함수
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from ism.metrics import windowed_rates, windowed_rates_from_events


def _fill_nan(x) -> np.ndarray:
    """NaN(계산 못 한 프레임)을 선형 보간. 전부 NaN이면 0."""
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def principal_signal(fx, fy) -> np.ndarray:
    """(fx, fy) 2D 움직임 → 분산이 가장 큰 방향(첫 주성분)으로 투영한 1D 신호.

    아기가 누운 방향이 제각각이라 호흡 움직임 방향(가슴이 오르내리는 방향의 화면 투영)이 x일지 y일지 모른다 → PCA로 고름.
    부호는 임의라서 fy와 같은 방향(상관 ≥ 0)이 되게 고정한다 (재현성). 숨 시점 비교에서는 부호가 반대일 수 있음 → 한계
    """
    X = np.stack([_fill_nan(fx), _fill_nan(fy)], axis=1)
    X = X - X.mean(axis=0)
    if np.allclose(X, 0):
        return np.zeros(X.shape[0])
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    s = X @ vt[0]
    if np.dot(s, X[:, 1]) < 0 or (np.dot(s, X[:, 1]) == 0 and np.dot(s, X[:, 0]) < 0):
        s = -s
    return s


def to_displacement(v) -> np.ndarray:
    """프레임 간 flow(속도, px/frame) → 누적합(변위, px). D019.

    flow는 위치의 미분이라 주파수 f 성분의 진폭이 f배로 커진다 (미분 = 주파수 영역에서 j2πf 곱).
    숨 파형이 비대칭(빨리 들이쉬고 천천히 내쉼)이면 2차 고조파가 있고, 속도 신호에서는 그 고조파가 2배로 강조되어
    FFT가 호흡수의 2배를 고를 수 있다. 누적합으로 변위로 되돌리면 기본 주파수가 다시 우세해진다.
    누적합의 느린 표류(drift)는 뒤의 대역통과(0.25 Hz 하한)가 지운다.
    """
    v = _fill_nan(np.asarray(v, float))
    return np.cumsum(v - v.mean())


def subtract_reference(x, ref) -> tuple[np.ndarray, float]:
    """배경 보정: x − α·ref, α = ⟨x,ref⟩/⟨ref,ref⟩ (최소제곱). 화면 전체에 공통인 성분(2 s 주기 잡음 등)을 뺀다.

    ref가 0이면 그대로. α를 같이 반환 (α ≈ 0이면 배경과 무관, 크면 공통 성분이 많음)
    """
    x = np.asarray(x, float); r = np.asarray(ref, float)
    rr = float(np.dot(r - r.mean(), r - r.mean()))
    if rr <= 1e-12:
        return x.copy(), 0.0
    a = float(np.dot(x - x.mean(), r - r.mean()) / rr)
    return x - a * r, a


def bandpass(x, fs: float, band_hz=(0.25, 1.5), order: int = 2) -> np.ndarray:
    """Butterworth 대역통과, 영위상(sosfiltfilt). 대역 = 15~90 bpm (default.yaml respiration.band_hz)."""
    hi = min(band_hz[1], 0.45 * fs)
    sos = butter(order, [band_hz[0], hi], btype="band", fs=fs, output="sos")
    x = np.asarray(x, float)
    if x.size <= 3 * (2 * order + 1) * 2:
        return x - x.mean()
    return sosfiltfilt(sos, x)


def detect_breaths(x, fs: float, band_hz=(0.25, 1.5), prominence_k: float = 0.5) -> np.ndarray:
    """숨 = 대역통과 신호의 피크 (프레임 번호).

    - 최소 간격 = 1 / band 상한 (예: 1.5 Hz → 0.67 s): 한 숨에 피크가 두 번 잡히지 않게
    - prominence ≥ prominence_k · std(x): 작은 잡음 피크 제외. 0.5는 초기값 (Step 4 dev에서 고정, test로 바꾸지 않음)
    """
    x = np.asarray(x, float)
    if x.size < 3 or np.std(x) == 0:
        return np.array([], int)
    pk, _ = find_peaks(x, distance=max(1, int(fs / band_hz[1])), prominence=prominence_k * np.std(x))
    return pk


def estimate_rr(x_filtered, fs: float, method: str, win_s: float = 30.0, step_s: float = 1.0,
                band_hz=(0.25, 1.5), prominence_k: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(창 중심 s, 창별 bpm, 숨 피크 프레임). method = "fft" 또는 "peak". 창 위치는 두 방식·GT가 모두 같다."""
    peaks = detect_breaths(x_filtered, fs, band_hz, prominence_k)
    if method == "fft":
        c, r = windowed_rates(x_filtered, fs, win_s, step_s, band_hz)
    elif method == "peak":
        c, r = windowed_rates_from_events(peaks, fs, len(x_filtered), win_s, step_s)
    else:
        raise ValueError(method)
    return c, r, peaks


def long_gap_alarm(event_frames, n_frames: int, fs: float, thr_s: float = 4.0) -> np.ndarray:
    """긴 호흡 간격 경보 (프레임별 0/1). 연속한 두 숨 사이 간격이 thr_s를 넘으면, 앞 숨 + thr_s 시점부터 다음 숨까지 1.

    - "숨이 thr_s 동안 안 보이면 그때 울린다"는 실시간 규칙과 같다 (감지 지연 = thr_s)
    - 클립 처음·끝(앞뒤 숨이 없는 구간)은 판단하지 않음 (GT도 같은 규칙이라 공정)
    - 의료적 무호흡 판정이 아니라 "호흡 움직임 신호 약화 의심" 표시다
    """
    a = np.zeros(n_frames, np.uint8)
    ev = np.sort(np.asarray(event_frames, int))
    thr = thr_s * fs
    for p, q in zip(ev[:-1], ev[1:]):
        if q - p > thr:
            a[int(np.ceil(p + thr)):q] = 1
    return a


def analyze_clip(motion: dict, impulse_frames, fs: float, n: int, roi: str = "torso", bg: bool = False,
                 method: str = "fft", win_s: float = 30.0, step_s: float = 1.0, band_hz=(0.25, 1.5),
                 prominence_k: float = 0.5, alarm_gap_s: float = 4.0, event_tol_s: float = 2.0,
                 breath_tol_s: float = 0.5, signal: str = "disp") -> dict:
    """클립 하나: 움직임 캐시(motion.npz 내용) + GT impulse → 신호·호흡수·숨·경보와 지표. 실험 스크립트와 앱이 같이 쓴다.

    signal: "disp"(기본, flow 누적합 = 변위, D019) | "vel"(flow 그대로 = 속도, D019 이전 방식)
    """
    from ism.metrics import breath_matching, event_metrics, rate_errors
    conv = to_displacement if signal == "disp" else (lambda v: v)
    x = conv(principal_signal(motion[f"{roi}_fx"], motion[f"{roi}_fy"]))
    alpha = 0.0
    if bg:
        x, alpha = subtract_reference(x, conv(principal_signal(motion["bg_fx"], motion["bg_fy"])))
    xf = bandpass(x, fs, band_hz)
    cen, pred, peaks = estimate_rr(xf, fs, method, win_s, step_s, band_hz, prominence_k)
    _, gt = windowed_rates_from_events(impulse_frames, fs, n, win_s, step_s)
    a_pred = long_gap_alarm(peaks, n, fs, alarm_gap_s); a_gt = long_gap_alarm(impulse_frames, n, fs, alarm_gap_s)
    return {"pred": pred, "gt": gt, "centers": cen, "signal": xf, "peaks": peaks, "alpha": alpha,
            "alarm_pred": a_pred, "alarm_gt": a_gt, "rate": rate_errors(pred, gt),
            "bm": breath_matching(np.asarray(peaks) / fs, np.asarray(impulse_frames) / fs, breath_tol_s),
            "ev": event_metrics(a_pred, a_gt, fs, event_tol_s)}


def periodic_comb_ratio(x, fs: float, base_hz: float = 0.5, half_bw: float = 0.02, fmin: float = 0.1) -> float:
    """주기 잡음 지표: base_hz 배수(±half_bw) 주변 파워 / fmin 이상 전체 파워 (0~1).

    AIR-125의 2 s 주기 전역 스파이크(DATASET 한계)는 0.5·k Hz 빗살을 만든다. 호흡(0.3~0.7 Hz 근처 한 봉우리)은
    빗살 한 칸에만 걸리므로 값이 작고, 스파이크 열은 모든 배수에 에너지를 퍼뜨려 값이 크다. Hann 창 + 8배 zero-padding.
    """
    x = np.nan_to_num(np.asarray(x, float)); x = x - x.mean()
    if not x.any():
        return float("nan")
    n = 8 * x.size
    p = np.abs(np.fft.rfft(x * np.hanning(x.size), n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    m = f >= fmin
    k = np.round(f / base_hz)
    comb = m & (k >= 1) & (np.abs(f - k * base_hz) <= half_bw)
    return float(p[comb].sum() / p[m].sum())
