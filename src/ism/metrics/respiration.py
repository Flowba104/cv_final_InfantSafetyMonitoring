"""호흡 추정 성능 지표.

두 단계로 비교한다.
1) 호흡수(RR, breaths/min) 비교: 윈도우마다 예측 RR과 GT RR을 비교 (MAE, RMSE ...)
2) 파형 비교: 추출한 움직임 신호와 GT 호흡 파형의 모양 비교 (상관계수, SNR)

GT가 파형(waveform)으로 주어지면 `estimate_rate_fft`로 같은 윈도우 기준 RR 라벨을 만든 뒤 비교한다.
AIR-400 HDF5의 실제 key/단위는 Phase 2에서 확인 후 docs/DATASET.md에 기록할 것.
"""
from __future__ import annotations

import numpy as np

# 영유아 호흡수는 대략 20~60 bpm(0.33~1.0 Hz). 여유를 둔 기본 대역.
DEFAULT_BAND_HZ = (0.25, 1.5)


def _as_pair(pred, gt):
    pred = np.asarray(pred, dtype=float).ravel()
    gt = np.asarray(gt, dtype=float).ravel()
    if pred.shape != gt.shape:
        raise ValueError(f"pred/gt 길이 불일치: {pred.shape} vs {gt.shape}")
    return pred, gt


def rate_errors(pred_bpm, gt_bpm, tolerances=(1.0, 3.0, 5.0)) -> dict:
    """윈도우별 호흡수 오차 지표.

    pred에 NaN이 있으면 '추정 실패'로 보고 coverage에서 빠지고, 나머지 지표는 유효 윈도우만으로 계산한다.
    """
    pred, gt = _as_pair(pred_bpm, gt_bpm)
    gt_ok = ~np.isnan(gt)
    valid = gt_ok & ~np.isnan(pred)
    n_total = int(gt_ok.sum())
    out = {"n_windows": n_total, "n_valid": int(valid.sum()),
           "coverage": float(valid.sum() / n_total) if n_total else float("nan")}
    if valid.sum() == 0:
        return out
    p, g = pred[valid], gt[valid]
    err = p - g
    out.update({
        "mae_bpm": float(np.mean(np.abs(err))),
        "rmse_bpm": float(np.sqrt(np.mean(err ** 2))),
        "mape_pct": float(np.mean(np.abs(err) / np.where(g == 0, np.nan, np.abs(g))) * 100),
        "bias_bpm": float(np.mean(err)),
        "pearson_r": _pearson(p, g),
    })
    for t in tolerances:
        out[f"acc_within_{t:g}bpm"] = float(np.mean(np.abs(err) <= t))
    out.update({f"ba_{k}": v for k, v in bland_altman(p, g).items()})
    return out


def bland_altman(pred, gt) -> dict:
    """Bland-Altman: 평균 차이(bias)와 95% 일치 한계(LoA = bias ± 1.96·SD)."""
    pred, gt = _as_pair(pred, gt)
    d = pred - gt
    bias = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if d.size > 1 else 0.0
    return {"bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd}


def _pearson(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def estimate_rate_fft(signal, fs: float, band_hz=DEFAULT_BAND_HZ, pad_factor: int = 8) -> float:
    """신호 하나의 주 주파수(FFT 피크)를 bpm으로 반환. 대역 안에 성분이 없으면 NaN.

    GT 파형을 윈도우 RR 라벨로 바꿀 때, 그리고 베이스라인 추정기에서 공통으로 쓸 수 있다.
    """
    x = np.asarray(signal, float)
    x = x - np.mean(x)
    if x.size < 4 or np.allclose(x, 0):
        return float("nan")
    n = int(2 ** np.ceil(np.log2(x.size * pad_factor)))  # zero-padding으로 주파수 해상도 보간
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size), n=n)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    m = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not m.any():
        return float("nan")
    return float(freqs[m][np.argmax(spec[m])] * 60.0)


def windowed_rates(signal, fs: float, win_s: float = 30.0, step_s: float = 1.0,
                   band_hz=DEFAULT_BAND_HZ) -> tuple[np.ndarray, np.ndarray]:
    """슬라이딩 윈도우별 RR. (윈도우 중심 시각[s], bpm) 반환."""
    x = np.asarray(signal, float)
    win, step = int(round(win_s * fs)), max(1, int(round(step_s * fs)))
    if x.size < win:
        return np.array([]), np.array([])
    starts = np.arange(0, x.size - win + 1, step)
    rates = np.array([estimate_rate_fft(x[s:s + win], fs, band_hz) for s in starts])
    centers = (starts + win / 2) / fs
    return centers, rates


def waveform_correlation(pred_sig, gt_sig, fs: float, max_lag_s: float = 2.0) -> dict:
    """두 파형의 정규화 상호상관 최대값과 그때의 지연(초).

    움직임 신호는 부호(들숨/날숨 방향)가 뒤집힐 수 있어 |r| 최대를 기준으로 하고 부호를 따로 보고한다.
    양수 lag는 pred가 gt보다 늦다는 뜻.
    """
    a, b = _as_pair(pred_sig, gt_sig)
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    max_lag = int(round(max_lag_s * fs))
    best_r, best_lag = 0.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x, y = a[lag:], b[:a.size - lag]
        else:
            x, y = a[:lag], b[-lag:]
        if x.size < 2:
            continue
        r = float(np.mean(x * y))
        if abs(r) > abs(best_r):
            best_r, best_lag = r, lag
    return {"max_abs_r": abs(best_r), "sign": int(np.sign(best_r)) if best_r else 0,
            "lag_s": best_lag / fs, "r_at_zero_lag": float(np.mean(a * b))}


def spectral_snr_db(signal, fs: float, band_hz=DEFAULT_BAND_HZ,
                    ref_rate_bpm: float | None = None, half_width_hz: float = 0.05) -> float:
    """호흡 대역 SNR(dB). rPPG 문헌식: (기본 주파수 ± w, 2배 고조파 ± w)의 파워 / 대역 내 나머지 파워.

    ref_rate_bpm(GT RR)을 주면 그 주파수 기준, 안 주면 신호 자체의 피크 기준.
    """
    x = np.asarray(signal, float)
    x = x - x.mean()
    n = int(2 ** np.ceil(np.log2(max(x.size, 4) * 8)))
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size), n=n)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not band.any():
        return float("nan")
    f0 = ref_rate_bpm / 60.0 if ref_rate_bpm else freqs[band][np.argmax(spec[band])]
    sig_mask = (np.abs(freqs - f0) <= half_width_hz) | (np.abs(freqs - 2 * f0) <= half_width_hz)
    p_sig = spec[sig_mask & band].sum() + spec[sig_mask & ~band & (freqs > 0)].sum()
    p_noise = spec[band & ~sig_mask].sum()
    if p_noise <= 0:
        return float("inf")
    return float(10 * np.log10(p_sig / p_noise))
