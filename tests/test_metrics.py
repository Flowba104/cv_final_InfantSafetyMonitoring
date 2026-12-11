"""지표 함수 검증: 손으로 계산 가능한 작은 예제로 정답을 확인한다."""
import math

import numpy as np
import pytest

from ism.metrics import (average_precision, bland_altman, breath_matching, count_errors, estimate_rate_fft,
                         event_cases, event_metrics, frame_metrics, iou, keypoint_metrics, map_coco,
                         precision_recall_f1, rate_errors, save_metrics, spectral_snr_db,
                         summarize_latency, to_segments, tracking_metrics, waveform_correlation,
                         windowed_rates, windowed_rates_from_events)


# ---------------- respiration ----------------
def test_windowed_rates_from_events_d012():
    fs = 10.0
    # 창 10 s(100프레임), step 5 s. 이벤트: 0~50 프레임은 2 s 간격(30 bpm), 이후 4 s 간격(15 bpm)
    ev = [0, 20, 40, 60, 100, 140, 180]
    c, r = windowed_rates_from_events(ev, fs, n_samples=200, win_s=10, step_s=5)
    assert c.tolist() == pytest.approx([5.0, 10.0, 15.0])            # 시작 0, 50, 100프레임
    # 창[0,100): 0,20,40,60 → 60·10·3/60 = 30 bpm
    # 창[50,150): 60,100,140 → 60·10·2/80 = 15 bpm
    # 창[100,200): 100,140,180 → 15 bpm
    assert r.tolist() == pytest.approx([30.0, 15.0, 15.0])
    # 이벤트 1개뿐인 창 → NaN, 끝 경계(start+win)는 포함하지 않음
    c, r = windowed_rates_from_events([5, 100], fs, n_samples=200, win_s=10, step_s=10)
    assert np.isnan(r).all()
    # 개수 방식이면 2 bpm 단위로만 나오지만, 간격 방식은 연속값: 2.1 s 간격 → 28.571 bpm
    c, r = windowed_rates_from_events(np.arange(0, 300, 21), fs, n_samples=300, win_s=30, step_s=1)
    assert r[0] == pytest.approx(60 / 2.1)


def test_breath_matching():
    gt = [1.0, 2.0, 3.0, 4.0]
    pred = [1.1, 2.4, 2.6, 5.0]   # 1.1↔1.0, 2.4↔2.0(0.4) vs 2.6↔3.0(0.4) 둘 다 tol 안, 5.0은 4.0과 1.0 차이 → FP
    m = breath_matching(pred, gt, tol_s=0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (3, 1, 1)
    assert m["precision"] == pytest.approx(0.75) and m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.75)
    assert m["mean_abs_dt_s"] == pytest.approx((0.1 + 0.4 + 0.4) / 3)
    # 하나의 예측은 GT 하나에만 매칭된다
    m = breath_matching([2.0], [1.8, 2.1], tol_s=0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 0, 1) and m["mean_dt_s"] == pytest.approx(-0.1)
    # 예측이 없으면 recall 0, precision NaN
    m = breath_matching([], gt)
    assert m["recall"] == 0 and math.isnan(m["precision"]) and m["f1"] == 0


def test_rate_errors_basic():
    m = rate_errors([30, 42, np.nan, 50], [32, 40, 35, 50])
    assert m["n_windows"] == 4 and m["n_valid"] == 3
    assert m["coverage"] == pytest.approx(0.75)
    assert m["mae_bpm"] == pytest.approx(4 / 3)
    assert m["rmse_bpm"] == pytest.approx(math.sqrt(8 / 3))
    assert m["bias_bpm"] == pytest.approx(0.0)
    assert m["acc_within_1bpm"] == pytest.approx(1 / 3)
    assert m["acc_within_3bpm"] == pytest.approx(1.0)


def test_bland_altman():
    ba = bland_altman([2, 4, 6], [1, 2, 3])  # 차이 1,2,3
    assert ba["bias"] == pytest.approx(2.0)
    assert ba["sd"] == pytest.approx(1.0)
    assert ba["loa_high"] == pytest.approx(3.96)


@pytest.mark.parametrize("bpm", [24, 36, 48, 60])
def test_estimate_rate_fft_recovers_sine(bpm):
    fs = 30.0
    t = np.arange(0, 30, 1 / fs)
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * bpm / 60 * t) + 0.3 * rng.standard_normal(t.size)
    assert estimate_rate_fft(x, fs) == pytest.approx(bpm, abs=1.0)


def test_windowed_rates_shapes():
    fs = 10.0
    t = np.arange(0, 60, 1 / fs)
    c, r = windowed_rates(np.sin(2 * np.pi * 0.5 * t), fs, win_s=20, step_s=5)
    assert len(c) == len(r) == 9
    assert np.allclose(r, 30, atol=1.0)


def test_waveform_correlation_finds_lag_and_sign():
    fs = 20.0
    t = np.arange(0, 20, 1 / fs)
    gt = np.sin(2 * np.pi * 0.6 * t)
    pred = -np.roll(gt, 6)  # 0.3초 늦고 부호 반전
    m = waveform_correlation(pred, gt, fs, max_lag_s=0.5)
    assert m["max_abs_r"] > 0.95
    assert m["sign"] == -1
    assert m["lag_s"] == pytest.approx(0.3, abs=0.05)


def test_snr_clean_beats_noisy():
    fs = 30.0
    t = np.arange(0, 30, 1 / fs)
    rng = np.random.default_rng(1)
    clean = np.sin(2 * np.pi * 0.6 * t)
    noisy = clean + 2.0 * rng.standard_normal(t.size)
    assert spectral_snr_db(clean, fs, ref_rate_bpm=36) > spectral_snr_db(noisy, fs, ref_rate_bpm=36)


# ---------------- detection ----------------
def test_iou_known_values():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_prf_and_ap():
    gts = [np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [20, 20, 30, 30]])]
    preds = [
        (np.array([[0, 0, 10, 10], [50, 50, 60, 60]]), np.array([0.9, 0.3])),  # TP, FP
        (np.array([[1, 1, 10, 10]]), np.array([0.8])),                          # TP, 하나 놓침
    ]
    m = precision_recall_f1(gts, preds, iou_thr=0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    # score 순 0.9(TP),0.8(TP),0.3(FP), GT 3개 → recall 1/3,2/3 에서 precision 1 → AP = 2/3
    assert average_precision(gts, preds, 0.5)["ap"] == pytest.approx(2 / 3)
    m2 = map_coco(gts, preds)
    assert 0 <= m2["map_50_95"] <= m2["ap50"] + 1e-9


def test_count_errors():
    m = count_errors([3, 2, 4], [3, 3, 3])
    assert m["count_mae"] == pytest.approx(2 / 3)
    assert m["undercount_ratio"] == pytest.approx(1 / 3)


# ---------------- tracking ----------------
def test_tracking_metrics():
    gt = [[0, 0, 10, 10]] * 4 + [None]
    pred = [[0, 0, 10, 10], [2, 0, 12, 10], None, [0, 0, 10, 10], [0, 0, 1, 1]]
    m = tracking_metrics(pred, gt)
    assert m["n_frames"] == 4
    assert m["lost_frame_ratio"] == pytest.approx(0.25)
    assert m["failure_count"] == 1
    assert m["mean_center_error_px"] == pytest.approx(2 / 3)


# ---------------- pose ----------------
def test_keypoint_metrics():
    gt = np.array([[[0, 0], [10, 0], [10, 10]]], float)
    pred = gt + np.array([[[0, 0], [1, 0], [5, 0]]])
    vis = np.array([[True, True, False]])
    m = keypoint_metrics(pred, gt, visible=vis, ref_length=[10.0], alphas=(0.05, 0.1))
    assert m["n_eval_joints"] == 2
    assert m["mpjpe_px"] == pytest.approx(0.5)
    assert m["pck@0.05"] == pytest.approx(0.5)
    assert m["pck@0.1"] == pytest.approx(1.0)


# ---------------- events ----------------
def test_segments():
    assert to_segments([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]


def test_frame_and_event_metrics():
    fps = 1.0
    gt = np.zeros(3600, int); gt[100:200] = 1; gt[1000:1100] = 1
    pred = np.zeros(3600, int); pred[110:200] = 1; pred[2000:2010] = 1  # 1개 감지(10초 지연), 1개 놓침, 오경보 1
    f = frame_metrics(pred, gt)
    assert f["tp"] == 90 and f["fp"] == 10
    e = event_metrics(pred, gt, fps)
    assert e["detected_events"] == 1 and e["missed_events"] == 1
    assert e["false_alarms"] == 1
    assert e["false_alarms_per_hour"] == pytest.approx(1.0)
    assert e["mean_latency_s"] == pytest.approx(10.0)
    assert e["event_precision"] == pytest.approx(0.5)
    cases = event_cases(pred, gt, fps)                        # 같은 규칙으로 하나씩
    assert [(c["kind"], c["start"]) for c in cases] == [("detected", 100), ("missed", 1000), ("false_alarm", 2000)]
    assert cases[0]["latency_s"] == pytest.approx(10.0)


# ---------------- runtime / report ----------------
def test_latency_summary():
    s = summarize_latency([10, 10, 10, 10], input_fps=30)
    assert s["throughput_fps"] == pytest.approx(100)
    assert s["realtime_factor"] == pytest.approx(100 / 30)


def test_save_metrics(tmp_path):
    save_metrics("exp_a", {"mae_bpm": 1.5, "curve": np.arange(3), "x": float("nan")}, {"win": 30}, tmp_path)
    save_metrics("exp_b", {"mae_bpm": 2.0, "rmse_bpm": 3.0}, None, tmp_path)
    rows = (tmp_path / "summary.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3 and "rmse_bpm" in rows[0]
