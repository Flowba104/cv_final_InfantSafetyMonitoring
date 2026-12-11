"""Infant Safety Monitoring 데모 앱 (Step 4~5, #13 #18 #21). 학술·기술 검증용 프로토타입이며 의료기기가 아니다.

    streamlit run app/streamlit_app.py
    (다른 설정 파일: 환경변수 ISM_LOCAL_CONFIG=<local.yaml 경로>)

사이드바 메뉴로 화면 하나만 실행한다 (#26). 신호는 캐시만 읽는다 (계산은 미리 해 둠). 화면 문구는 영어, 긴 설명은 한국어:
- Live Monitor: 시간 슬라이더(또는 재생)로 "지금 이 순간" 상태: 호흡수, 마지막 숨 이후 시간, 경보(숨 간격 > 4 s)
- Video: 클립 재생/프레임 이동, ROI 박스(몸 파랑·얼굴 노랑·torso 초록·배경 회색), torso flow(HSV 색/화살표), 얼굴 블러,
         아래에 호흡 신호 + 현재 위치 + GT impulse + 예측/GT 호흡수 (#18, 로컬 표시 전용, 480x270로 축소)
- Analysis: 클립 전체 ROI 위치·움직임 신호·숨·호흡수 vs GT·경보, ROI/bg/방식/창을 바꿔 가며 비교
- Experiments: exp001 ROI 검출, exp002~005 비교표, S05 test 결과, 신호 그래프(sig_*)
- Alert Cases: 숨 간격 > 4 s 사건 전체(맞게 울림/놓침/헛경보, `event_cases`) → 사례 선택 → 앞뒤 5 s 구간 재생 (#21)
입력: <cache>/roi/*.json (exp001), <cache>/motion/*.npz (scripts/extract_motion.py), AIR-125 HDF5 GT,
     outputs/metrics/{step3_roi_stats,step4_rr_results,step4_test_S05}.json
영상 프레임은 로컬 화면에만 표시 (저장·업로드 안 함, AGENTS.md §6). 경보는 의료적 판정이 아니라 "숨 간격이 길다"는 표시다.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ism.config import ROOT, load_config
from ism.io.air import load_gt
from ism.metrics import event_cases, to_segments
from ism.respiration.rr import analyze_clip
from ism.viz.overlay import (blur_box, draw_boxes, draw_flow_arrows, flow_in_box, flow_to_hsv_rgb, paste_patch,
                             scale_box)

st.set_page_config(page_title="Infant Safety Monitoring", layout="wide")
cfg = load_config(os.environ.get("ISM_LOCAL_CONFIG"))
CACHE = Path(cfg["paths"]["cache"]); VIDEO_ROOT = Path(cfg["paths"]["air125"]) / "AIR_125"
METRICS = Path(os.environ.get("ISM_METRICS_DIR", ROOT / "outputs/metrics")); FIGS = ROOT / "outputs/figures"
ROI_KINDS = ["torso", "official", "body"]
DEFAULT = {"roi": "torso", "bg": False, "method": "fft", "win_s": 30.0}
ALARM_GAP_S, EVENT_TOL_S, CONTEXT_S = 4.0, 2.0, 5.0
STATUS = {"alert": "Long Breath Interval Alert", "normal": "Breathing Normal", "unreliable": "Signal Unreliable"}
ALARM_HELP = "Long Breath Interval Alert: 숨 간격이 4 s를 넘으면 (마지막 숨 + 4 s부터 다음 숨까지) 켜짐. 의료적 판정이 아님"
RESULT = {"detected": "Detected", "missed": "Missed", "false_alarm": "False Alarm"}
NO_CACHE = "No motion cache. `python experiments/exp001_roi_detection.py` → `python scripts/extract_motion.py`"


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def clip_list() -> list[str]:
    return [p.stem for p in sorted((CACHE / "motion").glob("air125_*.npz"))]


@st.cache_data
def load(stem: str):
    _, s, c = stem.split("_")
    roi = json.loads((CACHE / "roi" / f"{stem}.json").read_text(encoding="utf-8"))
    m = dict(np.load(CACHE / "motion" / f"{stem}.npz"))
    imp, _, _ = load_gt(VIDEO_ROOT / s / f"{c}.hdf5")
    return roi, m, np.flatnonzero(imp)


def chosen_config() -> dict:
    """dev(S01~S04) 실험에서 고른 설정. 실험 전이면 기본값."""
    r = read_json(METRICS / "step4_rr_results.json")
    return {**DEFAULT, **(r or {}).get("chosen", {})}


def cfg_text(cc: dict) -> str:
    return f"ROI {cc['roi']} · bg {'on' if cc['bg'] else 'off'} · {cc['method'].upper()} · window {cc['win_s']:g} s"


def label(stem: str) -> str:
    _, s, c = stem.split("_")
    return f"{s}/{c}" + ("  (test)" if s == "S05" else "")


def fmt(x, spec=".2f", na="–"):
    return na if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, spec)


def rr_text(pr: float, gt: float) -> str:
    """호흡수 표시 형식 통일: RR 24.1 bpm (GT 23.8)"""
    return f"RR {fmt(pr, '.1f')} bpm (GT {fmt(gt, '.1f')})"


def status_of(alarm: bool, rr: float) -> str:
    """예측 호흡수가 없으면(창이 아직 안 참·신호 없음) 측정 불가, 아니면 경보/정상."""
    if rr is None or not np.isfinite(rr):
        return "unreliable"
    return "alert" if alarm else "normal"


def show_status(kind: str):
    {"alert": st.error, "normal": st.success, "unreliable": st.warning}[kind](
        ("⚠ " if kind == "alert" else "") + STATUS[kind])


def frame_with_rois(stem: str, roi: dict, i: int):
    import cv2
    _, s, c = stem.split("_")
    cap = cv2.VideoCapture(str(VIDEO_ROOT / s / f"{c}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read(); cap.release()
    if not ok:
        return None
    col = {"body": (80, 200, 80), "face": (60, 60, 230), "torso": (230, 140, 40), "official": (40, 200, 230)}
    for k, cc in col.items():
        b = roi[k][i]
        if b and not np.isnan(np.array(b, float)).any():
            cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), cc, 5)
    b = roi["bg"]; cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 4)
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- 프레임 재생기 (Video, Alert Cases 공용)
DISP_W = 480                                  # 표시 폭 (원본 1920 → ×0.25, flow 캐시와 같은 배율)
FLOW_MODES = ["Off", "HSV", "Arrows"]


def rate_at(r: dict, t_now: float) -> tuple[float, float]:
    """t_now에 중심이 가장 가까운 창의 (예측, GT) 호흡수. 호흡수 그래프의 같은 점."""
    c = np.asarray(r["centers"])
    if c.size == 0:
        return float("nan"), float("nan")
    k = int(np.argmin(np.abs(c - t_now)))
    return float(r["pred"][k]), float(r["gt"][k])


def compose_frame(fr_bgr, prev_gray, i: int, roi: dict, s: float, blur: bool, flow_mode: str, max_mag: float,
                  boxes=("body", "face", "torso", "bg")):
    """원본 BGR 프레임 → 480 폭 RGB + (블러) + (torso flow) + 박스. (이미지, 이번 gray, torso flow 중앙 크기)"""
    import cv2
    dh = int(round(fr_bgr.shape[0] * s))
    small = cv2.resize(fr_bgr, (DISP_W, dh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    bx = {"face": scale_box(roi["face"][i], s), "torso": scale_box(roi["torso"][i], s),
          "body": scale_box(roi["body"][i], s), "bg": scale_box(roi["bg"], s)}
    if blur:
        img = blur_box(img, bx["face"])
    med = float("nan")
    if flow_mode != "Off" and prev_gray is not None:
        fl = flow_in_box(prev_gray, gray, bx["torso"])
        if fl is not None:
            med = float(np.median(np.hypot(fl[..., 0], fl[..., 1])))
            if flow_mode == "HSV":
                img = paste_patch(img, flow_to_hsv_rgb(fl, max_mag), bx["torso"], 0.65)
            else:
                img, _ = draw_flow_arrows(img, fl, bx["torso"], step=8, gain=8 / max_mag)
    img = draw_boxes(img, {k: v for k, v in bx.items() if k in boxes})
    return img, gray, med


def frame_player(prefix: str, stem: str, roi: dict, fs: float, n: int, lo: int, hi: int, i0: int, slider_key: str,
                 blur: bool, chart_fn, info_fn, flow_mode: str = "Off", max_mag: float = 0.05,
                 boxes=("body", "face", "torso", "bg")):
    """[lo, hi] 프레임 구간 재생기. 원본 mp4를 순서대로 읽어 480 폭으로 합성해 표시만 한다 (새 영상 파일을 만들지 않음).
    chart_fn(i) → altair 차트, info_fn(i, flow 중앙 크기) → 숫자 줄. 슬라이더 key가 바뀌면 위치가 i0로 초기화된다."""
    import cv2
    s = DISP_W / float(roi.get("frame_shape", [1080, 1920])[1])
    hi = max(hi, lo + 1)
    p0, p1 = st.columns([1, 3])
    play = p0.checkbox("▶ Play", value=False, key=f"{prefix}_play", help="재생은 슬라이더 위치부터 구간 끝까지. 끄면 멈춤")
    stride = p0.radio("Step", [1, 2, 3], index=0, key=f"{prefix}_stride", horizontal=True,
                      format_func=lambda k: f"{k} frame" + ("s" if k > 1 else ""))
    i_sel = p1.slider("Frame", lo, hi, min(max(i0, lo), hi), 1, key=slider_key)
    img_box, info_box, chart_box = st.empty(), st.empty(), st.empty()
    path = VIDEO_ROOT / stem.split("_")[1] / f"{stem.split('_')[2]}.mp4"

    def gray_of(fr):
        return cv2.cvtColor(cv2.resize(fr, (DISP_W, int(round(fr.shape[0] * s))), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)

    def show(i: int, img, med, chart=True):
        img_box.image(img, caption=f"{label(stem)} · frame {i}/{n - 1} · {i / fs:.1f} s", width=DISP_W)
        with info_box.container():
            info_fn(i, med)
        if chart:
            chart_box.altair_chart(chart_fn(i), width="stretch")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        st.error(f"Cannot open video: {path.name}")
        return
    start = max(0, i_sel - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, fr = cap.read(); prev_gray = None
    if ok and start < i_sel:
        prev_gray = gray_of(fr); ok, fr = cap.read()
    if ok:
        img, prev_gray, med = compose_frame(fr, prev_gray, i_sel, roi, s, blur, flow_mode, max_mag, boxes)
        show(i_sel, img, med)
    if play and ok:
        i = i_sel; end = min(hi, n - 1)
        while True:
            t0 = time.perf_counter()
            for k in range(stride):                      # 건너뛴 프레임도 읽어야 flow가 직전 프레임 기준이 됨
                ok, fr = cap.read(); i += 1
                if not ok or i > end:
                    break
                if k < stride - 1:                       # 표시 안 할 프레임은 gray만
                    prev_gray = gray_of(fr)
                else:
                    img, prev_gray, med = compose_frame(fr, prev_gray, i, roi, s, blur, flow_mode, max_mag, boxes)
            if not ok or i > end:
                break
            show(i, img, med, chart=(i % max(1, int(fs)) < stride))   # 그래프는 약 1 s마다 갱신
            time.sleep(max(0.0, stride / fs - (time.perf_counter() - t0)))
        st.caption("End of segment. 슬라이더로 위치를 바꾸거나 재생을 다시 켜세요.")
    cap.release()


def signal_chart(r: dict, impulse, fs: float, i: int, lo: int | None = None, hi: int | None = None, bands: bool = False):
    """호흡 신호 + GT 숨(주황 마름모) + 예측 피크(검은 점) + 현재 위치(빨간 선).
    bands=True면 경보 ON(빨간 띠)·GT 숨 간격 > 4 s(주황 띠)도 그린다. lo/hi: 보여줄 프레임 구간."""
    import altair as alt
    n = len(r["signal"]); lo = 0 if lo is None else max(0, lo); hi = n - 1 if hi is None else min(n - 1, hi)
    t0, t1 = lo / fs, hi / fs
    x = alt.X("t:Q", title="time (s)", scale=alt.Scale(domain=[t0, t1], nice=False))
    idx = np.arange(lo, hi + 1)
    line = alt.Chart(pd.DataFrame({"t": idx / fs, "signal": r["signal"][lo:hi + 1]})).mark_line(
        color="#257de0", strokeWidth=1.5).encode(x=x, y=alt.Y("signal:Q", title="respiration signal (band-passed)"))
    pk = np.asarray(r["peaks"], int); pk = pk[(pk >= lo) & (pk <= hi)]
    imp = np.asarray(impulse, int); imp = imp[(imp >= lo) & (imp <= hi)]
    both = np.r_[imp, pk].astype(int)
    pts = pd.DataFrame({"t": both / fs, "signal": r["signal"][both],
                        "marker": ["GT breath"] * len(imp) + ["Detected peak"] * len(pk)})
    names = ["GT breath", "Detected peak"]
    mk = alt.Chart(pts).mark_point(filled=True, size=60).encode(
        x=x, y="signal:Q", tooltip=["marker", alt.Tooltip("t:Q", format=".1f")],
        color=alt.Color("marker:N", scale=alt.Scale(domain=names, range=["#f47230", "#191919"]),
                        legend=alt.Legend(title=None, orient="top")),
        shape=alt.Shape("marker:N", scale=alt.Scale(domain=names, range=["diamond", "circle"]), legend=None))
    now = alt.Chart(pd.DataFrame({"t": [i / fs]})).mark_rule(color="#d62728", strokeWidth=2).encode(x=x)
    layers = [line, mk, now]
    if bands:
        rows = [{"t": max(a / fs, t0), "t2": min(b / fs, t1), "band": name}
                for key, name in (("alarm_gt", "GT gap > 4 s"), ("alarm_pred", "Alert ON"))
                for a, b in to_segments(r[key]) if b > lo and a <= hi]
        rect = alt.Chart(pd.DataFrame(rows, columns=["t", "t2", "band"])).mark_rect(opacity=0.22).encode(
            x=x, x2="t2:Q", color=alt.Color("band:N", scale=alt.Scale(domain=["Alert ON", "GT gap > 4 s"],
                                                                     range=["#d62728", "#f4a261"]),
                                            legend=alt.Legend(title=None, orient="top")))
        layers = [rect] + layers
    return alt.layer(*layers).resolve_scale(color="independent").properties(height=220)


# ---------------------------------------------------------------- 공통 머리말
st.title("Infant Safety Monitoring")
st.caption("Vision-based Sleep Respiration Monitoring")
stems = clip_list()
PAGES = ["Demo Reel", "How It Works", "Live Monitor", "Alert Cases", "Experiment Cases", "Experiments", "Analysis", "Video"]
page = st.sidebar.radio("Menu", PAGES, key="page")       # 선택한 화면만 실행 (자동 재생이 다른 화면에서 돌지 않게)

# ---------------------------------------------------------------- Live Monitor
if page == "Live Monitor":
    if not stems:
        st.warning(NO_CACHE)
    else:
        cc = chosen_config()
        st.caption(f"Config (dev S01~S04에서 고른 값): {cfg_text(cc)}")
        stem = st.selectbox("Clip", stems, format_func=label, key="mon_clip")
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"])
        dur = (n - 1) / fs
        play = st.checkbox("▶ Play (1 s step, 0.25 s interval)", value=False, key="mon_play")
        t_sel = st.slider("Time (s)", 0.0, float(dur), float(min(dur, 30.0)), 1.0, key="mon_t")
        box = st.empty()

        def render(t_now: float):
            i = min(int(round(t_now * fs)), n - 1)
            past = r["peaks"][r["peaks"] <= i]
            since = (i - past[-1]) / fs if past.size else float("nan")
            k = np.searchsorted(r["centers"], t_now, side="right") - 1
            rr_now = r["pred"][k] if k >= 0 else float("nan")
            gt_now = r["gt"][k] if k >= 0 else float("nan")
            kind = status_of(bool(r["alarm_pred"][i]), rr_now)
            with box.container():
                a, b, c = st.columns(3)
                a.metric("Respiration", rr_text(rr_now, gt_now),
                         help=f"최근 {cc['win_s']:g} s 창. 창이 차기 전에는 Signal Unreliable")
                b.metric("Since last breath", f"{fmt(since, '.1f')} s")
                c.metric("Status", STATUS[kind], help=ALARM_HELP)
                show_status(kind)
                if r["alarm_gt"][i]:
                    st.caption("GT: this moment is inside a breath gap > 4 s")
                lo = max(0, i - int(30 * fs))
                idx = np.arange(lo, i + 1)
                st.line_chart(pd.DataFrame({"Motion signal (last 30 s)": r["signal"][lo:i + 1],
                                            "Detected breath": np.where(np.isin(idx, r["peaks"]), r["signal"][lo:i + 1],
                                                                        np.nan)},
                                           index=idx / fs), height=220)
                st.caption("이 그래프는 최근 30초 동안의 가슴 움직임 신호와 검출한 숨(점)을 보여줍니다.")

        if play:
            for t_now in np.arange(t_sel, dur + 1e-9, 1.0):
                render(float(t_now)); time.sleep(0.25)
        else:
            render(t_sel)

        if st.checkbox("Show ROIs on frame (local only)", value=False, key="mon_frame"):
            img = frame_with_rois(stem, roi, min(int(round(t_sel * fs)), n - 1))
            if img is not None:
                st.image(img, caption="local display only", width="stretch")

# ---------------------------------------------------------------- Video (#18)
if page == "Video":
    if not stems:
        st.warning(NO_CACHE)
    else:
        cc = chosen_config()
        st.caption("로컬 화면 전용 (저장·업로드 안 함). 박스: 몸 파랑 · 얼굴 노랑 · torso 초록 · 배경 회색. "
                   f"Config: {cfg_text(cc)}")
        v0, v1, v2, v3 = st.columns([2, 1, 1, 1])
        stem = v0.selectbox("Clip", stems, format_func=label, key="vid_clip")
        blur = v1.checkbox("Face blur", value=True, key="vid_blur")
        flow_mode = v2.radio("Torso flow", FLOW_MODES, index=1, key="vid_flow",
                             help="HSV: 방향 = 색상, 크기 = 밝기. Arrows: 8 px 격자, 길이는 확대해서 그림")
        max_mag = v3.select_slider("Flow max (px/frame)", [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], value=0.05, key="vid_mag",
                                   help="이 크기 이상이면 최대 밝기·화살표 8 px. 480x270에서 torso 호흡 움직임은 프레임당 "
                                        "중앙 0.01 px 안팎 (S01/001: 중앙 0.007, p95 0.025)")
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"])
        if blur and np.isnan(np.array(roi["face"], float)).all():
            st.warning("이 클립은 얼굴이 한 번도 검출되지 않아 블러를 적용할 수 없습니다. 발표에는 다른 클립을 쓰세요.")

        def vid_info(i, med, r=r, fs=fs):
            pr, gt = rate_at(r, i / fs)
            a, b, c = st.columns(3)
            a.metric("Respiration", rr_text(pr, gt), help=f"이 시각 중심 {cc['win_s']:g} s 창")
            b.metric("Torso flow (median)", f"{fmt(med, '.3f')} px/f")
            c.metric("Status", STATUS[status_of(bool(r["alarm_pred"][i]), pr)], help=ALARM_HELP)

        frame_player("vid", stem, roi, fs, n, 0, n - 1, n // 2, "vid_i", blur,
                     lambda i, r=r, imp=impulse, fs=fs: signal_chart(r, imp, fs, i), vid_info, flow_mode, max_mag)
        st.caption("이 그래프는 클립 전체의 가슴 움직임 신호, 실제 숨(주황 마름모), 검출한 숨(검은 점), "
                   "지금 보는 프레임 위치(빨간 선)를 보여줍니다.")

# ---------------------------------------------------------------- Analysis
if page == "Analysis":
    if stems:
        cc = chosen_config()
        c0, c1, c2, c3, c4 = st.columns([2, 1, 1, 1, 1])
        stem = c0.selectbox("Clip", stems, format_func=label, key="ana_clip")
        roi_kind = c1.radio("ROI", ROI_KINDS, index=ROI_KINDS.index(cc["roi"]), key="ana_roi",
                            help="torso = 우리 규칙(D017), official = AIR-400 공식(D016), body = 몸 box 전체")
        bg = c2.checkbox("BG correction", value=bool(cc["bg"]), key="ana_bg",
                         help="배경 ROI 움직임을 최소제곱으로 빼기 (2 s 주기 잡음 제거용)")
        method = c3.radio("Method", ["fft", "peak"], index=["fft", "peak"].index(cc["method"]), key="ana_method")
        win_s = c4.select_slider("Window (s)", [10.0, 20.0, 30.0], value=float(cc["win_s"]), key="ana_win")
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, impulse, fs, n, roi_kind, bg, method, win_s)

        a, b, c, d, e = st.columns(5)
        a.metric("Video", f"{roi['modality']} · {fs:g} fps · {n / fs:.0f} s")
        b.metric("MAE (bpm)", fmt(r["rate"].get("mae_bpm")))
        c.metric("Acc@3", fmt(r["rate"].get("acc_within_3bpm"), ".0%"))
        d.metric("Breath F1", fmt(r["bm"]["f1"]))
        e.metric("Alerts (det/GT · false)",
                 f"{r['ev']['detected_events']}/{r['ev']['n_gt_events']} · {r['ev']['false_alarms']}")

        st.subheader("ROI position (1920x1080, median)")
        med = {}
        for k in ("body", "face", "torso", "official"):
            arr = np.array(roi[k], float)
            med[k] = np.nanmedian(arr, axis=0) if not np.isnan(arr).all() else [np.nan] * 4
        med["bg"] = roi["bg"]
        st.dataframe(pd.DataFrame(med, index=["x1", "y1", "x2", "y2"]).T.round(0), width="stretch")
        tb = np.array(roi[roi_kind], float); cen = (tb[:, :2] + tb[:, 2:]) / 2
        st.line_chart(pd.DataFrame({"center x (px)": cen[:, 0], "center y (px)": cen[:, 1]}, index=np.arange(n) / fs),
                      height=160)
        st.caption("이 그래프는 ROI 상자 중심 좌표가 시간에 따라 얼마나 흔들리는지 보여줍니다 (평평할수록 ROI가 안정적).")
        det = roi["dets"]; rules = roi["torso_rule"]
        st.caption(f"Detections {len(det)} · body {np.mean([d_['body'] is not None for d_ in det]):.0%} · "
                   f"face {np.mean([d_['face'] is not None for d_ in det]):.0%} · "
                   f"torso rule (mode) {max(set(rules), key=rules.count)} · bg_ok {roi['bg_ok']}")

        st.subheader("Motion signal and breaths")
        t = np.arange(n) / fs; idx = np.arange(n)
        st.line_chart(pd.DataFrame({"band-passed motion": r["signal"],
                                    "Detected breath": np.where(np.isin(idx, r["peaks"]), r["signal"], np.nan),
                                    "GT breath": np.where(np.isin(idx, impulse), 0.0, np.nan)}, index=t), height=220)
        st.caption("이 그래프는 대역통과한 가슴 움직임 신호와 검출한 숨, 실제 숨(GT) 위치를 보여줍니다.")
        st.caption(f"Detected {len(r['peaks'])} / GT {len(impulse)} · breath matching P {r['bm']['precision']:.2f} "
                   f"R {r['bm']['recall']:.2f} · mean |Δt| {fmt(r['bm']['mean_abs_dt_s'])} s"
                   + (f" · bg α {r['alpha']:.2f}" if bg else ""))

        st.subheader("Respiration rate: predicted vs GT")
        st.line_chart(pd.DataFrame({"GT (D012)": r["gt"], "predicted": r["pred"]}, index=r["centers"]), height=220)
        st.caption(f"이 그래프는 {win_s:g}초 창마다 추정한 호흡수(predicted)와 정답 호흡수(GT)를 비교해 보여줍니다.")

        st.subheader("Long Breath Interval Alert (gap > 4 s)")
        st.line_chart(pd.DataFrame({"Alert ON (pred)": r["alarm_pred"].astype(float),
                                    "GT gap > 4 s": r["alarm_gt"].astype(float) * 0.9}, index=t), height=150)
        st.caption("이 그래프는 알림이 켜진 구간(1)과 정답 기준으로 숨 간격이 4초를 넘은 구간(0.9)을 보여줍니다.")
        ev = r["ev"]
        st.caption(f"GT events {ev['n_gt_events']} · detected {ev['detected_events']} · false alarms {ev['false_alarms']} "
                   f"({fmt(ev['false_alarms_per_hour'], '.1f')}/h) · mean latency {fmt(ev['mean_latency_s'])} s")

        if st.checkbox("Show ROIs on frame (local only)", value=False, key="ana_frame"):
            i = st.slider("Frame", 0, n - 1, n // 2, key="ana_i")
            img = frame_with_rois(stem, roi, i)
            if img is not None:
                st.image(img, caption="local display only", width="stretch")

# ---------------------------------------------------------------- Experiments
FIG_NOTES = [("sig_step4_experiments", "실험 4개에서 값마다 아기별 오차(색 점)와 평균(검은 막대)을 보여줍니다"),
             ("sig_step4_test_bland", "test 아기(S05)의 예측 vs 정답 호흡수와 둘의 차이(Bland–Altman)를 보여줍니다"),
             ("sig_step4_test_example", "test 클립 하나의 움직임 신호·숨과 시간별 예측/정답 호흡수를 보여줍니다"),
             ("sig_step4_exp", "해당 실험에서 고른 설정으로 본 예시 클립의 신호·숨과 호흡수를 보여줍니다"),
             ("sig_step5_alarm", "클립마다 알림이 켜진 구간과 정답 기준 긴 숨 간격을 시간축에 나란히 보여줍니다"),
             ("sig_step5_failure", "클립별 오차와 잡음·얼굴 검출률 같은 요인의 관계, 숨 부호 문제를 보여줍니다")]


def fig_note(name: str) -> str:
    return "이 그래프는 " + next((t for k, t in FIG_NOTES if name.startswith(k)), "실험 결과 수치를 보여줍니다") + "."


if page == "Experiments":
    roi_stats = read_json(METRICS / "step3_roi_stats.json")
    st.subheader("exp001 · ROI detection (99 clips)")
    if roi_stats:
        rows = {"All": roi_stats["all"], **roi_stats["by_modality"]}
        st.dataframe(pd.DataFrame({k: {"Clips": v["n_clips"], "Body det.": v["body_rate_mean"],
                                       "Face det.": v["face_rate_mean"], "Torso fallback": v["frac_fallback_mean"],
                                       "Jitter smoothed (px)": v["jitter_smooth_px_median"], "bg_ok": v["bg_ok"]}
                                   for k, v in rows.items()}).T.round(3), width="stretch")
        st.caption("육안 검수는 미실시 — 검출률·jitter 수치로만 평가")
    else:
        st.info("No step3_roi_stats.json")

    res = read_json(METRICS / "step4_rr_results.json")
    st.subheader("exp002–005 · Respiration-rate experiments (dev S01–S04, subject mean)")
    if res:
        st.caption(f"Chosen: {cfg_text({**DEFAULT, **res['chosen']})} · 한 번에 변수 하나, 앞 실험에서 고른 값을 다음 실험에 사용")
        for exp_id in ("exp002_roi", "exp003_bg", "exp004_method", "exp005_window"):
            if exp_id not in res:
                continue
            e = res[exp_id]
            tbl = {}
            for val, row in e["rows"].items():
                al = row["all"]; bm = row["by_modality"]
                tbl[val] = {"Subject MAE": row["subject_mean_mae"], "± SD": row["subject_sd_mae"],
                            "Acc@3": al["acc_within_3bpm"], "IR MAE": bm.get("IR", {}).get("mae_bpm"),
                            "RGB MAE": bm.get("RGB", {}).get("mae_bpm"), "Breath F1": al["breath_f1"]}
            st.markdown(f"**{exp_id}** — `{e['variable']}` → chosen **{e['chosen']}**")
            st.dataframe(pd.DataFrame(tbl).T.round(3), width="stretch")
    else:
        st.info("Run `python experiments/exp002_rr_experiments.py` first")

    test = read_json(METRICS / "step4_test_S05.json")
    st.subheader("Final test · air125/S05 (evaluated once)")
    if test:
        al = test["all"]
        a, b, c, d = st.columns(4)
        a.metric("MAE (bpm)", fmt(al["mae_bpm"])); b.metric("Acc@3", fmt(al["acc_within_3bpm"], ".0%"))
        c.metric("Breath F1", fmt(al["breath_f1"])); d.metric("False alerts/h", fmt(al["alarm_false_per_hour"], ".1f"))
        st.dataframe(pd.DataFrame({k: {"MAE": v["mae_bpm"], "Acc@3": v["acc_within_3bpm"], "Breath F1": v["breath_f1"]}
                                   for k, v in test["by_modality"].items()}).T.round(3), width="stretch")
    else:
        st.info("Run `python experiments/exp002_rr_experiments.py --final` first")

    figs = sorted(FIGS.glob("sig_step4_*.png")) + sorted(FIGS.glob("sig_step5_*.png"))
    if figs:
        st.subheader("Signal figures (no frames)")
        for f in figs:
            st.image(str(f), caption=f.name, width="stretch")
            st.caption(fig_note(f.name))


# ---------------------------------------------------------------- Alert Cases (#21)
@st.cache_data
def alert_cases(cfg_items: tuple) -> pd.DataFrame:
    """전체 클립의 숨 간격 > 4 s 사건 목록 (`event_cases`, event_metrics와 같은 규칙).
    Detected/Missed는 GT 간격, False Alarm은 예측 간격. Gap start = 앞 숨 시각(경보 구간 시작 − 4 s), Gap = 앞 숨 → 다음 숨."""
    cc = dict(cfg_items); rows = []
    for stem in clip_list():
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"],
                         alarm_gap_s=ALARM_GAP_S, event_tol_s=EVENT_TOL_S)
        face = np.array(roi["face"], float)
        for c in event_cases(r["alarm_pred"], r["alarm_gt"], fs, EVENT_TOL_S):
            rows.append({"Clip": label(stem), "Modality": roi["modality"],
                         "Gap start (s)": round(c["start"] / fs - ALARM_GAP_S, 1),
                         "Gap (s)": round((c["end"] - c["start"]) / fs + ALARM_GAP_S, 1),
                         "Result": RESULT[c["kind"]], "Latency (s)": round(c["latency_s"], 1),
                         "Face det.": float(np.mean(~np.isnan(face).any(axis=1))),
                         "stem": stem, "start": int(c["start"]), "end": int(c["end"]), "kind": c["kind"]})
    return pd.DataFrame(rows, columns=["Clip", "Modality", "Gap start (s)", "Gap (s)", "Result", "Latency (s)",
                                       "Face det.", "stem", "start", "end", "kind"])


def representatives(df: pd.DataFrame) -> dict:
    """종류별 대표 사례 1개 (행 번호): 얼굴이 절반 이상 검출된 클립(블러 가능) 중 간격이 가장 긴 것. 없으면 전체에서."""
    out = {}
    for kind in RESULT:
        sub = df[df["kind"] == kind]
        if sub.empty:
            continue
        good = sub[sub["Face det."] >= 0.5]
        out[kind] = int((good if not good.empty else sub)["Gap (s)"].idxmax())
    return out


DEMO_PAD_S, DEMO_MAX_FA_S, DEMO_LOOPS = 2.0, 10.0, 10
DEMO_LEGEND = ["물결 = 가슴 움직임", "점 = 실제 숨", "빨간 띠 = 알림"]


def demo_range(row, fs: float, n: int) -> tuple[int, int]:
    """시연 구간: 숨 멈춤 시작(앞 숨) 2 s 전 ~ 다음 숨 2 s 후. 헛경보는 최대 10 s로 자른다."""
    g0 = int(row["start"] - ALARM_GAP_S * fs)
    lo, hi = max(0, int(g0 - DEMO_PAD_S * fs)), min(n - 1, int(row["end"] + DEMO_PAD_S * fs))
    if row["kind"] == "false_alarm":
        hi = min(hi, lo + int(DEMO_MAX_FA_S * fs))
    return lo, max(hi, lo + 1)


def case_sentence(row, r: dict, impulse, fs: float) -> str:
    """사례 한 줄 설명. 원인은 수치로 판단: 물결 방향(부호를 뒤집으면 숨 매칭 F1이 0.2 이상 좋아짐, GT 사용 진단),
    신호 약함(이 구간 신호 크기가 클립 전체의 60% 미만)."""
    from ism.metrics import breath_matching
    from ism.respiration.rr import detect_breaths
    gap = row["Gap (s)"]
    if row["kind"] == "detected":
        return f"{gap:.1f}초 동안 숨 없음 → {row['Latency (s)']:.1f}초 만에 알림"
    x = r["signal"]
    f1_flip = breath_matching(detect_breaths(-x, fs) / fs, np.asarray(impulse) / fs)["f1"]
    flipped = f1_flip > r["bm"]["f1"] + 0.2
    if row["kind"] == "missed":
        return f"{gap:.1f}초 멈췄지만 못 잡음 (" + ("물결 방향 뒤집힘" if flipped else "작은 물결을 숨으로 착각") + ")"
    amp = float(np.std(x[int(row["start"]):int(row["end"])]) / (np.std(x) + 1e-12))
    why = "신호 약함" if amp < 0.6 else ("물결 방향 뒤집힘" if flipped else "작은 숨을 놓침")
    return f"숨 쉬는데 알림 ({why})"


def demo_chart(r: dict, impulse, fs: float, lo: int, hi: int, i: int, bands_on: bool = True, height: int = 340):
    """시연용 그래프: 물결(가슴 움직임) + 점(실제 숨) + 빨간 띠(알림, bands_on) + 현재 위치선. 범례 한국어."""
    import altair as alt
    t0, t1 = lo / fs, hi / fs
    x = alt.X("t:Q", title="시간 (초)", scale=alt.Scale(domain=[t0, t1], nice=False))
    k = 3 if bands_on else 2
    color = alt.Color("범례:N", scale=alt.Scale(domain=DEMO_LEGEND[:k], range=["#257de0", "#f47230", "#d62728"][:k]),
                      legend=alt.Legend(title=None, orient="top", labelFontSize=13, symbolSize=150))
    idx = np.arange(lo, hi + 1)
    line = alt.Chart(pd.DataFrame({"t": idx / fs, "y": r["signal"][lo:hi + 1], "범례": DEMO_LEGEND[0]})).mark_line(
        strokeWidth=2.5).encode(x=x, y=alt.Y("y:Q", axis=None), color=color)
    imp = np.asarray(impulse, int); imp = imp[(imp >= lo) & (imp <= hi)]
    pts = alt.Chart(pd.DataFrame({"t": imp / fs, "y": r["signal"][imp], "범례": DEMO_LEGEND[1]})).mark_circle(
        size=140, opacity=1).encode(x=x, y="y:Q", color=color)
    bands = [{"t": max(a / fs, t0), "t2": min(b / fs, t1), "범례": DEMO_LEGEND[2]}
             for a, b in to_segments(r["alarm_pred"]) if bands_on and b > lo and a <= hi]
    rect = alt.Chart(pd.DataFrame(bands, columns=["t", "t2", "범례"])).mark_rect(opacity=0.25).encode(
        x=x, x2="t2:Q", color=color)
    now = alt.Chart(pd.DataFrame({"t": [i / fs]})).mark_rule(color="#191919", strokeWidth=2, strokeDash=[4, 3]).encode(x=x)
    return alt.layer(rect, line, pts, now).properties(height=height)


def wave_chart(sig, impulse, fs: float, lo: int, hi: int, i: int | None, title: str, color: str = "#257de0",
               height: int = 150, points: bool = True):
    """물결 하나 + (실제 숨 점) + (현재 위치선). 여러 개를 alt.vconcat으로 위아래 비교할 때 쓴다."""
    import altair as alt
    x = alt.X("t:Q", title="시간 (초)", scale=alt.Scale(domain=[lo / fs, hi / fs], nice=False))
    idx = np.arange(lo, hi + 1); sig = np.asarray(sig, float)
    layers = [alt.Chart(pd.DataFrame({"t": idx / fs, "y": sig[lo:hi + 1]})).mark_line(color=color, strokeWidth=2).encode(
        x=x, y=alt.Y("y:Q", axis=None))]
    if points:
        imp = np.asarray(impulse, int); imp = imp[(imp >= lo) & (imp <= hi)]
        layers.append(alt.Chart(pd.DataFrame({"t": imp / fs, "y": sig[imp]})).mark_circle(
            size=110, color="#f47230", opacity=1).encode(x=x, y="y:Q"))
    if i is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [i / fs]})).mark_rule(color="#191919", strokeDash=[4, 3]).encode(x=x))
    return alt.layer(*layers).properties(height=height, title=alt.TitleParams(title, anchor="start", fontSize=13))


def banner_html(alert: bool) -> str:
    bg, text = ("#c62828", "ALERT: No breath for 4s+") if alert else ("#2e7d32", "Breathing Normal")
    return (f"<div style='background:{bg};color:white;font-size:1.5rem;font-weight:700;text-align:center;"
            f"padding:0.45rem;border-radius:0.4rem'>{text}</div>")


def case_player(stem: str, roi: dict, r: dict, impulse, fs: float, n: int, lo: int, hi: int, blur: bool, auto: bool,
                loop: bool, speed: float, slider_key: str, chart_fn=None, banner_on: bool = True, info_fn=None,
                note: str = "이 그래프는 가슴 움직임(물결)과 실제 숨(점), 알림이 켜진 구간(빨간 띠), 지금 보는 위치(점선)를 보여줍니다.",
                flow_mode: str = "Off", boxes=("body", "face", "torso")):
    """시연용 구간 재생: 왼쪽 영상(크게, 위에 상태 배너), 오른쪽 그래프. 원본 mp4를 순서대로 읽어 표시만 함 (파일 저장 없음).
    auto면 구간을 자동 재생(loop면 최대 DEMO_LOOPS번 반복), 아니면 슬라이더로 프레임 이동."""
    import cv2
    s = DISP_W / float(roi.get("frame_shape", [1080, 1920])[1])
    chart_fn = chart_fn or (lambda i: demo_chart(r, impulse, fs, lo, hi, i))
    info_box = st.empty() if info_fn else None
    left, right = st.columns([3, 2])
    banner, img_box = left.empty(), left.empty()
    chart_box = right.empty()
    if note:
        right.caption(note)
    path = VIDEO_ROOT / stem.split("_")[1] / f"{stem.split('_')[2]}.mp4"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        st.error(f"Cannot open video: {path.name}")
        return

    def show(i: int, img, chart: bool):
        if banner_on:
            banner.markdown(banner_html(bool(r["alarm_pred"][i])), unsafe_allow_html=True)
        img_box.image(img, caption=f"{label(stem)} · {i / fs:.1f} s", width="stretch")
        if chart:
            chart_box.altair_chart(chart_fn(i), width="stretch")
            if info_box is not None:
                with info_box.container():
                    info_fn(i)

    def frames(a: int, b: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, a - 1))
        prev = None
        if a > 0:                                               # flow 화살표용 직전 프레임
            ok, fr = cap.read()
            if ok:
                prev = cv2.cvtColor(cv2.resize(fr, (DISP_W, int(round(fr.shape[0] * s))), interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY)
        for i in range(a, b + 1):
            ok, fr = cap.read()
            if not ok:
                return
            img, prev, _ = compose_frame(fr, prev, i, roi, s, blur, flow_mode, 0.05, boxes)
            yield i, img

    if not auto:
        i_sel = st.slider("Frame", lo, hi, lo, 1, key=slider_key)
        for i, img in frames(i_sel, i_sel):
            show(i, img, True)
    else:
        every = max(1, int(round(fs / 5)))                      # 그래프 위치선은 0.2 s마다 갱신
        for _ in range(DEMO_LOOPS if loop else 1):
            for i, img in frames(lo, hi):
                t0 = time.perf_counter()
                show(i, img, (i - lo) % every == 0 or i == hi)
                time.sleep(max(0.0, 1.0 / (fs * speed) - (time.perf_counter() - t0)))
            time.sleep(0.6)                                     # 반복 사이 잠깐 멈춤
    cap.release()


if page == "Alert Cases":
    if not stems:
        st.warning(NO_CACHE)
    else:
        cc = chosen_config()
        df = alert_cases(tuple(sorted(cc.items())))
        counts = df["kind"].value_counts()
        st.caption(f"Config: {cfg_text(cc)} · 숨 간격 > {ALARM_GAP_S:g} s 사건 전체 (tolerance {EVENT_TOL_S:g} s). "
                   "Detected/Missed의 간격은 GT 숨 기준, False Alarm은 예측 숨 기준. "
                   "Latency = 간격이 4 s를 넘은 시점 → 경보가 켜진 시점")
        a, b, c = st.columns(3)
        a.metric("Detected", int(counts.get("detected", 0)))
        b.metric("Missed", int(counts.get("missed", 0)))
        c.metric("False Alarm", int(counts.get("false_alarm", 0)))
        if df.empty:
            st.info("No long breath intervals in the cache.")
        else:
            reps = representatives(df)
            ss = st.session_state
            for col, kind in zip(st.columns(3), RESULT):
                if col.button(f"▶ {RESULT[kind]}", key=f"ac_btn_{kind}", disabled=kind not in reps, width="stretch",
                              help="대표 사례: 얼굴이 검출된 클립 중 간격이 가장 긴 것"):
                    ss["ac_case"] = reps[kind]
            view = df[["Clip", "Modality", "Gap start (s)", "Gap (s)", "Result", "Latency (s)"]]
            ev = st.dataframe(view, on_select="rerun", selection_mode="single-row", key="ac_table", hide_index=True,
                              width="stretch", height=260)
            sel = list(getattr(getattr(ev, "selection", None), "rows", None) or [])
            if sel and sel[0] != ss.get("ac_last_sel"):          # 표에서 새로 고른 행만 반영 (버튼 선택을 덮지 않게)
                ss["ac_case"] = int(sel[0])
            ss["ac_last_sel"] = sel[0] if sel else None
            k = int(ss.get("ac_case", reps.get("detected", 0)))
            k = k if 0 <= k < len(df) else 0
            row = df.iloc[k]
            roi, m, impulse = load(row["stem"])
            fs, n = float(m["fps"]), int(m["n_frames"])
            r = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"],
                             alarm_gap_s=ALARM_GAP_S, event_tol_s=EVENT_TOL_S)
            lo, hi = demo_range(row, fs, n)
            st.markdown(f"### {case_sentence(row, r, impulse, fs)}")
            st.caption(f"{row['Result']} · {row['Clip']} · {lo / fs:.1f}–{hi / fs:.1f} s 구간 "
                       f"(숨 멈춤 {DEMO_PAD_S:g} s 전 ~ 끝 {DEMO_PAD_S:g} s 후"
                       + (f", 헛경보는 최대 {DEMO_MAX_FA_S:g} s" if row["kind"] == "false_alarm" else "") + ")")
            o0, o1, o2, o3 = st.columns(4)
            auto = o0.checkbox("Auto play", value=True, key="ac_auto")
            loop = o1.checkbox("Loop", value=True, key="ac_loop", help=f"최대 {DEMO_LOOPS}번 반복")
            speed = o2.radio("Speed", [1.0, 0.5], index=0, key="ac_speed", horizontal=True, format_func=lambda v: f"{v:g}x")
            blur = o3.checkbox("Face blur", value=True, key="ac_blur")
            if blur and np.isnan(np.array(roi["face"], float)).all():
                st.warning("이 클립은 얼굴이 검출되지 않아 블러를 적용할 수 없습니다.")
            case_player(row["stem"], roi, r, impulse, fs, n, lo, hi, blur, auto, loop, speed, f"ac_i_{k}")


# ---------------------------------------------------------------- Demo Reel (#26)
def find_case(df: pd.DataFrame, clip: str, kind: str):
    sub = df[df["Clip"].str.startswith(clip) & (df["kind"] == kind)]
    return None if sub.empty else df.loc[sub["Gap (s)"].idxmax()]


def middle_range(fs: float, n: int, sec: float = 10.0) -> tuple[int, int]:
    lo = max(0, int(n / 2 - sec / 2 * fs))
    return lo, min(n - 1, lo + int(sec * fs))


def reel_scenes(dc: dict | None, df: pd.DataFrame) -> list[dict]:
    """장면 6개. 1~3은 scripts/select_demo_clips.py의 수치 기준, 4~6은 Alert Cases 대표 사례."""
    sc = []
    if dc:
        d, g, z = dc["day"], dc["night"], dc["noise"]
        sc += [{"title": "낮: 잘 되는 장면 (RGB)", "clip": d["clip"], "mode": "normal",
                "desc": "가슴·배 물결의 꼭대기가 실제 숨(점)과 거의 겹칩니다. 예측 호흡수가 정답과 거의 같습니다",
                "basis": f"선택 근거: RGB · 얼굴 검출 ≥ 90%인 {d['n_candidates']}클립 중 오차 순위 + 숨 맞춤 순위 합 최소 "
                         f"(MAE {d['mae_bpm']:.2f} bpm, 숨 맞춤 F1 {d['breath_f1']:.2f}, 얼굴 {d['face_rate']:.0%})"},
               {"title": "밤: 적외선(IR)에서도 된다", "clip": g["clip"], "mode": "normal",
                "desc": "색이 없는 적외선 영상에서도 가슴·배 움직임으로 숨을 잡습니다",
                "basis": f"선택 근거: IR · 얼굴 검출 ≥ 90%인 {g['n_candidates']}클립 중 오차 순위 + 숨 맞춤 순위 합 최소 "
                         f"(MAE {g['mae_bpm']:.2f} bpm, 숨 맞춤 F1 {g['breath_f1']:.2f}, 얼굴 {g['face_rate']:.0%})"},
               {"title": "잡음을 이긴 장면: 적분 전 → 후", "clip": z["clip"], "mode": "noise",
                "desc": "적분 전(위)은 2초 주기 압축 잡음에 흔들리고, 적분 후(아래)는 숨 물결만 남습니다",
                "basis": f"선택 근거: 2초 잡음 지표 상위 25%(≥ {z['comb2s_threshold_p75']:.3f})인 {z['n_candidates']}클립 중 "
                         f"적분 전 → 후 오차가 가장 많이 줄어든 클립 (MAE {z['mae_vel_bpm']:.1f} → {z['mae_disp_bpm']:.1f} bpm)"}]
    for clip, kind, title in (("S04/015", "detected", "숨 멈춤 → 알림"), ("S04/010", "missed", "한계: 놓친 장면"),
                              ("S02/014", "false_alarm", "한계: 헛경보")):
        row = find_case(df, clip, kind)
        if row is not None:
            sc.append({"title": title, "clip": clip, "mode": "alert", "row": row,
                       "desc": None if kind == "detected" else None, "basis": None})
    return sc


if page == "Demo Reel":
    if not stems:
        st.warning(NO_CACHE)
    else:
        cc = chosen_config()
        scenes = reel_scenes(read_json(METRICS / "step6_demo_clips.json"), alert_cases(tuple(sorted(cc.items()))))
        if not scenes:
            st.info("Run `python scripts/select_demo_clips.py` first")
        else:
            ss = st.session_state
            b0, b1, b2 = st.columns([1, 1, 3])
            if b0.button("◀ Prev", key="dr_prev", width="stretch"):
                ss["dr_scene"] = (ss.get("dr_scene", 0) - 1) % len(scenes)
            if b1.button("Next scene ▶", key="dr_next", width="stretch", type="primary"):
                ss["dr_scene"] = (ss.get("dr_scene", 0) + 1) % len(scenes)
            k = int(ss.get("dr_scene", 0)) % len(scenes); scn = scenes[k]
            o0, o1, o2 = b2.columns(3)
            auto = o0.checkbox("Auto play", value=True, key="dr_auto")
            loop = o1.checkbox("Loop", value=True, key="dr_loop", help=f"최대 {DEMO_LOOPS}번 반복")
            blur = o2.checkbox("Face blur", value=True, key="dr_blur")
            stem = "air125_" + scn["clip"].replace("/", "_")
            roi, m, impulse = load(stem)
            fs, n = float(m["fps"]), int(m["n_frames"])
            r = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"],
                             alarm_gap_s=ALARM_GAP_S, event_tol_s=EVENT_TOL_S)
            if scn["mode"] == "alert":
                lo, hi = demo_range(scn["row"], fs, n)
                desc = case_sentence(scn["row"], r, impulse, fs)
            else:
                lo, hi = middle_range(fs, n)
                desc = scn["desc"]
            st.markdown(f"## {k + 1}/{len(scenes)} · {scn['title']}")
            body = st.container()
            st.markdown(f"#### {desc}")
            if scn["basis"]:
                st.caption(scn["basis"])
            if scn["mode"] == "noise":
                rv = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"], signal="vel")

                def chart_fn(i, rv=rv, r=r):
                    import altair as alt
                    return alt.vconcat(wave_chart(rv["signal"], impulse, fs, lo, hi, i, "적분 전 (flow 속도 그대로)", "#8e5bd8"),
                                       wave_chart(r["signal"], impulse, fs, lo, hi, i, "적분 후 (누적합 = 변위)"))
            elif scn["mode"] == "alert":
                chart_fn = None
            else:
                def chart_fn(i, r=r):
                    return demo_chart(r, impulse, fs, lo, hi, i, bands_on=False)

            def info(i, r=r):
                pr, gt = rate_at(r, i / fs)
                cols = st.columns(3 if scn["mode"] == "noise" else 2)
                cols[0].metric("RR (estimated)", f"{fmt(pr, '.1f')} bpm")
                cols[1].metric("GT (ground truth)", f"{fmt(gt, '.1f')} bpm")
                if scn["mode"] == "noise":
                    cols[2].metric("RR before integration", f"{fmt(rate_at(rv, i / fs)[0], '.1f')} bpm")

            with body:
                case_player(stem, roi, r, impulse, fs, n, lo, hi, blur, auto, loop, 1.0, f"dr_i_{k}", chart_fn=chart_fn,
                            banner_on=scn["mode"] == "alert", info_fn=info,
                            note="물결 = 가슴 움직임, 점 = 실제 숨, 점선 = 지금 위치" + (", 빨간 띠 = 알림" if scn["mode"] == "alert" else ""))


# ---------------------------------------------------------------- How It Works (#26)
HOW_STEPS = [("01 아기 찾기", "YOLO로 아기를 찾고 가슴·배만 고릅니다"),
             ("02 움직임", "가슴·배 상자 안에서 픽셀이 프레임마다 어디로 움직였는지(optical flow) 화살표로 봅니다"),
             ("03 호흡 신호", "점과 꼭대기가 겹치면 숨을 제대로 잡은 것"),
             ("04 호흡수", "물결이 1분에 몇 번 반복되는지 주파수(FFT)에서 제일 높은 산으로 셉니다")]


def line_chart_t(y, fs: float, lo: int, hi: int, i: int | None, title: str, ytitle: str, color: str = "#257de0",
                 height: int = 300):
    import altair as alt
    x = alt.X("t:Q", title="시간 (초)", scale=alt.Scale(domain=[lo / fs, hi / fs], nice=False))
    idx = np.arange(lo, hi + 1)
    layers = [alt.Chart(pd.DataFrame({"t": idx / fs, "y": np.asarray(y, float)[lo:hi + 1]})).mark_line(
        color=color, strokeWidth=2).encode(x=x, y=alt.Y("y:Q", title=ytitle))]
    if i is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [i / fs]})).mark_rule(color="#191919", strokeDash=[4, 3]).encode(x=x))
    return alt.layer(*layers).properties(height=height, title=alt.TitleParams(title, anchor="start", fontSize=13))


def spectrum(x, fs: float, center: int, win_s: float, band=(0.25, 1.5)):
    """center 프레임 중심 win_s 창의 진폭 스펙트럼 (Hann 창, 8배 zero-padding). (bpm 축, 크기, 대역 안 최고 bpm)"""
    h = int(win_s * fs / 2); a, b = max(0, center - h), min(len(x), center + h)
    seg = np.asarray(x[a:b], float); seg = (seg - seg.mean()) * np.hanning(len(seg))
    nfft = 8 * len(seg); f = np.fft.rfftfreq(nfft, 1 / fs); p = np.abs(np.fft.rfft(seg, nfft))
    keep = (f >= band[0]) & (f <= band[1])
    return f[keep] * 60, p[keep] / (p[keep].max() + 1e-12), float(f[keep][np.argmax(p[keep])] * 60)


def fft_chart(bpm, p, peak: float, gt: float):
    import altair as alt
    base = alt.Chart(pd.DataFrame({"bpm": bpm, "p": p})).mark_area(color="#257de0", opacity=0.5, line=True).encode(
        x=alt.X("bpm:Q", title="호흡수 (bpm = 1분에 몇 번)"), y=alt.Y("p:Q", title="세기", axis=None))
    pk = pd.DataFrame({"bpm": [peak], "p": [1.0], "t": [f"{peak:.1f} bpm"]})
    mark = alt.Chart(pk).mark_point(shape="triangle-down", size=200, filled=True, color="#191919").encode(x="bpm:Q", y="p:Q")
    txt = alt.Chart(pk).mark_text(dy=-16, fontSize=16, fontWeight="bold").encode(x="bpm:Q", y="p:Q", text="t:N")
    layers = [base, mark, txt]
    if np.isfinite(gt):
        g = pd.DataFrame({"bpm": [gt], "t": [f"정답 {gt:.1f}"]})
        layers += [alt.Chart(g).mark_rule(color="#f47230", strokeWidth=3).encode(x="bpm:Q"),
                   alt.Chart(g).mark_text(dy=-150, dx=6, align="left", color="#f47230", fontSize=13).encode(x="bpm:Q", text="t:N")]
    return alt.layer(*layers).properties(height=320, title=alt.TitleParams("주파수 스펙트럼 (30초 창)", anchor="start", fontSize=13))


if page == "How It Works":
    if not stems:
        st.warning(NO_CACHE)
    else:
        from ism.respiration.rr import principal_signal, to_displacement
        cc = chosen_config(); ss = st.session_state
        dc = read_json(METRICS / "step6_demo_clips.json") or {}
        default = "air125_" + dc.get("day", {}).get("clip", "").replace("/", "_")
        c0, c1, c2, c3 = st.columns([2, 1, 1, 1])
        stem = c0.selectbox("Clip", stems, index=stems.index(default) if default in stems else 0, format_func=label, key="hw_clip")
        auto = c1.checkbox("Auto play", value=True, key="hw_auto")
        loop = c2.checkbox("Loop", value=True, key="hw_loop", help=f"최대 {DEMO_LOOPS}번 반복")
        blur = c3.checkbox("Face blur", value=True, key="hw_blur")
        for col, (k, (name, _)) in zip(st.columns(4), enumerate(HOW_STEPS)):
            if col.button(name, key=f"hw_btn_{k}", width="stretch", type="primary" if ss.get("hw_step", 0) == k else "secondary"):
                ss["hw_step"] = k
        step = int(ss.get("hw_step", 0))
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"])
        lo, hi = middle_range(fs, n)
        st.markdown(f"## {HOW_STEPS[step][0]}")
        body = st.container()
        st.markdown(f"#### {HOW_STEPS[step][1]}")
        info_fn = None; flow_mode = "Off"; boxes = ("body", "face", "torso")
        if step == 0:
            tb = np.array(roi["torso"], float); cy = (tb[:, 1] + tb[:, 3]) / 2
            note = "이 그래프는 가슴·배 상자의 중심 높이(픽셀)가 시간에 따라 얼마나 안정적인지 보여줍니다 (박스: 몸 파랑, 얼굴 노랑, 가슴·배 초록)."

            def chart_fn(i, cy=cy):
                return line_chart_t(cy, fs, lo, hi, i, "가슴·배 상자 중심 위치", "y (px)", "#2a9d8f")
        elif step == 1:
            flow_mode = "Arrows"; boxes = ("torso",)
            fy = m[f"{cc['roi']}_fy"]
            note = "이 그래프는 가슴·배 상자 안 평균 위아래 움직임(px/프레임)을 보여줍니다. 숨 쉴 때마다 위아래로 오갑니다."

            def chart_fn(i, fy=fy):
                return line_chart_t(fy, fs, lo, hi, i, "프레임별 위아래 움직임 (flow fy)", "px / frame", "#8e5bd8")
        elif step == 2:
            raw = principal_signal(m[f"{cc['roi']}_fx"], m[f"{cc['roi']}_fy"]); disp = to_displacement(raw)
            note = "이 그래프는 원래 움직임(속도) → 적분(위치) → 필터 후(호흡 대역만) 순서로 신호가 바뀌는 모습과 실제 숨(점)을 보여줍니다."

            def chart_fn(i, raw=raw, disp=disp):
                import altair as alt
                return alt.vconcat(wave_chart(raw, impulse, fs, lo, hi, i, "① 원래 움직임 (속도)", "#8e5bd8", 105, False),
                                   wave_chart(disp, impulse, fs, lo, hi, i, "② 적분 (누적합 = 위치)", "#2a9d8f", 105, False),
                                   wave_chart(r["signal"], impulse, fs, lo, hi, i, "③ 필터 후 (0.25–1.5 Hz) + 실제 숨", "#257de0", 105))
        else:
            center = (lo + hi) // 2
            bpm, p, peak = spectrum(r["signal"], fs, center, cc["win_s"])
            gt = rate_at(r, center / fs)[1]
            note = "이 그래프는 30초 동안의 물결을 주파수로 바꾼 것입니다. 제일 높은 산 = 추정 호흡수, 주황 선 = 정답."

            def chart_fn(i, bpm=bpm, p=p, peak=peak, gt=gt):
                return fft_chart(bpm, p, peak, gt)

            def info_fn(i, peak=peak, gt=gt):
                a, b = st.columns(2)
                a.metric("RR (estimated)", f"{peak:.1f} bpm"); b.metric("GT (ground truth)", f"{fmt(gt, '.1f')} bpm")
        with body:
            case_player(stem, roi, r, impulse, fs, n, lo, hi, blur, auto, loop, 1.0, f"hw_i_{stem}_{step}", chart_fn=chart_fn,
                        banner_on=False, info_fn=info_fn, note=note, flow_mode=flow_mode, boxes=boxes)


# ---------------------------------------------------------------- Experiment Cases (#26)
def frame_rgb(stem: str, roi: dict, i: int, boxes: dict, blur: bool):
    """프레임 하나를 480 폭으로 줄여 (얼굴 블러) + 지정한 박스만 그림. 표시 전용."""
    import cv2
    cap = cv2.VideoCapture(str(VIDEO_ROOT / stem.split("_")[1] / f"{stem.split('_')[2]}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read(); cap.release()
    if not ok:
        return None
    s = DISP_W / float(roi.get("frame_shape", [1080, 1920])[1])
    img = cv2.cvtColor(cv2.resize(fr, (DISP_W, int(round(fr.shape[0] * s))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    if blur:
        img = blur_box(img, scale_box(roi["face"][i], s))
    return draw_boxes(img, {k: scale_box(v, s) for k, v in boxes.items()})


def noise_corr(m: dict, fs: float):
    """가슴·배 / 배경 속도 신호의 2초 잡음 지표와, 0.4–0.6 Hz(2초 주기 근처)만 남긴 두 신호의 상관."""
    from ism.respiration.rr import bandpass, periodic_comb_ratio, principal_signal
    pt = principal_signal(m["torso_fx"], m["torso_fy"]); pb = principal_signal(m["bg_fx"], m["bg_fy"])
    ok = np.isfinite(pt) & np.isfinite(pb)
    rho = (float(np.corrcoef(bandpass(pt[ok], fs, (0.4, 0.6)), bandpass(pb[ok], fs, (0.4, 0.6)))[0, 1])
           if ok.sum() > 3 * fs else float("nan"))
    return pt, pb, periodic_comb_ratio(pt, fs), periodic_comb_ratio(pb, fs), rho


@st.cache_data
def noise_pick(stems_t: tuple) -> dict | None:
    """③ 기본 클립: 가슴·배와 배경 모두 2초 잡음 지표 ≥ 0.1인 클립 중 2초 성분 상관이 가장 큰 것 (수치 기준)."""
    best = None
    for stem in stems_t:
        _, m, _ = load(stem)
        _, _, ct, cb, rho = noise_corr(m, float(m["fps"]))
        if ct >= 0.1 and cb >= 0.1 and np.isfinite(rho) and (best is None or rho > best["rho"]):
            best = {"stem": stem, "rho": rho, "comb_torso": ct, "comb_bg": cb}
    return best


if page == "Experiment Cases":
    if not stems:
        st.warning(NO_CACHE)
    else:
        import altair as alt
        from ism.respiration.rr import bandpass, periodic_comb_ratio, principal_signal
        cc = chosen_config()
        dc = read_json(METRICS / "step6_demo_clips.json") or {}
        default = "air125_" + dc.get("noise", {}).get("clip", "").replace("/", "_")
        c0, c1 = st.columns([3, 1])
        stem = c0.selectbox("Clip", stems, index=stems.index(default) if default in stems else 0, format_func=label, key="xc_clip")
        blur = c1.checkbox("Face blur", value=True, key="xc_blur")
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        st.caption("같은 클립으로 실험 조건만 바꿔 나란히 비교합니다. 숫자 = 클립 전체 평균 예측 호흡수와 오차(MAE). 점 = 실제 숨")

        def run(**kw):
            a = {"roi": cc["roi"], "bg": cc["bg"], "method": cc["method"], "win_s": cc["win_s"], **kw}
            return analyze_clip(m, impulse, fs, n, a["roi"], a["bg"], a["method"], a["win_s"], signal=a.get("signal", "disp"))

        def rr_line(res) -> str:
            return (f"RR {fmt(float(np.nanmean(res['pred'])), '.1f')} bpm (GT {fmt(float(np.nanmean(res['gt'])), '.1f')}) · "
                    f"MAE {fmt(res['rate'].get('mae_bpm'), '.2f')} bpm")

        # ① 적분 전 vs 후
        st.markdown("## ① 적분 전 vs 후")
        rv, rd = run(signal="vel"), run(signal="disp")
        a, b = st.columns(2)
        a.altair_chart(wave_chart(rv["signal"], impulse, fs, 0, n - 1, None, "적분 전 (flow 속도)", "#8e5bd8", 200), width="stretch")
        a.markdown(f"**{rr_line(rv)}**")
        b.altair_chart(wave_chart(rd["signal"], impulse, fs, 0, n - 1, None, "적분 후 (누적합 = 변위)", "#257de0", 200), width="stretch")
        b.markdown(f"**{rr_line(rd)}**")
        mv, md = rv["rate"].get("mae_bpm"), rd["rate"].get("mae_bpm")
        st.markdown("#### 결론: " + (f"적분하면 오차가 {mv:.1f} → {md:.1f} bpm으로 줄어듭니다. 속도 그대로면 숨 한 번에 꼭대기가 두 번 생겨 호흡수가 부풀려집니다"
                                    if mv is not None and md is not None and md < mv else
                                    f"이 클립에서는 적분 전 {fmt(mv, '.1f')} / 후 {fmt(md, '.1f')} bpm으로 적분 효과가 크지 않습니다"))
        st.caption("이 그래프는 같은 가슴·배 움직임을 적분 전(위치 변화 속도)과 적분 후(위치)로 그린 것입니다.")

        # ② ROI 3종
        st.markdown("## ② ROI 3종: 가슴·배 / 논문 방식 / 몸 전체")
        i_mid = n // 2
        a, b = st.columns([1, 1])
        img = frame_rgb(stem, roi, i_mid, {"torso": roi["torso"][i_mid], "official": roi["official"][i_mid],
                                           "body": roi["body"][i_mid]}, blur)
        if img is not None:
            a.image(img, caption="초록 = 가슴·배(torso, 우리 규칙) · 분홍 = 논문 방식(official) · 파랑 = 몸 전체(body)", width="stretch")
        res = {k: run(roi=k) for k in ROI_KINDS}
        names = {"torso": "가슴·배 (torso)", "official": "논문 방식 (official)", "body": "몸 전체 (body)"}
        cols = {"torso": "#00a050", "official": "#d63cc8", "body": "#2870ff"}
        b.altair_chart(alt.vconcat(*[wave_chart(res[k]["signal"], impulse, fs, 0, n - 1, None,
                                                f"{names[k]} · MAE {fmt(res[k]['rate'].get('mae_bpm'), '.2f')} bpm", cols[k], 90)
                                     for k in ROI_KINDS]), width="stretch")
        best = min(ROI_KINDS, key=lambda k: res[k]["rate"].get("mae_bpm") or 1e9)
        maes = " / ".join(k + " " + fmt(res[k]["rate"].get("mae_bpm"), ".2f") for k in ROI_KINDS)
        spread = max(res[k]["rate"].get("mae_bpm") or 0 for k in ROI_KINDS) - min(res[k]["rate"].get("mae_bpm") or 0 for k in ROI_KINDS)
        why = ("상자 차이가 거의 없습니다 (아기가 가만히 있어 어느 상자든 숨 움직임이 주인 경우)" if spread < 0.3 else
               "몸 전체나 큰 상자는 머리·팔다리 움직임까지 섞입니다" if best == "torso" else
               "이 클립에서는 우리 규칙(torso)보다 다른 상자가 나았습니다 (얼굴 검출이 없으면 torso가 몸 가운데 50%로 대체됨)")
        st.markdown(f"#### 결론: **{names[best]}** 오차가 가장 작습니다 ({maes} bpm). {why}")
        st.caption("이 그래프는 상자 세 개 각각에서 뽑은 호흡 신호와 실제 숨(점)을 위아래로 비교합니다.")

        # ③ 2초 잡음: 가슴·배 vs 배경 (기본 클립 = 배경 2초 잡음 지표가 가장 큰 클립, step5_failure_analysis.json)
        st.markdown("## ③ 2초 잡음: 가슴·배 신호 vs 배경 신호")
        pick = noise_pick(tuple(stems))
        d3 = pick["stem"] if pick else stem
        stem3 = st.selectbox("Clip for ③ (기본: 가슴·배·배경 모두 2초 잡음 ≥ 0.1 중 2초 성분 상관 최대)", stems,
                             index=stems.index(d3) if d3 in stems else 0, format_func=label, key="xc_clip3")
        roi, m, impulse = load(stem3)
        fs, n = float(m["fps"]), int(m["n_frames"]); i_mid = n // 2
        pt, pb, ct, cb, rho = noise_corr(m, fs)
        lo, hi = middle_range(fs, n, 20.0)
        a, b = st.columns([1, 1])
        img = frame_rgb(stem3, roi, i_mid, {"torso": roi["torso"][i_mid], "bg": roi["bg"]}, blur)
        if img is not None:
            a.image(img, caption="초록 = 가슴·배 · 회색 = 배경(아기 밖, 움직일 것이 없는 곳)", width="stretch")
        b.altair_chart(alt.vconcat(wave_chart(pt, impulse, fs, lo, hi, None, f"가슴·배 (속도, 2초 잡음 지표 {ct:.3f})", "#00a050", 130, False),
                                   wave_chart(pb, impulse, fs, lo, hi, None, f"배경 (속도, 2초 잡음 지표 {cb:.3f})", "#888888", 130, False)),
                       width="stretch")
        same = np.isfinite(rho) and abs(rho) > 0.3 and cb > 0.1
        st.markdown("#### 결론: " + (f"배경에도 같은 2초 물결이 있습니다 (2초 성분 상관 {rho:.2f}, 배경 2초 잡음 {cb:.3f}). "
                                    "아기와 상관없는 카메라·압축 잡음이라는 증거입니다" if same else
                                    f"배경과 가슴·배 물결이 크게 닮지 않았습니다 (2초 성분 상관 {fmt(rho, '.2f')}, 배경 2초 잡음 {cb:.3f}). "
                                    "이 클립의 움직임은 대부분 아기에게서 나옵니다"))
        st.caption("이 그래프는 가운데 20초 동안 가슴·배 상자와 배경 상자의 원래 움직임(속도)을 위아래로 비교합니다. "
                   "2초 잡음 지표 = 0.5 Hz 배수 주파수에 몰린 파워 비율")
