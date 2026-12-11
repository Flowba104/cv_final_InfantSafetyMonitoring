"""영유아 호흡 움직임 모니터링 데모 (Step 4~5, #13). 학술·기술 검증용 프로토타입이며 의료기기가 아니다.

    streamlit run app/streamlit_app.py
    (다른 설정 파일: 환경변수 ISM_LOCAL_CONFIG=<local.yaml 경로>)

탭 4개, 신호는 캐시만 읽는다 (계산은 미리 해 둠):
- 영상: 클립 재생/프레임 이동, ROI 박스(몸 파랑·얼굴 노랑·torso 초록·배경 회색), torso flow(HSV 색/화살표), 얼굴 블러,
        아래에 호흡 신호 + 현재 위치 + GT impulse + 예측/GT 호흡수 (#18, 로컬 표시 전용, 480x270로 축소)
- 모니터: 시간 슬라이더(또는 재생)로 "지금 이 순간" 상태 — 현재 호흡수, 마지막 숨 이후 시간, 경보(숨 간격 > 4 s)
- 분석: 클립 전체 ROI 위치·움직임 신호·숨·호흡수 vs GT·경보, ROI/bg/방식/창을 바꿔 가며 비교
- 실험 결과: exp001 ROI 검출, exp002~005 비교표, S05 test 결과, 신호 그래프(sig_*)
입력: <cache>/roi/*.json (exp001), <cache>/motion/*.npz (scripts/extract_motion.py), AIR-125 HDF5 GT,
     outputs/metrics/{step3_roi_stats,step4_rr_results,step4_test_S05}.json
영상 프레임 + ROI 표시는 체크박스로만 켠다 (로컬 화면 전용, 저장·업로드 안 함, AGENTS.md §6)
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
from ism.respiration.rr import analyze_clip
from ism.viz.overlay import (blur_box, draw_boxes, draw_flow_arrows, flow_in_box, flow_to_hsv_rgb, paste_patch,
                             scale_box)

st.set_page_config(page_title="Infant respiration motion (prototype)", layout="wide")
cfg = load_config(os.environ.get("ISM_LOCAL_CONFIG"))
CACHE = Path(cfg["paths"]["cache"]); VIDEO_ROOT = Path(cfg["paths"]["air125"]) / "AIR_125"
METRICS = Path(os.environ.get("ISM_METRICS_DIR", ROOT / "outputs/metrics")); FIGS = ROOT / "outputs/figures"
ROI_KINDS = ["torso", "official", "body"]
DEFAULT = {"roi": "torso", "bg": False, "method": "fft", "win_s": 30.0}
ALARM_TEXT = "호흡 움직임 신호 약화 의심 (숨 간격 > 4 s)"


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


def label(stem: str) -> str:
    _, s, c = stem.split("_")
    return f"{s}/{c}" + ("  (test)" if s == "S05" else "")


def fmt(x, spec=".2f", na="–"):
    return na if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, spec)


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


# ---------------------------------------------------------------- 공통 머리말
st.title("영유아 호흡 움직임 모니터링 — 프로토타입")
st.caption("학술·기술 검증용. 의료기기가 아니며 질식·무호흡을 진단하지 않는다. 경보는 '호흡 움직임 신호 약화 의심' 표시다.")
stems = clip_list()
tab_vid, tab_mon, tab_ana, tab_exp = st.tabs(["영상", "모니터", "분석", "실험 결과"])

# ---------------------------------------------------------------- 영상 (#18)
DISP_W = 480                                  # 표시 폭 (원본 1920 → ×0.25, flow 캐시와 같은 배율)


def rate_at(r: dict, t_now: float) -> tuple[float, float]:
    """t_now에 중심이 가장 가까운 창의 (예측, GT) 호흡수. 호흡수 그래프의 같은 점."""
    c = np.asarray(r["centers"])
    if c.size == 0:
        return float("nan"), float("nan")
    k = int(np.argmin(np.abs(c - t_now)))
    return float(r["pred"][k]), float(r["gt"][k])


def compose_frame(fr_bgr, prev_gray, i: int, roi: dict, s: float, blur: bool, flow_mode: str, max_mag: float):
    """원본 BGR 프레임 → 480 폭 RGB + (블러) + (torso flow) + 박스. (이미지, 이번 gray, torso flow 중앙 크기)"""
    import cv2
    dh = int(round(fr_bgr.shape[0] * s))
    small = cv2.resize(fr_bgr, (DISP_W, dh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    face = scale_box(roi["face"][i], s); torso = scale_box(roi["torso"][i], s)
    body = scale_box(roi["body"][i], s); bg = scale_box(roi["bg"], s)
    if blur:
        img = blur_box(img, face)
    med = float("nan")
    if flow_mode != "끔" and prev_gray is not None:
        fl = flow_in_box(prev_gray, gray, torso)
        if fl is not None:
            med = float(np.median(np.hypot(fl[..., 0], fl[..., 1])))
            if flow_mode == "HSV 색":
                img = paste_patch(img, flow_to_hsv_rgb(fl, max_mag), torso, 0.65)
            else:
                img, _ = draw_flow_arrows(img, fl, torso, step=8, gain=8 / max_mag)
    img = draw_boxes(img, {"body": body, "face": face, "torso": torso, "bg": bg})
    return img, gray, med


def signal_chart(r: dict, impulse, fs: float, i: int):
    import altair as alt
    t = np.arange(len(r["signal"])) / fs
    line = alt.Chart(pd.DataFrame({"t (s)": t, "signal": r["signal"]})).mark_line(color="#257de0", strokeWidth=1.5).encode(
        x="t (s):Q", y=alt.Y("signal:Q", title="호흡 움직임 신호 (대역통과)"))
    pk = np.asarray(r["peaks"], int); imp = np.asarray(impulse, int)
    pred_pts = alt.Chart(pd.DataFrame({"t (s)": pk / fs, "signal": r["signal"][pk], "종류": "검출한 숨"})).mark_point(
        color="#191919", size=25, filled=True).encode(x="t (s):Q", y="signal:Q", tooltip=["종류", "t (s)"])
    gt_pts = alt.Chart(pd.DataFrame({"t (s)": imp / fs, "signal": r["signal"][imp], "종류": "GT 숨 (impulse)"})).mark_point(
        color="#f47230", size=70, shape="diamond", filled=True).encode(x="t (s):Q", y="signal:Q", tooltip=["종류", "t (s)"])
    now = alt.Chart(pd.DataFrame({"t (s)": [i / fs]})).mark_rule(color="#d62728", strokeWidth=2).encode(x="t (s):Q")
    return (line + gt_pts + pred_pts + now).properties(height=200)


with tab_vid:
    if not stems:
        st.warning("움직임 캐시가 없습니다.")
    else:
        import cv2
        cc = chosen_config()
        st.caption("로컬 화면 전용 (저장·업로드 안 함). 박스: 몸 파랑 · 얼굴 노랑 · torso 초록 · 배경 회색. "
                   f"신호·호흡수 설정: ROI {cc['roi']}, bg {'on' if cc['bg'] else 'off'}, {cc['method'].upper()}, 창 {cc['win_s']:g} s")
        v0, v1, v2, v3 = st.columns([2, 1, 1, 1])
        stem = v0.selectbox("클립", stems, format_func=label, key="vid_clip")
        blur = v1.checkbox("얼굴 블러 (발표용)", value=True, key="vid_blur")
        flow_mode = v2.radio("torso flow 표시", ["끔", "HSV 색", "화살표"], index=1, key="vid_flow",
                             help="HSV 색: 방향 = 색상, 크기 = 밝기. 화살표: 8 px 격자, 길이는 확대해서 그림")
        max_mag = v3.select_slider("flow 최대 크기 (px/frame)", [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], value=0.05, key="vid_mag",
                                   help="이 크기 이상이면 최대 밝기·화살표 8 px. 480x270에서 torso 호흡 움직임은 프레임당 "
                                        "중앙 0.01 px 안팎 (S01/001: 중앙 0.007, p95 0.025)")
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"])
        s = DISP_W / float(roi.get("frame_shape", [1080, 1920])[1])
        p0, p1 = st.columns([1, 3])
        play = p0.checkbox("▶ 재생", value=False, key="vid_play", help="끄면 멈춤. 재생은 슬라이더 위치부터 끝까지")
        stride = p0.radio("재생 간격", [1, 2, 3], index=0, key="vid_stride", format_func=lambda k: f"{k}프레임마다",
                          horizontal=True)
        i_sel = p1.slider("프레임", 0, n - 1, n // 2, 1, key="vid_i")
        if blur and np.isnan(np.array(roi["face"], float)).all():
            st.warning("이 클립은 얼굴이 한 번도 검출되지 않아 블러를 적용할 수 없습니다. 발표에는 다른 클립을 쓰세요.")
        img_box, info_box, chart_box = st.empty(), st.empty(), st.empty()
        path = VIDEO_ROOT / stem.split("_")[1] / f"{stem.split('_')[2]}.mp4"

        def show(i: int, img, med, chart=True):
            img_box.image(img, caption=f"{label(stem)} · 프레임 {i}/{n - 1} · {i / fs:.1f} s", width=DISP_W)
            pr, gt = rate_at(r, i / fs)
            with info_box.container():
                a, b, c, d = st.columns(4)
                a.metric("예측 호흡수", f"{fmt(pr, '.1f')} bpm", help=f"이 시각 중심 {cc['win_s']:g} s 창")
                b.metric("GT 호흡수", f"{fmt(gt, '.1f')} bpm")
                c.metric("torso flow 중앙 크기", f"{fmt(med, '.3f')} px/f")
                d.metric("경보", "의심" if r["alarm_pred"][i] else "정상", help=ALARM_TEXT)
            if chart:
                chart_box.altair_chart(signal_chart(r, impulse, fs, i), width="stretch")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            st.error(f"영상을 열 수 없습니다: {path.name}")
        else:
            start = max(0, i_sel - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            ok, fr = cap.read(); prev_gray = None
            if ok and start < i_sel:
                prev_gray = cv2.cvtColor(cv2.resize(fr, (DISP_W, int(round(fr.shape[0] * s))), interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_BGR2GRAY)
                ok, fr = cap.read()
            if ok:
                img, prev_gray, med = compose_frame(fr, prev_gray, i_sel, roi, s, blur, flow_mode, max_mag)
                show(i_sel, img, med)
            if play and ok:
                i = i_sel
                while True:
                    t0 = time.perf_counter()
                    for k in range(stride):                      # 건너뛴 프레임도 읽어야 flow가 직전 프레임 기준이 됨
                        ok, fr = cap.read(); i += 1
                        if not ok or i >= n:
                            break
                        if k < stride - 1:                       # 표시 안 할 프레임은 gray만
                            prev_gray = cv2.cvtColor(cv2.resize(fr, (DISP_W, int(round(fr.shape[0] * s))),
                                                                interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                        else:
                            img, prev_gray, med = compose_frame(fr, prev_gray, i, roi, s, blur, flow_mode, max_mag)
                    if not ok or i >= n:
                        break
                    show(i, img, med, chart=(i % max(1, int(fs)) < stride))   # 그래프는 약 1 s마다 갱신
                    time.sleep(max(0.0, stride / fs - (time.perf_counter() - t0)))
                st.caption("재생 끝. 슬라이더로 위치를 바꾸거나 재생을 다시 켜세요.")
            cap.release()

# ---------------------------------------------------------------- 모니터
with tab_mon:
    if not stems:
        st.warning("움직임 캐시가 없습니다. `python experiments/exp001_roi_detection.py` → `python scripts/extract_motion.py`")
    else:
        cc = chosen_config()
        st.caption(f"설정: dev(S01~S04)에서 고른 값 — ROI {cc['roi']}, bg 보정 {'on' if cc['bg'] else 'off'}, "
                   f"{cc['method'].upper()}, 창 {cc['win_s']:g} s")
        stem = st.selectbox("클립", stems, format_func=label, key="mon_clip")
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, impulse, fs, n, cc["roi"], cc["bg"], cc["method"], cc["win_s"])
        dur = (n - 1) / fs
        play = st.checkbox("▶ 재생 (1 s씩, 0.25 s 간격)", value=False, key="mon_play")
        t_sel = st.slider("시각 (s)", 0.0, float(dur), float(min(dur, 30.0)), 1.0, key="mon_t")
        box = st.empty()

        def render(t_now: float):
            i = min(int(round(t_now * fs)), n - 1)
            past = r["peaks"][r["peaks"] <= i]
            since = (i - past[-1]) / fs if past.size else float("nan")
            k = np.searchsorted(r["centers"], t_now, side="right") - 1
            rr_now = r["pred"][k] if k >= 0 else float("nan")
            gt_now = r["gt"][k] if k >= 0 else float("nan")
            alarm = bool(r["alarm_pred"][i]); alarm_gt = bool(r["alarm_gt"][i])
            with box.container():
                a, b, c, d = st.columns(4)
                a.metric("현재 호흡수 (추정)", f"{fmt(rr_now, '.1f')} bpm", help=f"최근 {cc['win_s']:g} s 창")
                b.metric("GT 호흡수", f"{fmt(gt_now, '.1f')} bpm")
                c.metric("마지막 숨 이후", f"{fmt(since, '.1f')} s")
                d.metric("상태", "경보" if alarm else "정상", help=ALARM_TEXT)
                if alarm:
                    st.error(f"⚠ {ALARM_TEXT}")
                else:
                    st.success("호흡 움직임 신호 감지 중")
                if alarm_gt:
                    st.caption("GT 기준으로도 이 시점은 숨 간격 > 4 s 구간")
                lo = max(0, i - int(30 * fs))
                idx = np.arange(lo, i + 1)
                st.line_chart(pd.DataFrame({"움직임 신호 (최근 30 s)": r["signal"][lo:i + 1],
                                            "검출한 숨": np.where(np.isin(idx, r["peaks"]), r["signal"][lo:i + 1], np.nan)},
                                           index=idx / fs), height=220)

        if play:
            for t_now in np.arange(t_sel, dur + 1e-9, 1.0):
                render(float(t_now)); time.sleep(0.25)
        else:
            render(t_sel)

        if st.checkbox("영상 프레임에 ROI 표시 (로컬 전용, 저장 안 함)", value=False, key="mon_frame"):
            img = frame_with_rois(stem, roi, min(int(round(t_sel * fs)), n - 1))
            if img is not None:
                st.image(img, caption="로컬 표시 전용", width="stretch")

# ---------------------------------------------------------------- 분석
with tab_ana:
    if stems:
        cc = chosen_config()
        c0, c1, c2, c3, c4 = st.columns([2, 1, 1, 1, 1])
        stem = c0.selectbox("클립", stems, format_func=label, key="ana_clip")
        roi_kind = c1.radio("ROI", ROI_KINDS, index=ROI_KINDS.index(cc["roi"]), key="ana_roi",
                            help="torso = 우리 규칙(D017), official = AIR-400 공식(D016), body = 몸 box 전체")
        bg = c2.checkbox("bg 보정", value=bool(cc["bg"]), key="ana_bg", help="배경 ROI 움직임을 최소제곱으로 빼기 (2 s 주기 잡음 제거용)")
        method = c3.radio("방식", ["fft", "peak"], index=["fft", "peak"].index(cc["method"]), key="ana_method")
        win_s = c4.select_slider("창 (s)", [10.0, 20.0, 30.0], value=float(cc["win_s"]), key="ana_win")
        roi, m, impulse = load(stem)
        fs, n = float(m["fps"]), int(m["n_frames"])
        r = analyze_clip(m, impulse, fs, n, roi_kind, bg, method, win_s)

        a, b, c, d, e = st.columns(5)
        a.metric("영상", f"{roi['modality']} · {fs:g} fps · {n / fs:.0f} s")
        b.metric("MAE (bpm)", fmt(r["rate"].get("mae_bpm")))
        c.metric("Acc@3", fmt(r["rate"].get("acc_within_3bpm"), ".0%"))
        d.metric("숨 F1", fmt(r["bm"]["f1"]))
        e.metric("경보 (감지/GT · 오경보)", f"{r['ev']['detected_events']}/{r['ev']['n_gt_events']} · {r['ev']['false_alarms']}")

        st.subheader("ROI 위치 (원본 1920x1080 좌표, 중앙값)")
        med = {}
        for k in ("body", "face", "torso", "official"):
            arr = np.array(roi[k], float)
            med[k] = np.nanmedian(arr, axis=0) if not np.isnan(arr).all() else [np.nan] * 4
        med["bg"] = roi["bg"]
        st.dataframe(pd.DataFrame(med, index=["x1", "y1", "x2", "y2"]).T.round(0), width="stretch")
        tb = np.array(roi[roi_kind], float); cen = (tb[:, :2] + tb[:, 2:]) / 2
        st.line_chart(pd.DataFrame({"center x (px)": cen[:, 0], "center y (px)": cen[:, 1]}, index=np.arange(n) / fs), height=160)
        det = roi["dets"]; rules = roi["torso_rule"]
        st.caption(f"검출 {len(det)}회 · body {np.mean([d_['body'] is not None for d_ in det]):.0%} · "
                   f"face {np.mean([d_['face'] is not None for d_ in det]):.0%} · torso 규칙(최빈) {max(set(rules), key=rules.count)} · "
                   f"bg_ok {roi['bg_ok']}")

        st.subheader("움직임 신호와 숨")
        t = np.arange(n) / fs; idx = np.arange(n)
        st.line_chart(pd.DataFrame({"band-passed motion": r["signal"],
                                    "검출한 숨": np.where(np.isin(idx, r["peaks"]), r["signal"], np.nan),
                                    "GT 숨": np.where(np.isin(idx, impulse), 0.0, np.nan)}, index=t), height=220)
        st.caption(f"검출한 숨 {len(r['peaks'])}개 / GT impulse {len(impulse)}개 · 숨 매칭 P {r['bm']['precision']:.2f} "
                   f"R {r['bm']['recall']:.2f} · 평균 시간 오차 {fmt(r['bm']['mean_abs_dt_s'])} s"
                   + (f" · bg α {r['alpha']:.2f}" if bg else ""))

        st.subheader("호흡수: 예측 vs GT")
        st.line_chart(pd.DataFrame({"GT (D012)": r["gt"], "predicted": r["pred"]}, index=r["centers"]), height=220)

        st.subheader(f"경보: {ALARM_TEXT}")
        st.line_chart(pd.DataFrame({"alarm (pred)": r["alarm_pred"].astype(float),
                                    "GT gap > 4 s": r["alarm_gt"].astype(float) * 0.9}, index=t), height=150)
        ev = r["ev"]
        st.caption(f"GT 사건 {ev['n_gt_events']} · 감지 {ev['detected_events']} · 오경보 {ev['false_alarms']} "
                   f"({fmt(ev['false_alarms_per_hour'], '.1f')}/h) · 평균 지연 {fmt(ev['mean_latency_s'])} s")

        if st.checkbox("영상 프레임에 ROI 표시 (로컬 전용, 저장 안 함)", value=False, key="ana_frame"):
            i = st.slider("프레임", 0, n - 1, n // 2, key="ana_i")
            img = frame_with_rois(stem, roi, i)
            if img is not None:
                st.image(img, caption="로컬 표시 전용", width="stretch")

# ---------------------------------------------------------------- 실험 결과
with tab_exp:
    roi_stats = read_json(METRICS / "step3_roi_stats.json")
    st.subheader("exp001 · ROI 검출 (99클립)")
    if roi_stats:
        rows = {"전체": roi_stats["all"], **roi_stats["by_modality"]}
        st.dataframe(pd.DataFrame({k: {"클립": v["n_clips"], "body 검출률": v["body_rate_mean"], "face 검출률": v["face_rate_mean"],
                                       "torso fallback": v["frac_fallback_mean"], "jitter 평활 (px)": v["jitter_smooth_px_median"],
                                       "bg_ok": v["bg_ok"]} for k, v in rows.items()}).T.round(3), width="stretch")
        st.caption("육안 검수는 미실시 — 검출률·jitter 수치로만 평가")
    else:
        st.info("step3_roi_stats.json 없음")

    res = read_json(METRICS / "step4_rr_results.json")
    st.subheader("exp002~005 · 호흡수 실험 (dev S01~S04, 피험자 평균)")
    if res:
        st.caption(f"고른 설정: {res['chosen']}  · 한 번에 변수 하나, 앞 실험에서 고른 값을 다음 실험에 사용")
        for exp_id in ("exp002_roi", "exp003_bg", "exp004_method", "exp005_window"):
            if exp_id not in res:
                continue
            e = res[exp_id]
            tbl = {}
            for val, row in e["rows"].items():
                al = row["all"]; bm = row["by_modality"]
                tbl[val] = {"피험자 평균 MAE": row["subject_mean_mae"], "± SD": row["subject_sd_mae"],
                            "Acc@3": al["acc_within_3bpm"], "IR MAE": bm.get("IR", {}).get("mae_bpm"),
                            "RGB MAE": bm.get("RGB", {}).get("mae_bpm"), "숨 F1": al["breath_f1"]}
            st.markdown(f"**{exp_id}** — `{e['variable']}` → 선택 **{e['chosen']}**")
            st.dataframe(pd.DataFrame(tbl).T.round(3), width="stretch")
    else:
        st.info("`python experiments/exp002_rr_experiments.py` 실행 전")

    test = read_json(METRICS / "step4_test_S05.json")
    st.subheader("최종 test · air125/S05 (1회 평가)")
    if test:
        al = test["all"]
        a, b, c, d = st.columns(4)
        a.metric("MAE (bpm)", fmt(al["mae_bpm"])); b.metric("Acc@3", fmt(al["acc_within_3bpm"], ".0%"))
        c.metric("숨 F1", fmt(al["breath_f1"])); d.metric("오경보/h", fmt(al["alarm_false_per_hour"], ".1f"))
        st.dataframe(pd.DataFrame({k: {"MAE": v["mae_bpm"], "Acc@3": v["acc_within_3bpm"], "숨 F1": v["breath_f1"]}
                                   for k, v in test["by_modality"].items()}).T.round(3), width="stretch")
    else:
        st.info("`python experiments/exp002_rr_experiments.py --final` 실행 전")

    figs = sorted(FIGS.glob("sig_step4_*.png")) + sorted(FIGS.glob("sig_step5_*.png"))
    if figs:
        st.subheader("신호 그래프 (프레임 없음)")
        for f in figs:
            st.image(str(f), caption=f.name, width="stretch")
