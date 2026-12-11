"""영유아 호흡 움직임 모니터링 데모 (Step 4 뼈대, #13). 학술·기술 검증용 프로토타입이며 의료기기가 아니다.

    streamlit run app/streamlit_app.py

캐시만 읽는다 (계산은 미리): <cache>/roi/*.json (exp001), <cache>/motion/*.npz (scripts/extract_motion.py), AIR-125 HDF5 GT.
- ROI 위치: box 좌표 표 + 시간에 따른 torso 중심 이동
- 신호: 대역통과 움직임 신호, 검출한 숨(피크), GT impulse
- 호흡수: 예측 vs GT (D012), 지표 (rate_errors, breath_matching)
- 경보: 숨 간격 > 4 s ("호흡 움직임 신호 약화 의심" 표시, 진단 아님)
- 영상 프레임 + ROI 표시는 체크박스로만 켠다 (로컬 화면 전용, 저장·업로드 안 함, AGENTS.md §6)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ism.config import load_config
from ism.io.air import load_gt
from ism.respiration.rr import analyze_clip

st.set_page_config(page_title="Infant respiration motion (prototype)", layout="wide")
cfg = load_config()
CACHE = Path(cfg["paths"]["cache"]); ROOT_V = Path(cfg["paths"]["air125"]) / "AIR_125"
ROI_KINDS = ["torso", "official", "body"]


@st.cache_data
def clip_list() -> list[str]:
    return [p.stem for p in sorted((CACHE / "motion").glob("air125_*.npz"))]


@st.cache_data
def load(stem: str):
    _, s, c = stem.split("_")
    roi = json.loads((CACHE / "roi" / f"{stem}.json").read_text(encoding="utf-8"))
    m = dict(np.load(CACHE / "motion" / f"{stem}.npz"))
    imp, resp, _ = load_gt(ROOT_V / s / f"{c}.hdf5")
    return roi, m, np.flatnonzero(imp)


st.title("영유아 호흡 움직임 모니터링 — 프로토타입")
st.caption("학술·기술 검증용. 의료기기가 아니며 질식·무호흡을 진단하지 않는다. 경보는 '호흡 움직임 신호 약화 의심' 표시다.")

stems = clip_list()
if not stems:
    st.warning("움직임 캐시가 없습니다. `python experiments/exp001_roi_detection.py` → `python scripts/extract_motion.py` 를 먼저 실행하세요.")
    st.stop()

with st.sidebar:
    stem = st.selectbox("클립", stems, format_func=lambda s: s.replace("air125_", "").replace("_", "/"))
    roi_kind = st.radio("ROI", ROI_KINDS, index=0, help="torso = 우리 규칙(D017), official = AIR-400 공식(D016), body = 몸 box 전체")
    bg = st.checkbox("배경 신호 빼기 (bg 보정)", value=False)
    method = st.radio("호흡수 방식", ["fft", "peak"], index=0)
    win_s = st.select_slider("창 길이 (s)", [10.0, 20.0, 30.0], value=30.0)
    show_frame = st.checkbox("영상 프레임에 ROI 표시 (로컬 전용)", value=False)

roi, m, impulse = load(stem)
fs, n = float(m["fps"]), int(m["n_frames"])
r = analyze_clip(m, impulse, fs, n, roi_kind, bg, method, win_s)

c1, c2, c3, c4 = st.columns(4)
c1.metric("영상", f"{roi['modality']} · {fs:g} fps · {n / fs:.0f} s")
c2.metric("MAE (bpm)", f"{r['rate'].get('mae_bpm', float('nan')):.2f}")
c3.metric("Acc@3", f"{r['rate'].get('acc_within_3bpm', float('nan')):.0%}")
c4.metric("숨 F1", f"{r['bm']['f1']:.2f}")

st.subheader("ROI 위치")
names = ["body", "face", "torso", "official"]
med = {k: np.nanmedian(np.array(roi[k], float), axis=0) if not np.isnan(np.array(roi[k], float)).all() else [np.nan] * 4 for k in names}
med["bg"] = roi["bg"]
st.dataframe(pd.DataFrame(med, index=["x1", "y1", "x2", "y2"]).T.round(0), use_container_width=True)
tb = np.array(roi[roi_kind], float); cen = (tb[:, :2] + tb[:, 2:]) / 2
st.line_chart(pd.DataFrame({"center x (px)": cen[:, 0], "center y (px)": cen[:, 1]}, index=np.arange(n) / fs), height=180)
det = roi["dets"]
st.caption(f"검출 {len(det)}회 · body {np.mean([d['body'] is not None for d in det]):.0%} · "
           f"face {np.mean([d['face'] is not None for d in det]):.0%} · torso 규칙 {max(set(roi['torso_rule']), key=roi['torso_rule'].count)} · bg_ok {roi['bg_ok']}")

if show_frame:
    import cv2
    i = st.slider("프레임", 0, n - 1, n // 2)
    cap = cv2.VideoCapture(str(ROOT_V / stem.split("_")[1] / f"{stem.split('_')[2]}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read(); cap.release()
    if ok:
        col = {"body": (80, 200, 80), "face": (60, 60, 230), "torso": (230, 140, 40), "official": (40, 200, 230)}
        for k, cc in col.items():
            b = roi[k][i]
            if b and not np.isnan(b).any():
                cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), cc, 5)
        b = roi["bg"]; cv2.rectangle(fr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 4)
        st.image(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), caption="로컬 표시 전용 (저장하지 않음)", use_container_width=True)

st.subheader("움직임 신호와 숨")
t = np.arange(n) / fs
sig = pd.DataFrame({"band-passed motion": r["signal"]}, index=t)
st.line_chart(sig, height=200)
st.caption(f"검출한 숨 {len(r['peaks'])}개 / GT impulse {len(impulse)}개 · 숨 매칭 P {r['bm']['precision']:.2f} R {r['bm']['recall']:.2f} "
           f"· 평균 시간 오차 {r['bm']['mean_abs_dt_s']:.2f} s" + (f" · bg α {r['alpha']:.2f}" if bg else ""))

st.subheader("호흡수: 예측 vs GT")
st.line_chart(pd.DataFrame({"GT (D012)": r["gt"], "predicted": r["pred"]}, index=r["centers"]), height=220)

st.subheader("경보: 숨 간격 > 4 s (호흡 움직임 신호 약화 의심)")
st.line_chart(pd.DataFrame({"alarm (pred)": r["alarm_pred"].astype(float), "GT gap > 4 s": r["alarm_gt"].astype(float) * 0.9}, index=t),
              height=150)
ev = r["ev"]
st.caption(f"GT 사건 {ev['n_gt_events']} · 감지 {ev['detected_events']} · 오경보 {ev['false_alarms']} "
           f"({ev['false_alarms_per_hour']:.1f}/h)")
