"""ROI 규칙 검증: 합성 box로 정답을 손으로 계산 (torch/ultralytics 없이 통과해야 함)."""
import numpy as np
import pytest

from ism.detection.roi import (background_roi, box_overlap_area, head_direction, is_full_frame, official_roi,
                               rot_box_to_orig, smooth_track, torso_roi)

SHAPE = (1080, 1920)                         # (H, W)
PORTRAIT = [600, 200, 1000, 1000]            # w 400, h 800, 중심 (800, 600)
LANDSCAPE = [400, 300, 1200, 700]            # w 800, h 400, 중심 (800, 500)


# ---------------- torso_roi: 머리 방향 4가지 ----------------
def test_torso_head_up():
    box, rule = torso_roi(PORTRAIT, [720, 220, 880, 380], SHAPE)
    # 목 = face.y2 = 380, 남은 길이 620 → 앞 60% = 372 → y 380~752, 폭 400·0.7 = 280 → x 660~940
    assert rule == "face-up" and box.tolist() == pytest.approx([660, 380, 940, 752])


def test_torso_head_down():
    box, rule = torso_roi(PORTRAIT, [720, 820, 880, 980], SHAPE)
    # 목 = face.y1 = 820, 남은 길이 820−200 = 620 → y 448~820
    assert rule == "face-down" and box.tolist() == pytest.approx([660, 448, 940, 820])


def test_torso_head_left():
    box, rule = torso_roi(LANDSCAPE, [420, 420, 560, 580], SHAPE)
    # 목 = face.x2 = 560, 남은 길이 640 → x 560~944, 높이 400·0.7 = 280 → y 360~640
    assert rule == "face-left" and box.tolist() == pytest.approx([560, 360, 944, 640])


def test_torso_head_right():
    box, rule = torso_roi(LANDSCAPE, [1040, 420, 1180, 580], SHAPE)
    assert rule == "face-right" and box.tolist() == pytest.approx([656, 360, 1040, 640])


def test_torso_no_face_and_face_covering_body():
    box, rule = torso_roi(PORTRAIT, None, SHAPE)
    assert rule == "fallback" and box.tolist() == pytest.approx([700, 400, 900, 800])   # 가운데 50%×50%
    # 얼굴 box가 몸 대부분을 덮어 남은 길이 < 20% → fallback
    box, rule = torso_roi(PORTRAIT, [600, 200, 1000, 900], SHAPE)
    assert rule == "fallback"


def test_torso_box_at_frame_edge_is_clipped():
    body = [1700, 700, 2100, 1200]            # 검출 box가 화면 밖으로 나간 경우
    box, _ = torso_roi(body, [1820, 1050, 1980, 1190], SHAPE)   # 머리 아래
    assert 0 <= box[0] < box[2] <= SHAPE[1] and 0 <= box[1] < box[3] <= SHAPE[0]


def test_head_direction():
    assert head_direction(PORTRAIT, [790, 210, 810, 230]) == "up"
    assert head_direction(LANDSCAPE, [1150, 480, 1190, 520]) == "right"


# ---------------- official_roi: AIR-400 공식 코드와 같은지 ----------------
def _official_reference(body_xywh, face_xywh, W, H, alpha=0.2):
    """AIR-400 processors/pre_processor.py `_derive_chest_box` 그대로 (xywh, MIT)."""
    bx, by, bw, bh = body_xywh
    bcx, bcy = bx + bw / 2.0, by + bh / 2.0
    fx, fy, fw, fh = face_xywh
    fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
    if bw >= bh:
        chest_cy = bcy; chest_cx = bcx + (fcx - bcx) * alpha
    else:
        chest_cx = bcx; chest_cy = bcy + (fcy - bcy) * alpha
    side = max(1.0, min(bw, bh))
    x = chest_cx - side / 2.0; y = chest_cy - side / 2.0
    x = max(bx, min(x, bx + bw - side)); y = max(by, min(y, by + bh - side))
    x = max(0.0, min(x, W - side)); y = max(0.0, min(y, H - side))
    return [x, y, side, side]


def _xywh(b):
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def test_official_known_values():
    # 세로 몸, 얼굴 위(중심 y 300): cy = 600 + (300−600)·0.2 = 540, 한 변 400
    assert official_roi(PORTRAIT, [720, 220, 880, 380], SHAPE).tolist() == pytest.approx([600, 340, 1000, 740])
    assert official_roi(PORTRAIT, None, SHAPE).tolist() == pytest.approx([600, 400, 1000, 800])   # 얼굴 없음 → 이동 0
    # 가로 몸, 얼굴 왼쪽(중심 x 490): cx = 800 − 62 = 738
    assert official_roi(LANDSCAPE, [420, 420, 560, 580], SHAPE).tolist() == pytest.approx([538, 300, 938, 700])


def test_official_matches_reference_random():
    rng = np.random.default_rng(0)
    H, W = SHAPE
    for _ in range(300):
        x1, y1 = rng.uniform(0, W - 50), rng.uniform(0, H - 50)
        body = [x1, y1, rng.uniform(x1 + 20, W), rng.uniform(y1 + 20, H)]
        fx, fy = rng.uniform(0, W - 20), rng.uniform(0, H - 20)
        face = [fx, fy, fx + rng.uniform(5, 200), fy + rng.uniform(5, 200)]
        ours = official_roi(body, face, SHAPE)
        ref = _official_reference(_xywh(body), _xywh(face), W, H)
        assert _xywh(ours) == pytest.approx(ref)


# ---------------- background_roi ----------------
def test_background_picks_widest_free_side():
    bg, ok = background_roi(PORTRAIT, (280, 372), SHAPE)
    # 빈 공간: 왼 600, 오 920, 위 200, 아래 80 → 오른쪽, 빈 공간 가운데 x = (1000+1920)/2 = 1460, y는 몸 중심
    assert ok and bg.tolist() == pytest.approx([1320, 414, 1600, 786])
    assert box_overlap_area(bg, PORTRAIT) == 0


def test_background_no_room_falls_back_to_corner():
    body = [10, 10, 1910, 1070]
    bg, ok = background_roi(body, (300, 300), SHAPE)
    assert not ok
    assert 0 <= bg[0] and bg[2] <= SHAPE[1] and 0 <= bg[1] and bg[3] <= SHAPE[0]


def test_background_vertical_side_and_edge_clamp():
    body = [0, 0, 1920, 400]                  # 화면 위쪽 전체 폭 → 아래만 비어 있음
    bg, ok = background_roi(body, (500, 200), SHAPE)
    assert ok and bg[1] >= 400 and bg[3] <= SHAPE[0] and bg[0] >= 0 and bg[2] <= SHAPE[1]


# ---------------- smooth_track ----------------
def test_smooth_track_median_and_interp():
    t = [0, 10, 20, 30, 40]
    base = np.array([100, 100, 200, 200], float)
    boxes = [base, base, base + 500, [np.nan] * 4, base]     # 20에서 튀는 값, 30에서 실패
    out, valid = smooth_track(t, boxes, 50, median_k=3)
    # 유효 시점 [0,10,20,40]에 창 3 median → 튄 값 제거 → 전 구간 base
    assert np.allclose(out, base)
    assert valid[30] == False and valid[0] and valid[49]


def test_smooth_track_interpolates_motion_and_handles_all_missing():
    out, _ = smooth_track([0, 10], [[0, 0, 10, 10], [10, 0, 20, 10]], 11, median_k=1)
    assert out[5].tolist() == pytest.approx([5, 0, 15, 10])
    out, valid = smooth_track([0, 10], [[np.nan] * 4] * 2, 11)
    assert np.isnan(out).all() and not valid.any()


# ---------------- 회전 box 역변환, 전체 화면 box ----------------
@pytest.mark.parametrize("ang,rot_box", [
    (90, [1079 - 400, 100, 1079 - 200, 300]),       # cw: xr = H−1−y, yr = x
    (180, [1919 - 300, 1079 - 400, 1919 - 100, 1079 - 200]),
    (270, [200, 1919 - 300, 400, 1919 - 100]),      # ccw: xr = y, yr = W−1−x
])
def test_rot_box_roundtrip(ang, rot_box):
    assert rot_box_to_orig(rot_box, ang, SHAPE).tolist() == pytest.approx([100, 200, 300, 400])


def test_is_full_frame():
    assert is_full_frame([0, 0, 1915, 1075], SHAPE)
    assert not is_full_frame(PORTRAIT, SHAPE)
