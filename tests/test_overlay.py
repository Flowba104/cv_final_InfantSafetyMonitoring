"""ism.viz.overlay 검증 (합성 이미지, 화면으로 보지 않고 픽셀 값으로 확인)."""
import cv2
import numpy as np

from ism.viz.overlay import (COLORS, blur_box, draw_boxes, draw_flow_arrows, flow_in_box, flow_to_hsv_rgb, paste_patch,
                             scale_box)

H, W = 270, 480


def _textured(seed=0):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur((rng.random((H, W)) * 255).astype(np.uint8), (5, 5), 0)
    return g, cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def test_scale_box_handles_none_and_nan():
    assert np.allclose(scale_box([100, 200, 300, 400], 0.25), [25, 50, 75, 100])
    assert scale_box(None, 0.25) is None
    assert scale_box([np.nan] * 4, 0.25) is None


def test_draw_boxes_colors_edges_and_keeps_input():
    img = np.zeros((H, W, 3), np.uint8)
    out = draw_boxes(img, {"body": [10, 10, 200, 200], "face": None, "torso": [50, 60, 150, 160], "bg": [300, 20, 400, 100]})
    assert img.sum() == 0                                  # 입력은 그대로
    assert tuple(out[100, 10]) == COLORS["body"]           # 왼쪽 변
    assert tuple(out[100, 50]) == COLORS["torso"]
    assert tuple(out[60, 300]) == COLORS["bg"]
    assert out[100, 100].sum() == 0                        # 박스 안쪽은 안 칠함


def test_blur_box_changes_only_expanded_face_region():
    _, img = _textured()
    out = blur_box(img, [200, 100, 240, 140], expand=0.25)
    region = (slice(90, 150), slice(190, 250))
    assert np.abs(out[region].astype(int) - img[region]).mean() > 5     # 블러됨
    assert np.std(out[region]) < 0.6 * np.std(img[region])              # 고주파가 사라짐
    assert np.array_equal(out[:80], img[:80]) and np.array_equal(out[:, :180], img[:, :180])
    assert np.array_equal(blur_box(img, None), img)


def test_flow_in_box_recovers_shift_and_colors():
    g0, _ = _textured(1)
    M = np.float32([[1, 0, 0], [0, 1, 2]])                 # 아래로 2 px
    g1 = cv2.warpAffine(g0, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    box = [150, 80, 330, 200]
    fl = flow_in_box(g0, g1, box)
    assert fl.shape == (120, 180, 2)
    inner = fl[20:-20, 20:-20]
    assert abs(np.median(inner[..., 1]) - 2.0) < 0.3 and abs(np.median(inner[..., 0])) < 0.3
    rgb = flow_to_hsv_rgb(fl)
    assert rgb.shape == (120, 180, 3) and rgb.dtype == np.uint8 and rgb[20:-20, 20:-20].max() > 200
    assert flow_in_box(g0, g1, [0, 0, 5, 5]) is None and flow_in_box(g0, g1, None) is None


def test_hsv_zero_flow_is_black_and_paste_and_arrows():
    z = np.zeros((40, 60, 2), np.float32)
    assert flow_to_hsv_rgb(z).max() == 0
    img = np.full((H, W, 3), 100, np.uint8)
    patch = np.full((40, 60, 3), 200, np.uint8)
    out = paste_patch(img, patch, [10, 20, 70, 60], alpha=0.5)
    assert tuple(out[30, 30]) == (150, 150, 150) and tuple(out[100, 100]) == (100, 100, 100)
    fl = np.zeros((40, 60, 2), np.float32); fl[..., 1] = 0.05            # 호흡 수준의 작은 아래 방향 움직임
    arr, gain = draw_flow_arrows(img, fl, [10, 20, 70, 60], step=8)
    assert gain > 100 and (arr != img).any()
    assert np.array_equal(draw_flow_arrows(img, None, [10, 20, 70, 60])[0], img)
