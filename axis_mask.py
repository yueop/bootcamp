"""좌심실 장축을 마스크로 만들어 영상 위에 그린다. 장축은 simpson.py에서 가져온다."""
import numpy as np

from simpson import long_axis

AXIS_COLOR = (255, 225, 0)   # 장축: 노랑


def axis_mask(mask, spacing, r=2):
    """장축이 지나가는 픽셀만 True인 마스크 (선 두께 약 2r픽셀). 마스크 밖으로는 나가지 않는다."""
    sx, sy = spacing
    center, axis, _ = long_axis(mask, spacing)
    pts = np.moveaxis(np.indices(mask.shape), 0, -1) * [sy, sx] - center
    across = np.abs(pts @ np.array([-axis[1], axis[0]]))   # 장축에서 떨어진 거리
    return mask & (across <= r * min(sx, sy))


def draw_axis(image, mask, spacing, r=2, alpha=1.0):
    """영상 맨 위에 장축을 그린다. alpha가 작을수록 투명하다. 마스크가 비었으면 그대로 돌려준다."""
    if not mask.any():
        return image
    out = image.copy()
    line = axis_mask(mask, spacing, r)
    out[line] = out[line] * (1 - alpha) + np.array(AXIS_COLOR) * alpha
    return out


if __name__ == "__main__":
    # 확인: 세로로 긴 직사각형의 장축은 가운데 세로선이어야 한다
    m = np.zeros((100, 80), bool)
    m[20:81, 30:51] = True
    ys, xs = np.nonzero(axis_mask(m, (0.3, 0.3)))
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (20, 80, 38, 42)
    # 확인: 아래쪽 경계가 비스듬해도 선이 마스크 밖으로 나가지 않아야 한다
    m[60:81] &= np.arange(80) < 110 - np.arange(60, 81)[:, None]
    line = axis_mask(m, (0.3, 0.3))
    assert line.any() and not (line & ~m).any()
    print("확인 완료")
