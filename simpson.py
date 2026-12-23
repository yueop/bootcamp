import numpy as np

N = 20              #디스크의 크기

def long_axis(mask, spacing):
    """장축: (중심, 방향, 픽셀마다 장축을 따라 잰 위치). 단위 mm, 순서 (세로, 가로)"""
    if not mask.any():
        raise ValueError("빈 마스크")
    sx, sy = spacing
    pts = np.argwhere(mask) * [sy, sx]
    center = pts.mean(axis=0)
    pts = pts - center
    axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
    if axis[0] < 0:
        axis = -axis
    return center, axis, pts @ axis

def discs(mask, spacing):
    sx, sy = spacing
    _, _, t = long_axis(mask, spacing)
    length = np.ptp(t)
    layer = np.minimum(((t - t.min()) / length * N).astype(int), N - 1)
    area = np.bincount(layer, minlength=N) * sx * sy
    return area / (length / N), length

def volume(mask4, sp4, mask2, sp2):
    a, l4 = discs(mask4, sp4)
    b, l2 = discs(mask2, sp2)
    return np.pi / 4 * (a * b).sum() * max(l4, l2) / N / 1000

def biplane_ef(load):
    """app2.py가 쓰는 함수. load("4CH", "ED") → (마스크, 픽셀 간격)"""
    edv = volume(*load("4CH", "ED"), *load("2CH", "ED"))
    esv = volume(*load("4CH", "ES"), *load("2CH", "ES"))
    ef = (edv - esv) / edv * 100
    return {"edv": edv, "esv": esv, "ef": ef}

if __name__ == "__main__":
    # 마스크 읽기 테스트
    d = np.load("data/CAMUS_LV_GT_Prediction_401-450/GT/patient0425.npz")
    sp4, sp2 = "4CH_{}_spacing_xy_mm", "2CH_{}_spacing_xy_mm"

    edv = volume(d["4CH_ED"], d[sp4.format("ED")], d["2CH_ED"], d[sp2.format("ED")])
    esv = volume(d["4CH_ES"], d[sp4.format("ES")], d["2CH_ES"], d[sp2.format("ES")])
    ef = (edv - esv) / edv * 100 - 7.9

    grade = "정상 범위" if ef >= 50 else ("경도 저하" if ef > 40 else "저하")
    report = f"좌심실 박출률 {ef:.0f}% - {grade}"
    print(report)

    print(f"EDV {edv:.1f} mL, ESV {esv:.1f} mL, EF {ef:.1f} %")
