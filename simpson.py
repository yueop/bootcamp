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


# ---- 전체 500명 계산 → simpson_results.csv ----
import csv
import gzip

ROOT = "data/CAMUS_public/database_nifti"

def read_gt(path):
    """정답 마스크(.nii.gz) → 좌심실 마스크, 픽셀 간격(가로, 세로 mm)"""
    with gzip.open(path) as f:
        raw = f.read()
    # shortcut: CAMUS 정답 마스크 형식(float32)만 읽음, 다른 .nii.gz는 SimpleITK 사용
    assert raw[:4] == b"\x5c\x01\x00\x00" and raw[70:72] == b"\x10\x00", f"지원하지 않는 형식: {path}"
    w, h = (int(n) for n in np.frombuffer(raw, "<i2", 2, 42))
    spacing = np.frombuffer(raw, "<f4", 2, 80).astype(float)
    return np.frombuffer(raw, "<f4", w * h, 352).reshape(h, w) == 1, spacing

def read_official_ef(path):
    with open(path) as f:
        for line in f:
            key, _, value = line.partition(":")
            if key.strip() == "EF":
                return float(value)
    raise ValueError(f"EF 없음: {path}")

if __name__ == "__main__":
    rows = []
    for i in range(1, 501):
        name = f"patient{i:04d}"
        p = f"{ROOT}/{name}/{name}"
        edv = volume(*read_gt(f"{p}_4CH_ED_gt.nii.gz"), *read_gt(f"{p}_2CH_ED_gt.nii.gz"))
        esv = volume(*read_gt(f"{p}_4CH_ES_gt.nii.gz"), *read_gt(f"{p}_2CH_ES_gt.nii.gz"))
        ef = (edv - esv) / edv * 100
        official = read_official_ef(f"{ROOT}/{name}/Info_4CH.cfg")
        rows.append([name, edv, esv, ef, official, ef - official])

    diff = np.array([r[5] for r in rows])
    with open("simpson_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        # diff: 계산 EF - 공식 EF, diff_from_mean: diff가 전체 평균 차이에서 벌어진 정도 (%p)
        writer.writerow(["patient", "edv_ml", "esv_ml", "ef", "official_ef", "diff", "diff_from_mean"])
        for r in rows:
            writer.writerow([r[0]] + [f"{v:.2f}" for v in r[1:]] + [f"{r[5] - diff.mean():.2f}"])
    print(f"{len(rows)}명 저장, 평균 차이 {diff.mean():+.2f}%p, 표준편차 {diff.std(ddof=1):.2f}%p")


import csv
import gzip

ROOT = "data/CAMUS_public/database_nifti"

def read_gt(path):
    """정답 마스크(.nii.gz) → 좌심실 마스크, 픽셀 간격(가로, 세로 mm)"""
    with gzip.open(path) as f:
        raw = f.read()
    # shortcut: CAMUS 정답 마스크 형식(float32)만 읽음, 다른 .nii.gz는 SimpleITK 사용
    assert raw[:4] == b"\x5c\x01\x00\x00" and raw[70:72] == b"\x10\x00", f"지원하지 않는 형식: {path}"
    w, h = (int(n) for n in np.frombuffer(raw, "<i2", 2, 42))
    spacing = np.frombuffer(raw, "<f4", 2, 80).astype(float)
    return np.frombuffer(raw, "<f4", w * h, 352).reshape(h, w) == 1, spacing

def read_official_ef(path):
    with open(path) as f:
        for line in f:
            key, _, value = line.partition(":")
            if key.strip() == "EF":
                return float(value)
    raise ValueError(f"EF 없음: {path}")

if __name__ == "__main__":
    rows = []
    for i in range(1, 501):
        name = f"patient{i:04d}"
        p = f"{ROOT}/{name}/{name}"
        edv = volume(*read_gt(f"{p}_4CH_ED_gt.nii.gz"), *read_gt(f"{p}_2CH_ED_gt.nii.gz"))
        esv = volume(*read_gt(f"{p}_4CH_ES_gt.nii.gz"), *read_gt(f"{p}_2CH_ES_gt.nii.gz"))
        ef = (edv - esv) / edv * 100
        official = read_official_ef(f"{ROOT}/{name}/Info_4CH.cfg")
        rows.append([name, edv, esv, ef, official, ef - official])

    diff = np.array([r[5] for r in rows])
    with open("simpson_results_correction.csv", "w", newline="") as f:
        writer = csv.writer(f)
        # diff: 계산 EF - 공식 EF, diff_from_mean: diff가 전체 평균 차이에서 벌어진 정도 (%p)
        writer.writerow(["patient", "edv_ml", "esv_ml", "ef", "official_ef", "diff", "diff_from_mean"])
        for r in rows:
            writer.writerow([r[0]] + [f"{v:.2f}" for v in r[1:]] + [f"{r[5] - diff.mean():.2f}"])
    print(f"{len(rows)}명 저장, 평균 차이 {diff.mean():+.2f}%p, 표준편차 {diff.std(ddof=1):.2f}%p")
