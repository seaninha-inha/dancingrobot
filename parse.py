"""
parse.py : 입력 담당 — MediaPipe CSV를 읽어서 리타게팅에 필요한 값으로 정리한다.

retarget.py는 read_mediapipe()의 반환값만 쓴다. 입력 방식을 바꿀 때는 이 반환 형식만 지키면 된다.
  times : (F,)                  각 프레임 시간 (초)
  pts   : {관절 이름: (F, 3)}    world 좌표 (m, 골반 가운데가 원점, y가 아래), 스무딩 끝난 값
  track : (hip, foot_y)         카메라 기준 몸 전체 이동 (m) — camera_track() 참고
"""
import csv
import numpy as np
from scipy.ndimage import gaussian_filter1d

SIGMA_HIDDEN = 6.0   # 가려진 관절의 스무딩 세기 (프레임). 일부러 가린 테스트에서 3, 6, 10 중 가장 안정적
VIS_FULL = 0.7       # visibility가 이 값 이상이면 기본 스무딩만, 낮을수록 SIGMA_HIDDEN 쪽으로 섞음
VIS_OK = 0.5         # visibility가 이 값 미만이면 "가려진" 점 (화면 배율 계산에서 제외)
SIGMA_DEPTH = 5.0    # 골반 깊이(hip_center_depth) 스무딩 세기 (프레임)
FEET = ["LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"]


def read_mediapipe(path, sigma):
    """CSV 경로 -> (times, pts, track). sigma = 기본 스무딩 세기 (0이면 스무딩 안 함)."""
    times, pts, img, vis, depth = load_landmarks(path, sigma)
    return times, pts, camera_track(pts, img, vis, depth)


def load_landmarks(path, sigma):
    """한 줄 = (프레임, 관절 하나) 인 CSV를 {관절 이름: (F, ...) 배열} 형태로 바꾸고 떨림을 줄인다.

    가려진 관절 : 몸을 돌리면 MediaPipe는 가려진 팔의 좌표를 "추측"해서 낸다 (visibility가 낮음).
    버리고 앞뒤로 보간하면 오래 가려진 구간에서 팔이 멈추거나 미끄러져서, 추측값을 쓰되
    잘 보이는 정도(visibility)에 따라 약한 스무딩(sigma)과 강한 스무딩(SIGMA_HIDDEN)을 섞는다.
    """
    with open(path, encoding="utf-8-sig") as f:          # utf-8-sig : 파일 앞의 BOM 제거
        rows = [r for r in csv.DictReader(f) if r.get("world_x", "") != ""]   # 사람을 한 번도 못 잡은 앞쪽 프레임은 좌표가 비어 있음
    has_depth = all(r.get("hip_center_depth", "") != "" for r in rows)       # 깊이 없는 CSV (웹캠, total_pipeline.py 최종본)도 받음

    frames = sorted({int(r["frame"]) for r in rows})
    idx = {fr: i for i, fr in enumerate(frames)}
    names = sorted({r["joint"] for r in rows})
    F = len(frames)
    pts = {n: np.full((F, 3), np.nan) for n in names}    # world 좌표 (m)
    img = {n: np.full((F, 2), np.nan) for n in names}    # 화면 좌표 (0~1)
    vis = {n: np.zeros(F) for n in names}                # visibility (0~1)
    times = np.zeros(F)                                  # 시간 (초)
    depth = np.zeros(F) if has_depth else None           # 골반까지 깊이 (m), 없으면 None

    for r in rows:
        i, n = idx[int(r["frame"])], r["joint"]
        times[i] = float(r["time_sec"])
        pts[n][i] = [float(r["world_x"]), float(r["world_y"]), float(r["world_z"])]
        img[n][i] = [float(r["x_norm"]), float(r["y_norm"])]
        vis[n][i] = float(r["visibility"])
        if has_depth:
            depth[i] = float(r["hip_center_depth"])

    if sigma > 0:
        for n in names:
            c = np.clip(vis[n] / VIS_FULL, 0.0, 1.0)[:, None]
            pts[n] = (c * gaussian_filter1d(pts[n], sigma, axis=0, mode="nearest")
                      + (1 - c) * gaussian_filter1d(pts[n], SIGMA_HIDDEN, axis=0, mode="nearest"))
            img[n] = gaussian_filter1d(img[n], sigma, axis=0, mode="nearest")

    hidden = sum((v < VIS_OK).sum() for v in vis.values())
    print(f"[가려짐] visibility < {VIS_OK} 인 값 {hidden}개 ({hidden / (F * len(names)) * 100:.1f}%) -> 강하게 스무딩해서 사용")
    return times, pts, img, vis, depth


def camera_track(pts, img, vis, depth):
    """사람 몸 전체가 카메라 앞에서 움직인 거리 (m).

    world 좌표는 항상 골반 가운데가 원점이라 몸 전체의 이동이 없다. 그래서 화면 좌표(0~1)와 깊이로 구한다.
    깊이가 없으면(depth=None) 화면 배율을 영상 전체 중앙값 하나로 두고 앞뒤 이동(z)은 0으로 둔다.
    화면 1칸이 몇 m인지(a, c)는 같은 프레임의 world 좌표와 직선 맞춤으로 구하고,
    원근 때문에 a는 깊이에 비례한다고 보고 "a / 깊이"의 중앙값 하나만 쓴다. c / a = 영상 세로/가로 비율.

    반환 (카메라 기준: x 오른쪽, y 아래, z 카메라에서 멀어지는 쪽)
      hip    : (F, 3) 골반 가운데 위치
      foot_y : (F,)   가장 낮은 발의 y (점프 판단용, 클수록 아래)
    """
    names = list(pts)
    F = len(img[names[0]])
    a, c = np.zeros(F), np.zeros(F)
    for f in range(F):
        ok = [n for n in names if vis[n][f] >= VIS_OK] or names   # 배율은 잘 보이는 점으로만 구함
        a[f] = np.polyfit([img[n][f, 0] for n in ok], [pts[n][f, 0] for n in ok], 1)[0]
        c[f] = np.polyfit([img[n][f, 1] for n in ok], [pts[n][f, 1] for n in ok], 1)[0]
    aspect = np.median(c / a)

    if depth is None:
        z = np.zeros(F)
        a = np.full(F, np.median(a))
        print("[이동] 깊이 컬럼 없음 -> 앞뒤 이동 없이 좌우 이동과 높이만 씀")
    else:
        z = gaussian_filter1d(depth, SIGMA_DEPTH, mode="nearest")    # 깊이 추정값은 많이 흔들려서 강하게 스무딩
        a = np.median(a / z) * z
    c_fixed = np.median(a * aspect)

    # 세로(y)는 깊이를 곱하지 않은 고정 배율을 쓴다. 깊이를 곱하면 깊이 노이즈가 그대로 발 높이 떨림이 되어
    # 점프로 잘못 판단된다 (sample2에서 발 높이와 깊이의 상관계수 0.9). 골반도 발과 같은 기준이어야 한다.
    hip_img = (img["LEFT_HIP"] + img["RIGHT_HIP"]) / 2
    hip = np.stack([(hip_img[:, 0] - 0.5) * a, (hip_img[:, 1] - 0.5) * c_fixed, z], axis=1)
    foot_y = np.max([(img[n][:, 1] - 0.5) * c_fixed for n in FEET], axis=0)
    print(f"[이동] 영상 세로/가로 = {aspect:.2f}, 화면 폭 = 약 {np.median(a):.2f} m")
    return hip, foot_y