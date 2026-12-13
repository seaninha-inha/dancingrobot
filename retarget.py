"""
retarget.py : MediaPipe 사람 좌표 -> Booster K1 관절각 변환 후 바로 재생 (실행 파일)

방법 : 공식으로 관절각을 구하지 않고, 로봇 모델에 각도를 넣어 본 뒤 로봇 팔다리 방향이
       사람 팔다리 방향과 같아지도록 각도를 최적화한다 (scipy least_squares).
       모든 프레임을 먼저 변환한 뒤 재생한다 (재생 속도가 일정하고, 앞뒤 프레임을 쓰는 스무딩이 가능).

처리 순서
  1) 프레임마다 팔다리 방향 맞추기 (팔은 손 위치도 같이 맞춤)          -> convert
  2) 팔 관절이 한 프레임에 크게 튄 곳을 앞뒤 프레임에 나눠서 부드럽게     -> smooth_jumps
  3) 팔 관절각 떨림 줄이기                                              -> smooth_arms
  4) 바닥을 디딘 발이 미끄러지거나 돌아가지 않게 몸통 위치 / 다리 고치기  -> foot_lock
  5) 실제 K1 관절 속도 한계보다 빠른 곳 늦추기                          -> limit_speed

사용법 (booster_assets 폴더에서)
  python retarget.py 입력.csv      # 변환 후 재생 (반복)
  재생 방식, 각 단계의 세기는 아래 상수로 바꾼다.
"""
import sys
import time
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.ndimage import maximum_filter1d, gaussian_filter1d

from parse import read_mediapipe
from k1_model import K1, XML
from BoosterK1 import play_kinematic, play_physics

# ---- 상수 ----------------------------------------------------------------
PHYSICS = False       # True : 물리 재생 (몸통 고정 + PD 제어), False : 키네마틱 재생
SIGMA = 1.0           # 사람 좌표 떨림 줄이기 세기 (프레임, 0이면 끔)
# 방향만으로는 값이 정해지지 않는 관절(다리를 편 채 허벅지 비틀기 등)을 0 쪽으로 당기는 세기 {관절 이름 끝: 세기}
PRIOR = {"elbow_pitch_joint": 0.15, "hip_yaw_joint": 0.3}
REG = 0.05            # 이전 프레임에서 바뀐 만큼 주는 벌점 세기 (프레임 간 튐 방지)
JUMP_THR = 0.05       # 발과 골반이 둘 다 이만큼(m, 사람 기준) 올라가야 점프로 봄
JUMP_WINDOW = 2.0     # 바닥 높이를 다시 잡는 구간 길이 (초). 점프 체공(<0.5초)보다 충분히 길게
MAX_AIR = 0.6         # 이보다 오래(초) 뜬 "점프"는 원근 착시로 보고 뺀다 (사람은 이렇게 오래 못 뜸)

W_HAND = 1.0          # 팔 최적화에서 손 위치 오차의 비중 (방향 오차 대비)
HAND_RETRY = 0.08     # 팔 최적화 뒤 손 위치 오차가 이보다 크면(m) 다른 출발점에서 다시 풂
ELBOW_SWITCH = 0.5    # 팔꿈치 출발값으로 푼 답은 오차가 이 비율 이하로 줄 때만 채택

SPIKE = np.radians(45)        # 팔 관절이 한 프레임에 이보다 크게 바뀌면 "튐"
SPIKE_SPEED = np.radians(40)  # 튐을 나눠서 넘어갈 때 프레임당 최대 변화
SPIKE_REG = 3.0               # 튐 구간을 다시 풀 때 직선 경로에서 멀어지는 벌점 세기
SPIKE_TRIES = 3               # 같은 튐을 다시 푸는 최대 횟수 (풀 때마다 구간을 두 배로 넓힘)
ARM_SIGMA = 1.0               # 팔 관절각 떨림 줄이기 세기 (프레임, 0이면 끔). 클수록 덜 떨리지만 사람 자세와 멀어짐
# 관절 속도 한계 (rad/s). booster_assets robots/K1/K1_22dof.urdf의 <limit velocity> 값 {관절 이름에 들어간 말: 한계}
MAX_SPEED = {"head": 7.85, "shoulder": 33.51, "elbow": 33.51, "hip_pitch": 14.66, "hip_roll": 12.57,
             "hip_yaw": 17.59, "knee": 12.57, "ankle": 17.59}

FOOT_CONTACT = 0.02   # 발바닥이 바닥에서 이 높이(m) 안이면 "디딘 발"
FOOT_PULL = 0.002     # 발 고정 중 원래 이동 경로 쪽으로 당기는 최대 거리 (프레임당, m)
W_FOOT = 5.0          # 두 발 다 디딜 때 나중에 디딘 발을 다시 풀면서 제자리에 두는 비중
W_YAW = 1.0           # 디딘 발이 바라보는 방향(위에서 본 발끝 방향)을 고정하는 비중
YAW_PULL = np.radians(2.0)   # 발끝 방향 고정 중 원래 방향 쪽으로 돌려 주는 최대 각도 (프레임당). 몸을 크게 돌 때 발로 피벗
YAW_RELEASE = np.radians(8.0)  # 발을 뗀 뒤 고정 전 방향으로 돌아가는 최대 각도 (프레임당). 한 번에 돌아가면 hip_yaw가 튐
# 첫 프레임 팔 최적화 출발점 8개 (shoulder_pitch, shoulder_roll, elbow_pitch, elbow_yaw). 팔이 꼬인 답 방지
ARM_SEEDS = [np.array([a, b, 0.0, c]) for a in (-1.0, 0.0) for b in (-1.3, 1.3) for c in (-1.2, 1.2)]

SIDES = ("left", "right")
# 팔다리 : (조정할 관절 4개, 로봇 점 3개, 사람 점 3개). 두 마디 방향(점1->점2, 점2->점3)을 사람과 맞춘다.
LIMBS = {
    "arm": (["shoulder_pitch_joint", "shoulder_roll_joint", "elbow_pitch_joint", "elbow_yaw_joint"],
            ["shoulder_roll_joint", "elbow_yaw_joint", "hand"],
            ["SHOULDER", "ELBOW", "WRIST"]),
    "leg": (["hip_pitch_joint", "hip_roll_joint", "hip_yaw_joint", "knee_pitch_joint"],
            ["hip_roll_joint", "knee_pitch_joint", "ankle_pitch_joint"],
            ["HIP", "KNEE", "ANKLE"]),
}
FOOT = ["ankle_pitch_joint", "ankle_roll_joint"]   # 발바닥이 바닥과 평행하도록 맞춤
UP = np.array([0.0, 0.0, 1.0])


def unit(v):
    """벡터를 길이 1로 (여러 개를 한 번에 넣어도 됨). 사람과 로봇은 길이가 달라 방향만 비교한다."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---- 최적화 --------------------------------------------------------------
def fit_chain(robot, q, keys, residual_fn, seeds=None, alt=None, ref=None, reg=REG):
    """q[keys]를 조정해 residual_fn() + 변화량 벌점 + PRIOR 벌점의 제곱합을 최소화하고 q를 갱신한다.

    seeds : 추가 출발점 (가장 좋은 답을 고름)
    alt   : 추가 출발점이지만, 오차가 ELBOW_SWITCH 비율 이하로 확실히 줄 때만 채택
    ref   : 변화량 벌점의 기준 자세 (없으면 지금 q). reg = 그 벌점 세기
    """
    lo = np.array([robot.lo[k] for k in keys])
    hi = np.array([robot.hi[k] for k in keys])
    prior = np.array([next((w for suf, w in PRIOR.items() if k.endswith(suf)), 0.0) for k in keys])
    q_prev = np.array([q[k] for k in keys]) if ref is None else ref

    def f(x):
        robot.set(dict(zip(keys, x)))
        return np.concatenate([residual_fn(), reg * (x - q_prev), prior * x])

    def solve(x0):
        # 출발점이 범위 경계에 딱 붙으면 에러가 나서 살짝 안쪽으로
        return least_squares(f, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), xtol=1e-6)

    best = None
    for x0 in [q_prev] + list(seeds or []):
        r = solve(x0)
        if best is None or r.cost < best.cost:
            best = r
    for x0 in alt or []:
        r = solve(x0)
        if r.cost < ELBOW_SWITCH * best.cost:
            best = r
    q.update(zip(keys, best.x))
    robot.set(q)                            # 마지막으로 계산한 자세가 아니라 고른 답으로 맞춰 둠
    return best.cost


def flatten_foot(robot, q, side, Rot):
    """다리를 맞춘 뒤 발목 2개를 조정해 발바닥 법선이 (몸통 기울기 Rot까지 반영해서) 위를 향하게 한다.
    MediaPipe 발 좌표는 많이 흔들려서 발 방향을 따라가는 것보다 자연스럽다."""
    fit_chain(robot, q, [f"{side}_{k}" for k in FOOT], lambda: Rot @ robot.sole_axes(side)[:, 2] - UP)


def limb_residual(robot, side, points, targets, f, hand=None):
    """로봇 두 마디 방향 - 사람 두 마디 방향 (숫자 6개, 모두 0이면 같은 자세).
    hand가 있으면(팔) 로봇 손 끝 - 손 위치 목표도 붙인다 (팔 길이로 나눠 방향 차이와 크기를 맞춤, 숫자 3개)."""
    a, b, c = (robot.point(f"{side}_{p}") for p in points)
    r = [unit(b - a) - targets[0][f], unit(c - b) - targets[1][f]]
    if hand is not None:
        r.append(W_HAND * (c - hand[f]) / robot.arm)
    return np.concatenate(r)


def hand_targets(pts, R, targets, robot):
    """팔별 손 위치 목표 (로봇 좌표, (F, 3)).

    로봇 어깨 가운데 + (사람 어깨 가운데 -> 손목) x (로봇 팔 길이 / 사람 팔 길이).
    사람이 손을 모으거나 머리에 대면 로봇 손도 같은 자리로 간다.
    MediaPipe는 팔이 카메라를 향하면 팔 길이를 잘못 잡아서, 손목 좌표를 그대로 쓰지 않고
    마디 방향은 그 프레임 값, 마디 길이는 영상 전체 중앙값으로 다시 만든다.
    """
    sh_mid = (pts["LEFT_SHOULDER"] + pts["RIGHT_SHOULDER"]) / 2
    upper = {S: np.median(np.linalg.norm(pts[f"{S}_ELBOW"] - pts[f"{S}_SHOULDER"], axis=1)) for S in ("LEFT", "RIGHT")}
    fore = {S: np.median(np.linalg.norm(pts[f"{S}_WRIST"] - pts[f"{S}_ELBOW"], axis=1)) for S in ("LEFT", "RIGHT")}
    k = robot.arm / np.mean([upper[S] + fore[S] for S in upper])
    hand = {}
    for s in SIDES:
        S = s.upper()
        u, fo = targets[s, "arm"]
        shoulder = np.einsum("fij,fi->fj", R, pts[f"{S}_SHOULDER"] - sh_mid)
        hand[s] = robot.sh_mid + k * (shoulder + upper[S] * u + fore[S] * fo)
    return hand


def elbow_bend(targets, robot):
    """팔별 팔꿈치 굽힘 출발값 (F,) = 사람 위팔과 아래팔이 벌어진 각도 (왼팔은 -, 오른팔은 +가 굽힘)."""
    out = {}
    for s, sign in (("left", -1.0), ("right", 1.0)):
        u, fo = targets[s, "arm"]
        bend = np.arccos(np.clip(np.sum(u * fo, axis=1), -1.0, 1.0))
        k = f"{s}_elbow_yaw_joint"
        out[s] = np.clip(sign * bend, robot.lo[k], robot.hi[k])
    return out


# ---- 변환 ----------------------------------------------------------------
def convert(pts, track, fps, robot):
    """모든 프레임 변환. 반환 : (F, 22) 관절각, (F, 7) 몸통 [위치 x, y, z, 쿼터니언 x, y, z, w]"""
    F = len(next(iter(pts.values())))
    R = torso_frames(pts)                   # 사람 몸 기준 [앞, 왼쪽, 위] (카메라 좌표)
    W = ground_frame(R[0])                  # 바닥 기준 [앞, 왼쪽, 위] (앞 = 첫 프레임에 바라본 방향)
    move_xy, lift = body_motion(pts, robot, W, track, fps)

    def local(v):                           # 카메라 좌표 방향 -> 사람 몸 기준 방향 (= 로봇 몸통 기준)
        return np.einsum("fij,fi->fj", R, unit(v))

    targets = {}                            # (side, limb) -> (첫 마디 방향, 둘째 마디 방향), 모든 프레임
    for s in SIDES:
        for limb, (_, _, names) in LIMBS.items():
            A, B, C = (pts[f"{s.upper()}_{n}"] for n in names)
            targets[s, limb] = (local(B - A), local(C - B))

    hand = hand_targets(pts, R, targets, robot)
    elbow = elbow_bend(targets, robot)

    # 얼굴 방향 (귀 가운데 -> 코). 첫 프레임을 정면으로 보고 그 뒤 돌린 양만 쓴다.
    face = local(pts["NOSE"] - (pts["LEFT_EAR"] + pts["RIGHT_EAR"]) / 2)
    face0 = face[0].copy()

    q = {k: 0.0 for k in robot.names}       # 처음엔 T-pose. 매 프레임 이전 답에서 출발
    out = np.zeros((F, len(robot.names)))
    roots = np.zeros((F, 7))
    rots = np.zeros((F, 3, 3))              # 프레임마다 몸통 기울기 (발 고정에서 씀)

    for f in range(F):
        Rot = W.T @ R[f]                    # 몸통 기울기 (로봇 몸통 기준 -> 바닥 기준)
        rots[f] = Rot

        for s in SIDES:
            for limb, (keys, points, _) in LIMBS.items():
                names = [f"{s}_{k}" for k in keys]
                seeds = alt = h = None
                if limb == "arm":
                    seeds = ARM_SEEDS if f == 0 else None
                    # 팔꿈치가 편 채로 범위 끝에 걸리는 것을 막으려고, 사람 팔꿈치 각도에서도 한 번 더 출발
                    x = np.array([q[k] for k in names])
                    x[3] = elbow[s][f]
                    alt, h = [x], hand[s]
                
                res = lambda: limb_residual(robot, s, points, targets[s, limb], f, h)
                fit_chain(robot, q, names, res, seeds, alt)
                if limb == "arm" and f > 0 and np.linalg.norm(robot.point(f"{s}_hand") - h[f]) > HAND_RETRY:
                    # 이전 프레임 답에서 출발해 엉뚱한 자세(팔이 머리 위로 넘어가 몸 뒤로 감)에 갇힌 경우 -> 출발점 8개로 다시 풂
                    fit_chain(robot, q, names, res, alt=ARM_SEEDS)
            flatten_foot(robot, q, s, Rot)

        # 머리는 축이 단순해서 바로 계산 (K1 head_pitch는 +가 아래)
        yaw = np.arctan2(face[f][1], face[f][0]) - np.arctan2(face0[1], face0[0])
        pitch = -(np.arctan2(face[f][2], np.hypot(*face[f][:2])) - np.arctan2(face0[2], np.hypot(*face0[:2])))
        q["head_yaw_joint"] = np.clip(yaw, robot.lo["head_yaw_joint"], robot.hi["head_yaw_joint"])
        q["head_pitch_joint"] = np.clip(pitch, robot.lo["head_pitch_joint"], robot.hi["head_pitch_joint"])

        robot.set(q)
        out[f] = [q[k] for k in robot.names]
        ank = [Rot @ (robot.anchor(f"{s}_ankle_pitch_joint") - robot.trunk_pos) for s in SIDES]
        if f == 0:                          # 첫 프레임은 두 발목 가운데가 원점(0, 0)에 오게
            start = -((ank[0] + ank[1]) / 2)[:2] + pelvis_offset(robot, Rot)
        roots[f] = root_pose(robot, Rot, ank, start + move_xy[f], lift[f])

    smooth_jumps(robot, out, targets, hand)
    smooth_arms(robot, out)
    foot_lock(robot, out, roots, rots, lift, targets)
    limit_speed(robot, out, fps)
    return out, roots


def smooth_jumps(robot, out, targets, hand):
    """팔 관절이 한 프레임에 SPIKE보다 크게 바뀐 곳을 앞뒤 몇 프레임에 나눠서 넘어가게 다시 푼다 (out을 직접 고침).

    원인 : 같은 손 방향을 만드는 관절 조합이 여러 개라(팔을 옆으로 뻗으면 어깨 pitch와 위팔 비틀기가 같은 효과,
    팔을 펴면 비틀기 값이 아무거나 답) 답이 다른 조합으로 갈아탄다.
    방법 : 튐 앞뒤 구간의 양 끝 자세를 직선으로 잇고, 그 경로에서 멀어지면 벌점을 크게 줘서(SPIKE_REG) 다시 푼다.
    """
    keys, points, _ = LIMBS["arm"]
    F = len(out)
    fixed = 0
    for s in SIDES:
        names = [f"{s}_{k}" for k in keys]
        idx = [robot.names.index(k) for k in names]
        tries = {}                          # 튐 위치별 다시 푼 횟수 (안 풀리는 튐에서 계속 도는 것 방지)
        while True:                         # 고친 구간 옆에 새 튐이 생길 수 있어서 반복
            step = np.abs(np.diff(out[:, idx], axis=0)).max(axis=1)
            spikes = [k for k in np.flatnonzero(step > SPIKE) if 0 < k < F - 2 and tries.get(k, 0) < SPIKE_TRIES]
            if not spikes:
                break
            k = spikes[0]                   # 프레임 k -> k+1 사이에서 튐
            # 한 번에 안 풀리면 구간을 두 배씩 넓혀서 더 천천히 넘어가게
            h = int(np.ceil(step[k] / SPIKE_SPEED / 2)) * 2 ** tries.get(k, 0)
            tries[k] = tries.get(k, 0) + 1
            a, b = max(1, k + 1 - h), min(F - 2, k + h)     # 첫 / 마지막 프레임은 구간 끝점으로만 씀
            qa, qb = out[a - 1, idx].copy(), out[b + 1, idx].copy()
            for f in range(a, b + 1):
                w = (f - a + 1) / (b - a + 2)
                q = dict(zip(robot.names, out[f]))
                robot.set(q)
                fit_chain(robot, q, names,
                          lambda: limb_residual(robot, s, points, targets[s, "arm"], f, hand[s]),
                          ref=(1 - w) * qa + w * qb, reg=SPIKE_REG)
                out[f, idx] = [q[k] for k in names]
            fixed += 1
    step = np.abs(np.diff(out[:, arm_index(robot)], axis=0)).max()
    print(f"[튐] 팔 관절이 한 프레임에 {np.degrees(SPIKE):.0f}도 넘게 바뀐 곳 {fixed}군데를 나눠서 넘어가게 함 "
          f"(이제 한 프레임 최대 변화 {np.degrees(step):.0f}도)")


def smooth_arms(robot, out):
    """팔 관절각을 시간 방향으로 스무딩한다 (out을 직접 고침).
    로봇 팔 떨림은 대부분 MediaPipe 좌표의 떨림을 그대로 따라간 것이라, 관절각에서 한 번 더 줄인다."""
    if ARM_SIGMA <= 0:
        return
    idx = arm_index(robot)
    before = jitter(out[:, idx])
    out[:, idx] = gaussian_filter1d(out[:, idx], ARM_SIGMA, axis=0, mode="nearest")
    print(f"[팔 떨림] 팔 관절 떨림 {np.degrees(before):.2f}도 -> {np.degrees(jitter(out[:, idx])):.2f}도 "
          f"(한 프레임 최대 변화 {np.degrees(np.abs(np.diff(out[:, idx], axis=0)).max()):.0f}도)")


def arm_index(robot):
    """결과 배열에서 팔 관절 8개의 열 번호."""
    return [robot.names.index(f"{s}_{k}") for s in SIDES for k in LIMBS["arm"][0]]


def jitter(x):
    """관절각에서 2프레임 스무딩으로 없어지는 성분의 크기 (RMS, rad). 떨림 비교용."""
    return np.sqrt(((x - gaussian_filter1d(x, 2, axis=0, mode="nearest")) ** 2).mean())


def limit_speed(robot, out, fps):
    """관절이 실제 K1 속도 한계보다 빨리 움직이는 곳을 한계 속도로 늦춘다 (out을 직접 고침).
    앞에서 한 번, 뒤에서 한 번 깎아서 늦어지는 쪽이 한 방향으로 쏠리지 않게 한다."""
    lim = np.array([next(v for k, v in MAX_SPEED.items() if k in n) for n in robot.names]) / fps
    over = np.abs(np.diff(out, axis=0)) > lim
    for f in range(1, len(out)):
        out[f] = np.clip(out[f], out[f - 1] - lim, out[f - 1] + lim)
    for f in range(len(out) - 2, -1, -1):
        out[f] = np.clip(out[f], out[f + 1] - lim, out[f + 1] + lim)
    worst = ", ".join(f"{n[:-6]} {c}" for n, c in zip(robot.names, over.sum(axis=0)) if c)   # n[:-6] : '_joint' 뺌
    print(f"[속도] K1 관절 속도 한계를 넘은 곳 {int(over.sum())}개를 한계 속도로 늦춤 ({worst or '없음'})")


def foot_lock(robot, out, roots, rots, lift, targets):
    """바닥을 디딘 발이 미끄러지지 않도록 몸통 수평 위치와 다리를 고친다 (out, roots를 직접 고침).

    1) 발바닥이 바닥에서 FOOT_CONTACT 안이면 "디딘 발"
    2) 먼저 디딘 발이 디딘 자리에 그대로 있도록 몸통 수평 위치를 정한다. 디딘 발이 없으면(점프) 원래 경로를 따라감
    3) 두 발 다 디디면 몸통만으로는 둘 다 고정할 수 없어서, 나중에 디딘 발의 다리를
       "다리 방향 맞추기 + 발목을 그 자리에 두기"로 다시 풀고 발바닥도 다시 평평하게 맞춘다
    4) 그대로 두면 원래 이동 경로에서 계속 벗어나서, 매 프레임 FOOT_PULL만큼만 원래 경로 쪽으로 당긴다
    5) 디딘 발의 발끝 방향도 고정한다 (몸통 회전은 hip_yaw가 받음). 몸을 크게 돌 때는 YAW_PULL만큼씩 피벗하고,
       발을 떼면 YAW_RELEASE만큼씩 원래 방향으로 돌아간다
    """
    F = len(out)
    leg_keys, leg_points, _ = LIMBS["leg"]

    def feet(f):                            # 몸통 기준 두 발목 위치 (바닥 방향으로 돌린 값)
        robot.set(dict(zip(robot.names, out[f])))
        return np.array([rots[f] @ (robot.anchor(f"{s}_ankle_pitch_joint") - robot.trunk_pos) for s in SIDES])

    def heading(f, i):                      # 발 i의 발끝 방향 (바닥 기준, 위에서 본 단위 벡터). 자세는 미리 맞춰 둘 것
        h = (rots[f] @ robot.sole_axes(SIDES[i])[:, 0])[:2]
        return h / np.linalg.norm(h)

    def headings():                         # 모든 프레임 두 발의 발끝 방향 각도 (rad). 발 고정 전후 비교용
        h = np.zeros((F, 2))
        for f in range(F):
            robot.set(dict(zip(robot.names, out[f])))
            h[f] = [np.arctan2(*heading(f, i)[::-1]) for i in range(2)]
        return h

    rel = np.array([feet(f) for f in range(F)])
    contact = roots[:, 2, None] + rel[:, :, 2] - robot.sole < FOOT_CONTACT
    before = slide_length(roots[:, :2], rel, contact)
    turn_before = turn_length(headings(), contact)

    def refit_leg(f, i, want, yaw, pull=YAW_PULL):   # 다리 i를 다시 풀어서 발목 수평 위치(몸통 기준)를 want에, 발끝 방향을 yaw에 둔다
        s = SIDES[i]                        # want가 None이면 위치는 맞추지 않음 (먼저 디딘 발은 몸통 위치로 맞춤)
        q = dict(zip(robot.names, out[f]))
        robot.set(q)
        ankle = f"{s}_ankle_pitch_joint"
        # 원래(고정 전) 발끝 방향 쪽으로 YAW_PULL만큼만 따라감 -> 떨림은 없애고 큰 회전은 천천히 피벗
        h0 = heading(f, i)
        d = np.arctan2(yaw[0] * h0[1] - yaw[1] * h0[0], yaw @ h0)    # 고정 방향 -> 원래 방향 각도 (부호 포함)
        a = np.arctan2(yaw[1], yaw[0]) + np.clip(d, -pull, pull)
        yaw = np.array([np.cos(a), np.sin(a)])

        def res():
            r = [limb_residual(robot, s, leg_points, targets[s, "leg"], f), W_YAW * (heading(f, i) - yaw)]
            if want is not None:
                a = rots[f] @ (robot.anchor(ankle) - robot.trunk_pos)
                r.append(W_FOOT * (a[:2] - want) / robot.leg)
            return np.concatenate(r)

        fit_chain(robot, q, [f"{s}_{k}" for k in leg_keys], res)
        flatten_foot(robot, q, s, rots[f])
        out[f] = [q[k] for k in robot.names]
        rel[f] = feet(f)
        roots[f, 2] = robot.sole - rel[f, :, 2].min() + lift[f]          # 다리가 바뀌었으니 높이 다시
        return yaw, abs(d) <= pull

    xy = roots[:, :2].copy()
    lock = [xy[0] + rel[0, i, :2] if contact[0, i] else None for i in range(2)]   # 디딘 발의 바닥 위 자리
    robot.set(dict(zip(robot.names, out[0])))
    yaw = [heading(0, i) for i in range(2)]                                        # 디딘 발의 발끝 방향
    since = [0, 0]                          # 언제부터 디뎠는지
    release = [False, False]                # 발을 뗀 뒤 고정했던 방향에서 원래 방향으로 돌아가는 중
    refit = 0
    for f in range(1, F):
        held = [i for i in range(2) if contact[f, i] and lock[i] is not None]
        for i in range(2):
            if not contact[f, i] and lock[i] is not None:
                release[i] = True           # 이번 프레임에 발을 뗌
            if release[i] and i not in held:
                yaw[i], done = refit_leg(f, i, None, yaw[i], YAW_RELEASE)
                release[i] = not done
        if held:
            first = min(held, key=lambda i: since[i])
            yaw[first] = refit_leg(f, first, None, yaw[first])[0]     # 먼저 디딘 발은 방향만 다시 맞춤
            new = lock[first] - rel[f, first, :2]
            pull = roots[f, :2] - new
            n = np.linalg.norm(pull)
            xy[f] = new + (pull * FOOT_PULL / n if n > FOOT_PULL else pull)
            lock[first] = xy[f] + rel[f, first, :2]
            for i in held:
                if i != first:
                    yaw[i] = refit_leg(f, i, lock[i] - xy[f], yaw[i])[0]
                    lock[i] = xy[f] + rel[f, i, :2]
                    refit += 1
        else:
            xy[f] = xy[f - 1] + (roots[f, :2] - roots[f - 1, :2])
        for i in range(2):
            if not contact[f, i]:
                lock[i] = None
            elif lock[i] is None:
                lock[i], since[i] = xy[f] + rel[f, i, :2], f
                robot.set(dict(zip(robot.names, out[f])))
                yaw[i] = heading(f, i)
    roots[:, :2] = xy

    after = slide_length(xy, rel, contact)
    turn_after = turn_length(headings(), contact)
    n = max(int((contact[1:] & contact[:-1]).sum()), 1)       # 발이 계속 디딘 (프레임, 발) 수
    print(f"[발 고정] 디딘 발 미끄러짐 프레임당 {before / n * 1000:.1f} mm -> {after / n * 1000:.1f} mm, "
          f"발끝 방향 변화 프레임당 {np.degrees(turn_before) / n:.2f}도 -> {np.degrees(turn_after) / n:.2f}도, "
          f"다리를 다시 푼 프레임 {refit}개 (디딘 프레임: 왼발 {contact[:, 0].sum()}, 오른발 {contact[:, 1].sum()} / {F})")


def slide_length(xy, rel, contact):
    """디딘 발이 바닥 위에서 움직인 거리의 합 (m). 발 고정 전후 비교용."""
    total = 0.0
    for i in range(2):
        foot = xy + rel[:, i, :2]
        keep = contact[1:, i] & contact[:-1, i]
        total += np.linalg.norm(np.diff(foot, axis=0), axis=1)[keep].sum()
    return total


def turn_length(head, contact):
    """디딘 발의 발끝 방향이 바뀐 각도의 합 (rad). 발 고정 전후 비교용."""
    d = np.abs(np.angle(np.exp(1j * np.diff(head, axis=0))))   # -pi~pi로 감아서 각도 차이
    return d[contact[1:] & contact[:-1]].sum()


def torso_frames(pts):
    """프레임마다 사람 몸 기준 [앞, 왼쪽, 위]를 열로 갖는 (F, 3, 3). 로봇 몸통(x 앞, y 왼쪽, z 위)과 같은 순서."""
    sh = (pts["LEFT_SHOULDER"] + pts["RIGHT_SHOULDER"]) / 2
    hp = (pts["LEFT_HIP"] + pts["RIGHT_HIP"]) / 2
    up = unit(sh - hp)
    lat = pts["LEFT_SHOULDER"] - pts["RIGHT_SHOULDER"] + pts["LEFT_HIP"] - pts["RIGHT_HIP"]
    lat = unit(lat - np.sum(lat * up, -1, keepdims=True) * up)      # 위 방향과 직각으로 보정
    return np.stack([np.cross(lat, up), lat, up], axis=-1)


def ground_frame(R0):
    """바닥 기준 [앞, 왼쪽, 위]를 카메라 좌표로 나타낸 3x3. 앞 = 첫 프레임 앞 방향의 수평 성분."""
    up_w = np.array([0.0, -1.0, 0.0])                           # MediaPipe는 y가 아래
    fwd0 = R0[:, 0] - (R0[:, 0] @ up_w) * up_w
    fwd0 /= np.linalg.norm(fwd0)
    return np.stack([fwd0, np.cross(up_w, fwd0), up_w], axis=1)


def body_motion(pts, robot, W, track, fps):
    """사람 이동을 로봇 크기(다리 길이 비율)로 줄여 바닥 기준으로. 반환 : 수평 이동 (F, 2), 점프 높이 (F,)

    점프 : 바닥 높이를 JUMP_WINDOW초 구간마다 다시 잡아서(가장 낮았던 발), 멀어지면서 천천히 바뀌는
    원근 효과는 바닥으로 흡수하고 짧게 올라간 것만 남긴다. 발만 올라간 경우(한 발 들기 등)는 제외.
    """
    hip, foot_y = track
    human_leg = np.median([np.linalg.norm(pts[f"{S}_KNEE"] - pts[f"{S}_HIP"], axis=1)
                           + np.linalg.norm(pts[f"{S}_ANKLE"] - pts[f"{S}_KNEE"], axis=1)
                           for S in ("LEFT", "RIGHT")])
    k = robot.leg / human_leg

    hip_g = hip @ W
    xy = k * (hip_g[:, :2] - hip_g[0, :2])

    n = int(JUMP_WINDOW * fps)
    up = maximum_filter1d(foot_y, size=n, mode="nearest") - foot_y                 # y는 아래가 + -> 최댓값 = 바닥
    hip_up = maximum_filter1d(hip[:, 1], size=n, mode="nearest") - hip[:, 1]
    jump = (up > JUMP_THR) & (hip_up > JUMP_THR)
    # 사람은 MAX_AIR초보다 오래 못 뜬다 -> 그보다 긴 구간은 카메라 쪽으로 걸어올 때 생기는 원근 착시로 보고 뺀다
    edges = np.flatnonzero(np.diff(np.concatenate([[0], jump.astype(int), [0]])))
    for s, e in zip(edges[::2], edges[1::2]):
        if (e - s) / fps > MAX_AIR:
            jump[s:e] = False
    lift = k * np.where(jump, np.minimum(up, hip_up), 0.0)

    # 점프 구간(초)을 출력 -> 원본 영상과 비교해서 확인
    edges = np.flatnonzero(np.diff(np.concatenate([[0], jump.astype(int), [0]])))
    spans = [f"{s / fps:.1f}~{e / fps:.1f}s" for s, e in zip(edges[::2], edges[1::2])]
    print(f"[점프] {', '.join(spans) if spans else '없음'}")
    print(f"[이동] 로봇/사람 다리 비율 {k:.2f}, 최대 수평 이동 {np.abs(xy).max(axis=0).round(2)} m (앞뒤, 좌우), "
          f"공중에 뜬 프레임 {int((lift > 0).sum())}개 (최대 {lift.max() * 100:.1f} cm)")
    return xy, lift


def pelvis_offset(robot, Rot):
    """몸통 원점 -> 골반 가운데(양쪽 고관절 가운데)의 바닥 기준 (x, y)."""
    pel = (robot.anchor("left_hip_roll_joint") + robot.anchor("right_hip_roll_joint")) / 2 - robot.trunk_pos
    return (Rot @ pel)[:2]


def root_pose(robot, Rot, ank, pelvis_xy, lift):
    """몸통 [x, y, z, 쿼터니언 x, y, z, w]. 골반 가운데가 pelvis_xy에 오고, 낮은 발바닥이 높이 0 (+ 점프 높이)."""
    xy = pelvis_xy - pelvis_offset(robot, Rot)
    z = robot.sole - min(a[2] for a in ank) + lift
    qw = np.zeros(4)
    mujoco.mju_mat2Quat(qw, Rot.flatten())                      # MuJoCo는 (w, x, y, z)
    return np.concatenate([[xy[0], xy[1], z], qw[[1, 2, 3, 0]]])


# ---- 실행 ----------------------------------------------------------------
def main():
    t0 = time.time()
    times, pts, track = read_mediapipe(sys.argv[1], SIGMA)
    robot = K1(XML)
    fps = 1.0 / np.median(np.diff(times))
    q, roots = convert(pts, track, fps, robot)
    print(f"{len(times)} frames @ {fps:.1f} fps 변환 완료 ({time.time() - t0:.1f}초)")

    # BoosterK1.read_motion()과 같은 모양으로 넘김 (쿼터니언 xyzw -> wxyz)
    mot = {"q": q, "root": roots[:, [0, 1, 2, 6, 3, 4, 5]], "fps": fps, "names": robot.names}
    if PHYSICS:
        play_physics(mot)
    else:
        play_kinematic(mot)


if __name__ == "__main__":
    main()