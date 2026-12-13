"""
live.py : 웹캠 -> MediaPipe -> Booster K1 실시간 따라 하기 (전신)

retarget.py는 모든 프레임을 먼저 변환한 뒤 앞뒤 프레임을 써서 다듬는다. 실시간에서는 미래 프레임이 없어서
화면을 DELAY 프레임 늦게 그린다. 그만큼은 "미래" 프레임이 있으므로 좌표 스무딩을 앞뒤로 할 수 있고,
나머지(점프, 발 고정, 속도 제한)는 지난 프레임만 보는 방식으로 바꿨다.

  입력   : 팀원 pose_extraction/total_pipeline.py의 create_landmarker(), pose_from_frame()을 그대로 사용
  변환   : retarget.py의 팔다리 최적화 함수를 그대로 사용 (fit_chain, limb_residual, flatten_foot ...)
  출력   : MuJoCo 뷰어 + 웹캠 미리보기 창 (Q 또는 뷰어 창 닫기로 종료)

retarget.py와 다른 점
  - 깊이가 없어서 앞뒤 이동은 하지 않는다 (좌우 이동, 점프, 앉기는 따라 함)
  - 팔 튐 정리(smooth_jumps) 대신 한 프레임 변화량을 SPIKE_SPEED로 제한한다
  - 발 고정은 먼저 디딘 발의 위치만 고정한다 (발끝 방향 고정, 두 번째 발 다시 풀기는 하지 않음)
  - 사람 팔다리 길이는 영상 전체 중앙값 대신 지금까지 본 프레임의 중앙값을 쓴다

사용법 (booster_assets 폴더에서)
  python live.py
  카메라 번호, 늦게 그릴 프레임 수 등은 아래 상수로 바꾼다.
"""
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import mujoco

from k1_model import K1, XML
from parse import SIGMA_HIDDEN, VIS_FULL, VIS_OK, FEET
from retarget import (SIGMA, LIMBS, SIDES, ARM_SEEDS, HAND_RETRY, SPIKE_SPEED, MAX_SPEED, JUMP_THR, JUMP_WINDOW,
                      MAX_AIR, FOOT_CONTACT, FOOT_PULL, fit_chain, limb_residual, flatten_foot, torso_frames,
                      ground_frame, unit, root_pose, pelvis_offset)

# ---- 상수 ----------------------------------------------------------------
CAM_INDEX = 0         # 웹캠 번호 (안 열리면 1, 2로)
WIDTH = 480           # MediaPipe에 넣기 전 웹캠 화면 가로 크기 (팀원 코드 기본값과 같음)
DELAY = 3             # 몇 프레임 늦게 그릴지. 앞뒤 DELAY 프레임으로 좌표를 스무딩한다 (SIGMA=1이면 3이면 충분)
HIDDEN_PAST = 18      # 가려진 관절을 강하게 스무딩할 때 쓰는 지난 프레임 수 (= 3 x SIGMA_HIDDEN)
CAM_DISTANCE = 2.6    # 뷰어 카메라와 몸통 사이 거리 (m). 로봇이 정면을 보고 사람 동작이 거울처럼 보인다
ARM_SMOOTH = 0.4      # 팔 관절각을 이번 값 쪽으로 섞는 비율 (1이면 스무딩 없음). 작을수록 덜 떨리지만 늦어짐


class LiveRetarget:
    """프레임을 하나씩 받아서 DELAY 프레임 전 프레임의 (관절각 (22,), 몸통 (7,) [x, y, z, qx, qy, qz, qw])를 돌려준다."""

    def __init__(self, robot):
        self.robot = robot
        self.raw = deque(maxlen=HIDDEN_PAST + DELAY + 1)    # (시간, world {이름: (3,)}, img {이름: (2,)}, vis {이름: float})
        self.n = 0                                          # 지금까지 받은 프레임 수
        self.q = {k: 0.0 for k in robot.names}              # 처음엔 T-pose. 매 프레임 이전 답에서 출발
        self.lengths = {"upper": [], "fore": [], "leg": []} # 사람 팔다리 길이 기록 (중앙값용)
        self.scale = {"a": [], "c": []}                     # 화면 1칸이 몇 m인지 기록 (중앙값용)
        self.W = self.face0 = self.start = None
        self.hist = deque()                                 # 점프 판단용 (시간, 발 높이, 골반 높이) 지난 기록
        self.air = 0.0                                      # 지금 점프가 이어진 시간 (초)
        self.lock = [None, None]                            # 디딘 발의 바닥 위 자리
        self.since = [0, 0]
        self.xy = None                                      # 몸통 수평 위치 (발 고정 반영)
        self.path0 = None                                   # 발 고정 전 원래 경로 (앞 프레임)
        self.prev_out = None
        self.prev_t = None

    # ---- 입력 -----------------------------------------------------------
    def push(self, t, world, img, vis):
        """프레임 하나를 넣는다. DELAY 프레임이 쌓인 뒤부터 (관절각, 몸통)을, 그 전에는 None을 돌려준다."""
        self.raw.append((t, world, img, vis))
        self.n += 1
        if self.n <= DELAY:
            return None
        return self._step()

    def _smoothed(self):
        """DELAY 프레임 전 프레임의 스무딩된 좌표. retarget과 같이 잘 보이는 정도에 따라 약한/강한 스무딩을 섞는다.
        약한 스무딩은 앞뒤 DELAY 프레임, 강한 스무딩은 지난 HIDDEN_PAST 프레임 + 앞 DELAY 프레임을 쓴다."""
        frames = list(self.raw)
        k = len(frames) - 1 - DELAY                         # 출력할 프레임의 위치
        idx = np.arange(len(frames)) - k

        def gauss(sigma):
            w = np.exp(-0.5 * (idx / sigma) ** 2) if sigma > 0 else (idx == 0).astype(float)
            return w / w.sum()

        w_soft, w_hard = gauss(SIGMA), gauss(SIGMA_HIDDEN)
        t, _, _, vis = frames[k]
        world, img = {}, {}
        for n in frames[k][1]:
            pw = np.array([f[1][n] for f in frames])
            c = np.clip(vis[n] / VIS_FULL, 0.0, 1.0)
            world[n] = c * (w_soft @ pw) + (1 - c) * (w_hard @ pw)
            img[n] = w_soft @ np.array([f[2][n] for f in frames])
        return t, world, img, vis

    # ---- 변환 -----------------------------------------------------------
    def _step(self):
        robot, q = self.robot, self.q
        t, pts, img, vis = self._smoothed()
        P = {n: v[None] for n, v in pts.items()}            # retarget 함수들은 (F, 3) 모양을 받음
        R = torso_frames(P)
        if self.W is None:
            self.W = ground_frame(R[0])
        Rot = self.W.T @ R[0]

        def local(v):
            return R[0].T @ unit(v)

        # 사람 팔다리 길이 : 지금까지의 중앙값 (MediaPipe가 팔 길이를 잘못 잡는 프레임이 있어서)
        for S in ("LEFT", "RIGHT"):
            self.lengths["upper"].append(np.linalg.norm(pts[f"{S}_ELBOW"] - pts[f"{S}_SHOULDER"]))
            self.lengths["fore"].append(np.linalg.norm(pts[f"{S}_WRIST"] - pts[f"{S}_ELBOW"]))
            self.lengths["leg"].append(np.linalg.norm(pts[f"{S}_KNEE"] - pts[f"{S}_HIP"])
                                       + np.linalg.norm(pts[f"{S}_ANKLE"] - pts[f"{S}_KNEE"]))
        upper, fore = np.median(self.lengths["upper"]), np.median(self.lengths["fore"])
        k_arm = robot.arm / (upper + fore)
        k_leg = robot.leg / np.median(self.lengths["leg"])

        sh_mid = (pts["LEFT_SHOULDER"] + pts["RIGHT_SHOULDER"]) / 2
        for s in SIDES:
            S = s.upper()
            for limb, (keys, points, names) in LIMBS.items():
                A, B, C = (pts[f"{S}_{n}"] for n in names)
                tg = (local(B - A)[None], local(C - B)[None])
                joint_names = [f"{s}_{k}" for k in keys]
                seeds = alt = h = None
                if limb == "arm":
                    # 손 위치 목표 (retarget.hand_targets와 같은 식, 길이는 지금까지의 중앙값)
                    h = (robot.sh_mid + k_arm * (R[0].T @ (pts[f"{S}_SHOULDER"] - sh_mid)
                                                 + upper * tg[0][0] + fore * tg[1][0]))[None]
                    seeds = ARM_SEEDS if self.n == DELAY + 1 else None
                    x = np.array([q[k] for k in joint_names])
                    bend = np.arccos(np.clip(tg[0][0] @ tg[1][0], -1.0, 1.0)) * (-1.0 if s == "left" else 1.0)
                    x[3] = np.clip(bend, robot.lo[joint_names[3]], robot.hi[joint_names[3]])
                    alt = [x]
                res = lambda: limb_residual(robot, s, points, tg, 0, h)
                fit_chain(robot, q, joint_names, res, seeds, alt)
                if limb == "arm" and np.linalg.norm(robot.point(f"{s}_hand") - h[0]) > HAND_RETRY:
                    fit_chain(robot, q, joint_names, res, alt=ARM_SEEDS)
            flatten_foot(robot, q, s, Rot)

        # 머리 (첫 프레임을 정면으로)
        face = local(pts["NOSE"] - (pts["LEFT_EAR"] + pts["RIGHT_EAR"]) / 2)
        if self.face0 is None:
            self.face0 = face.copy()
        yaw = np.arctan2(face[1], face[0]) - np.arctan2(self.face0[1], self.face0[0])
        pitch = -(np.arctan2(face[2], np.hypot(*face[:2])) - np.arctan2(self.face0[2], np.hypot(*self.face0[:2])))
        q["head_yaw_joint"] = np.clip(yaw, robot.lo["head_yaw_joint"], robot.hi["head_yaw_joint"])
        q["head_pitch_joint"] = np.clip(pitch, robot.lo["head_pitch_joint"], robot.hi["head_pitch_joint"])
        robot.set(q)

        out = np.array([q[k] for k in robot.names])
        out = self._limit(out, t)
        robot.set(dict(zip(robot.names, out)))
        root = self._root(t, pts, img, vis, Rot, k_leg)
        return out, root

    def _limit(self, out, t):
        """팔은 이전 프레임 쪽으로 조금 섞고(떨림), 모든 관절은 한 프레임 변화량을 K1 속도 한계(팔은 SPIKE_SPEED도) 안으로."""
        if self.prev_out is not None:
            dt = max(t - self.prev_t, 1e-3)
            arm = [self.robot.names.index(f"{s}_{k}") for s in SIDES for k in LIMBS["arm"][0]]
            out[arm] = ARM_SMOOTH * out[arm] + (1 - ARM_SMOOTH) * self.prev_out[arm]
            lim = np.array([next(v for k, v in MAX_SPEED.items() if k in n) for n in self.robot.names]) * dt
            lim[arm] = np.minimum(lim[arm], SPIKE_SPEED)
            out = np.clip(out, self.prev_out - lim, self.prev_out + lim)
        self.prev_out, self.prev_t = out.copy(), t
        return out

    def _root(self, t, pts, img, vis, Rot, k_leg):
        """몸통 위치. 좌우 이동은 화면 좌표로, 점프는 지난 JUMP_WINDOW초의 가장 낮은 발 기준으로, 디딘 발은 고정."""
        robot = self.robot
        # 화면 1칸이 몇 m인지 (retarget.camera_track과 같은 직선 맞춤, 깊이가 없어서 고정 배율의 중앙값)
        ok = [n for n in pts if vis[n] >= VIS_OK] or list(pts)
        self.scale["a"].append(np.polyfit([img[n][0] for n in ok], [pts[n][0] for n in ok], 1)[0])
        self.scale["c"].append(np.polyfit([img[n][1] for n in ok], [pts[n][1] for n in ok], 1)[0])
        a, c = np.median(self.scale["a"]), np.median(self.scale["c"])
        hip_img = (img["LEFT_HIP"] + img["RIGHT_HIP"]) / 2
        hip = np.array([(hip_img[0] - 0.5) * a, (hip_img[1] - 0.5) * c, 0.0])     # 카메라 기준 (앞뒤는 0)
        foot_y = max((img[n][1] - 0.5) * c for n in FEET)

        # 점프 : 지난 JUMP_WINDOW초 중 가장 낮았던 발/골반보다 둘 다 JUMP_THR 넘게 올라갔을 때
        self.hist.append((t, foot_y, hip[1]))
        while self.hist[0][0] < t - JUMP_WINDOW:
            self.hist.popleft()
        up = max(h[1] for h in self.hist) - foot_y
        hip_up = max(h[2] for h in self.hist) - hip[1]
        jump = up > JUMP_THR and hip_up > JUMP_THR
        self.air = self.air + (t - self.hist[-2][0] if len(self.hist) > 1 else 0) if jump else 0.0
        lift = k_leg * min(up, hip_up) if jump and self.air <= MAX_AIR else 0.0   # 너무 오래 뜨면 원근 착시로 봄

        hip_g = hip @ self.W
        path = k_leg * hip_g[:2]
        ank = [Rot @ (robot.anchor(f"{s}_ankle_pitch_joint") - robot.trunk_pos) for s in SIDES]
        if self.start is None:
            self.start = -((ank[0] + ank[1]) / 2)[:2] + pelvis_offset(robot, Rot) - path
        root = root_pose(robot, Rot, ank, self.start + path, lift)

        # 발 고정 (retarget.foot_lock의 1~2, 4단계를 지난 프레임만으로)
        rel = np.array(ank)
        contact = root[2] + rel[:, 2] - robot.sole < FOOT_CONTACT
        if self.xy is None:
            self.xy, self.path0 = root[:2].copy(), root[:2].copy()
        held = [i for i in range(2) if contact[i] and self.lock[i] is not None]
        if held:
            first = min(held, key=lambda i: self.since[i])
            new = self.lock[first] - rel[first, :2]
            pull = root[:2] - new
            d = np.linalg.norm(pull)
            self.xy = new + (pull * FOOT_PULL / d if d > FOOT_PULL else pull)
        else:
            self.xy = self.xy + (root[:2] - self.path0)
        self.path0 = root[:2].copy()
        for i in range(2):
            if not contact[i]:
                self.lock[i] = None
            elif self.lock[i] is None:
                self.lock[i], self.since[i] = self.xy + rel[i, :2], self.n
            else:
                self.lock[i] = self.xy + rel[i, :2]          # 나중에 디딘 발은 다시 풀지 않아서 지금 자리로 따라감
        root[:2] = self.xy
        return root


# ---- 실행 ----------------------------------------------------------------
def landmarks_of(packet):
    """팀원 코드의 packet -> (world, img, vis) {관절 이름: 값}."""
    world, img, vis = {}, {}, {}
    for j in packet["landmarks"]:
        world[j["joint"]] = np.array([j["world_x"], j["world_y"], j["world_z"]], dtype=float)
        img[j["joint"]] = np.array([j["x_norm"], j["y_norm"]], dtype=float)
        vis[j["joint"]] = float(j["visibility"])
    return world, img, vis


def main():
    import cv2
    import mujoco.viewer
    sys.path.insert(0, str(Path(__file__).resolve().parent / "pose_extraction"))
    from total_pipeline import create_landmarker, pose_from_frame       # 팀원 코드

    robot = K1(XML)
    live = LiveRetarget(robot)
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    hinge = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    free = next(m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"웹캠 {CAM_INDEX}번을 열 수 없음. 파일 맨 위 CAM_INDEX를 바꿔 보세요.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last = None                                       # 사람을 못 잡은 프레임은 마지막으로 잡은 자세를 씀
    index, frames, t_report = 0, 0, time.perf_counter()
    print(f"[실시간] {DELAY}프레임 늦게 그림. 카메라 앞 2~3m에서 전신이 보이게 서 주세요. 종료: 미리보기 창에서 Q")
    with create_landmarker() as landmarker, mujoco.viewer.launch_passive(m, d) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        v.cam.distance, v.cam.elevation, v.cam.azimuth = CAM_DISTANCE, -8.0, 180.0
        t0, prev_ms = time.perf_counter(), -1
        while v.is_running():
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] > WIDTH:
                frame = cv2.resize(frame, (WIDTH, round(frame.shape[0] * WIDTH / frame.shape[1])))
            t = time.perf_counter() - t0
            prev_ms = max(prev_ms + 1, int(t * 1000))
            packet, overlay = pose_from_frame(frame, landmarker, index, t, prev_ms, "webcam")
            index += 1
            if packet["pose_detected"]:
                last = landmarks_of(packet)
            cv2.imshow("webcam (Q to quit)", overlay)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if last is None:
                continue
            result = live.push(t, *last)
            frames += 1
            if result is not None:
                q, root = result
                d.qpos[free:free + 7] = root[[0, 1, 2, 6, 3, 4, 5]]     # 쿼터니언 xyzw -> MuJoCo wxyz
                d.qpos[hinge] = q
                mujoco.mj_forward(m, d)
                v.sync()
            if time.perf_counter() - t_report > 5:
                print(f"[실시간] {frames / (time.perf_counter() - t_report):.1f} fps")
                frames, t_report = 0, time.perf_counter()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
