# Dancing Robot: 춤 영상 → Booster K1 리타게팅

사람이 춤추는 영상(또는 웹캠)에서 MediaPipe Pose로 관절 좌표를 뽑고, 이를 Booster K1(22 DoF) 휴머노이드의 관절각으로 바꿔 MuJoCo에서 재생합니다.
학습 모델 없이 프레임마다 관절각을 최적화하는 방식이며, 로봇의 위팔·아래팔·허벅지·정강이 방향과 손 위치가 사람과 같아지도록 맞추고, 사람의 이동과 점프에 맞춰 몸통을 움직입니다.

```
영상(MP4) 또는 웹캠 ─▶ pose_extraction/total_pipeline.py ─▶ CSV ─▶ retarget.py ─▶ MuJoCo 재생
웹캠 ─────────────────────────────────────────────────────────────▶ live.py ─────▶ MuJoCo 실시간
```

## 설치

Python 3.10에서 테스트했습니다 (numpy 1.26.4, scipy 1.15.3, mujoco 3.14.0).

```bash
pip install scipy mujoco
pip install -r pose_extraction/requirements.txt   # numpy, opencv, mediapipe (영상·웹캠 입력용)
```

모든 명령은 **레포 최상위 폴더에서** 실행합니다. 로봇 모델을 상대 경로(`robots/K1/K1_22dof.xml`)로 읽기 때문입니다.

## 실행 방법

### 1. 영상 → 로봇

```bash
# (1) 영상에서 관절 좌표 CSV 추출 → pose_extraction/output/pose_only/<이름>/<이름>_data.csv
python pose_extraction/total_pipeline.py --source dance.mp4

# (2) CSV를 K1 관절각으로 변환한 뒤 MuJoCo 뷰어에서 반복 재생
python retarget.py pose_extraction/output/pose_only/<이름>/<이름>_data.csv
```

모든 프레임을 먼저 변환한 뒤 재생하므로 재생 속도가 일정하고, 앞뒤 프레임을 쓰는 다듬기(아래 2~5단계)를 적용할 수 있습니다.
`retarget.py`에는 명령행 옵션이 없고, 재생 방식과 각 단계의 세기는 파일 맨 위 상수로 바꿉니다 (`PHYSICS = True`면 물리 재생).
`total_pipeline.py`의 옵션은 [`pose_extraction/README.md`](pose_extraction/README.md)를 참고하세요.

### 2. 웹캠 → 로봇 (실시간)

```bash
python live.py
```

카메라 앞 2~3 m에서 전신이 보이게 서면 로봇이 동작을 따라 합니다. 미리보기 창에서 `Q`를 누르거나 뷰어 창을 닫으면 종료합니다.
실시간에서는 미래 프레임이 없으므로 화면을 3프레임(`DELAY`) 늦게 그리고, 그 3프레임으로 좌표를 앞뒤 스무딩합니다. 팔다리 최적화는 `retarget.py`의 함수를 그대로 쓰며, 다음이 다릅니다.

- 깊이 정보가 없어 앞뒤 이동은 하지 않습니다 (좌우 이동, 점프, 앉기는 따라 함)
- 팔 튐 정리 대신 한 프레임 변화량을 `SPIKE_SPEED`로 제한합니다
- 발 고정은 먼저 디딘 발의 위치만 고정합니다 (발끝 방향 고정은 하지 않음)
- 사람 팔다리 길이는 지금까지 본 프레임의 중앙값을 씁니다

카메라 번호(`CAM_INDEX`)와 늦게 그릴 프레임 수 등은 `live.py` 맨 위 상수로 바꿉니다.

## 처리 순서 (`retarget.py`)

| 단계 | 함수 | 하는 일 | 주요 상수 |
|---|---|---|---|
| 0. 입력 정리 | `parse.read_mediapipe` | 좌표 스무딩, 가려진 관절은 더 강하게 스무딩, 화면 좌표와 깊이로 몸 이동 계산 | `SIGMA`, `SIGMA_HIDDEN` |
| 1. 프레임별 최적화 | `convert` | 팔다리 두 마디 방향을 사람과 맞춤. 팔은 손 위치도 같이 맞추고, 손 위치 오차가 크면 출발점 8개에서 다시 풀어 엉뚱한 자세에 갇히지 않게 함. 발바닥은 바닥과 평행, 머리는 얼굴 방향 | `W_HAND`, `HAND_RETRY`, `ARM_SEEDS`, `PRIOR`, `REG` |
| 2. 팔 튐 정리 | `smooth_jumps` | 팔 관절이 한 프레임에 45° 넘게 바뀐 곳을 앞뒤 프레임에 나눠 넘어가게 다시 풂 | `SPIKE`, `SPIKE_SPEED`, `SPIKE_REG`, `SPIKE_TRIES` |
| 3. 팔 떨림 줄이기 | `smooth_arms` | 팔 관절각을 시간 방향으로 스무딩 (떨림 대부분이 MediaPipe 입력에서 옴) | `ARM_SIGMA` (0이면 끔) |
| 4. 발 고정 | `foot_lock` | 디딘 발이 미끄러지거나 제자리에서 돌지 않게 몸통 위치와 다리를 고침. 몸을 크게 돌 때는 발로 천천히 피벗 | `FOOT_CONTACT`, `FOOT_PULL`, `YAW_PULL`, `YAW_RELEASE` |
| 5. 속도 제한 | `limit_speed` | 실제 K1 관절 속도 한계보다 빠른 곳을 한계 속도로 늦춤 | `MAX_SPEED` |

## 실행 로그 읽는 법

```
[가려짐] visibility < 0.5 인 값 317개 (3.2%) -> 강하게 스무딩해서 사용
[점프] 0.2~0.3s, 2.1~2.3s, 5.3~5.4s, 6.3~6.4s
[튐] 팔 관절이 한 프레임에 45도 넘게 바뀐 곳 17군데를 나눠서 넘어가게 함 (이제 한 프레임 최대 변화 43도)
[팔 떨림] 팔 관절 떨림 6.55도 -> 5.06도 (한 프레임 최대 변화 36도)
[발 고정] 디딘 발 미끄러짐 프레임당 11.9 mm -> 2.2 mm, 발끝 방향 변화 프레임당 3.16도 -> 1.77도, ...
[속도] K1 관절 속도 한계를 넘은 곳 5개를 한계 속도로 늦춤 (head_yaw 3, left_knee_pitch 1, right_knee_pitch 1)
```

| 줄 | 확인할 것 |
|---|---|
| `[가려짐]` | 비율이 높을수록(약 20% 이상) 팔이 뭉개지거나 늦게 따라올 수 있음 |
| `[점프]` | 원본 영상에서 실제로 뛴 시간과 맞는지 |
| `[튐]` | 처리 후 한 프레임 최대 변화가 45° 아래인지 |
| `[발 고정]` | 미끄러짐과 발끝 방향 변화가 둘 다 줄었는지 |
| `[속도]` | 격한 춤일수록 숫자가 커짐. 많으면 실제 로봇이 따라가기 어려운 구간이 많다는 뜻 |

## 현재 결과

네 곡 모두 처리 전 → 후 값입니다. sample5 붐바야가 가장 격한 춤입니다.

| 지표 | sample1 BAD | sample2 강남스타일 | sample4 Tell Me | sample5 붐바야 |
|---|---|---|---|---|
| 팔 관절이 45° 넘게 튄 곳 | 6 → 0 | 0 → 0 | 17 → 0 | 43 → 0 |
| 팔 떨림 | 4.67° → 3.57° | 3.99° → 3.21° | 6.55° → 5.06° | 6.68° → 5.28° |
| 팔 한 프레임 최대 변화 | 44° → 32° | 41° → 19° | 43° → 36° | 44° → 36° |
| 디딘 발 미끄러짐 (mm/프레임) | 8.7 → 2.2 | 17.1 → 2.0 | 11.9 → 2.2 | 10.2 → 2.1 |
| 디딘 발 끝 방향 변화 (°/프레임) | 2.32 → 1.21 | 4.83 → 2.39 | 3.16 → 1.77 | 2.93 → 1.74 |
| K1 속도 한계 넘은 곳 | 0 → 0 | 3 → 0 | 5 → 0 | 16 → 0 |

팔 한 프레임 최대 변화는 튐 정리 후 값 → 떨림 줄이기 후 값입니다.
손 위치 재시도(`HAND_RETRY`)로 붐바야에서 손이 10 cm 넘게 벗어난 프레임이 116 / 81 → 71 / 42 (왼손 / 오른손)로 줄었습니다.

샘플 CSV와 영상은 `.gitignore`로 레포에 올리지 않고 따로 공유합니다.

## CSV 입력 형식 (MediaPipe)

한 행에 프레임 하나의 관절 하나가 들어갑니다. 즉 프레임마다 33행이고, 쓰는 열은 다음과 같습니다 (다른 열은 무시합니다).
`pose_extraction/total_pipeline.py`가 만드는 CSV를 그대로 쓸 수 있습니다.

| 열 | 내용 |
|---|---|
| `frame` | 프레임 번호 |
| `time_sec` | 프레임 시간 (초) |
| `joint` | MediaPipe Pose 랜드마크 이름 (`NOSE`, `LEFT_SHOULDER`, … `RIGHT_FOOT_INDEX`) |
| `world_x`, `world_y`, `world_z` | world 좌표 (m, 골반 가운데가 원점, y가 아래) |
| `x_norm`, `y_norm` | 화면 좌표 (0~1) |
| `visibility` | 0~1 (낮으면 가려진 관절로 보고 더 강하게 스무딩) |
| `hip_center_depth` | (선택) 카메라에서 골반 가운데까지의 깊이. 모든 행에 있으면 앞뒤 이동에 쓰고, 없으면 좌우 이동과 높이만 따라 함 |

사람을 아직 잡지 못한 앞쪽 프레임(`world_x`가 빈 행)은 건너뜁니다.

## 파일별 역할

| 파일 | 역할 |
|---|---|
| `pose_extraction/` | **관절 추출.** 웹캠 또는 MP4에서 MediaPipe Pose로 33개 관절 좌표를 뽑아 CSV·JSONL·스켈레톤 영상으로 저장합니다. 자세한 내용은 [`pose_extraction/README.md`](pose_extraction/README.md) |
| `parse.py` | **입력 정리.** MediaPipe CSV를 읽고 스무딩한 뒤 사람의 화면 속 이동을 계산합니다. `read_mediapipe()`가 `(times, pts, track)`을 돌려줍니다. |
| `retarget.py` | **리타게팅 (영상용 실행 파일).** 위 처리 순서 1~5단계와 몸통 위치·회전, 이동·점프 처리를 하고 재생기를 부릅니다. |
| `live.py` | **실시간 리타게팅 (웹캠용 실행 파일).** `pose_extraction`의 관절 추출과 `retarget.py`의 최적화 함수를 써서 웹캠 동작을 바로 따라 합니다. |
| `k1_model.py` | K1 모델 도구입니다. 관절각을 넣으면 관절·손 위치와 발 방향을 돌려줍니다. 몸통은 공중에 고정한 모델입니다. |
| `BoosterK1.py` | 재생기입니다. `play_kinematic`(자세를 그대로 보여줌)과 `play_physics`(PD 제어로 물리 재생, 몸통 고정)를 제공합니다. |

## 로봇 모델

`robots/`는 [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets) (MIT, `LICENSE`)의 파일입니다.
관절 속도 한계(`MAX_SPEED`)는 같은 저장소의 `robots/K1/K1_22dof.urdf`에 있는 `<limit velocity>` 값입니다 (XML에는 없음).

K1 XML의 이름 주의: `elbow_pitch` = 실제로는 위팔 비틀기, `elbow_yaw` = 실제로는 팔꿈치 굽힘.
