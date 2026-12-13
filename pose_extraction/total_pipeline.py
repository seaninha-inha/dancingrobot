
# -*- coding: utf-8 -*-
"""
Total Pipeline
Webcam / MP4 -> MediaPipe Pose -> CSV / JSONL / Skeleton MP4

- 33개 관절 좌표 추출
- MediaPipe 2D / 3D 좌표 저장
- 사람 인식 실패 시 직전 관절 좌표 유지
- 웹캠 및 MP4 영상 입력 지원
- Depth Anything 미사용
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


# =========================================================
# 기본 설정
# =========================================================

ROOT = Path(__file__).resolve().parent

POSE_MODEL = ROOT / "pose_landmarker_full.task"

OUTPUT_ROOT = ROOT / "output" / "pose_only"

VISIBILITY_THRESHOLD = 0.3


# =========================================================
# MediaPipe 33개 관절
# =========================================================

JOINT_NAMES = [
    "NOSE",
    "LEFT_EYE_INNER",
    "LEFT_EYE",
    "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER",
    "RIGHT_EYE",
    "RIGHT_EYE_OUTER",
    "LEFT_EAR",
    "RIGHT_EAR",
    "MOUTH_LEFT",
    "MOUTH_RIGHT",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_PINKY",
    "RIGHT_PINKY",
    "LEFT_INDEX",
    "RIGHT_INDEX",
    "LEFT_THUMB",
    "RIGHT_THUMB",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
]


# =========================================================
# Skeleton 연결 구조
# =========================================================

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29),
    (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30),
    (30, 32), (28, 32),
]


# =========================================================
# CSV 컬럼
# =========================================================

CSV_FIELDS = [
    "video",
    "frame",
    "time_sec",
    "timestamp_ms",
    "joint_id",
    "joint",
    "x_norm",
    "y_norm",
    "mediapipe_z",
    "visibility",
    "world_x",
    "world_y",
    "world_z",
    "pose_detected",
    "landmark_valid",
    "carried_forward",
    "carried_from_frame",
    "processing_ms",
]


# =========================================================
# 출력 폴더 생성
# =========================================================

def unique_output_dir(base_name):

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    target = OUTPUT_ROOT / base_name

    n = 2

    while target.exists():
        target = OUTPUT_ROOT / f"{base_name}_run{n}"
        n += 1

    target.mkdir()

    return target


# =========================================================
# 좌표값 검사
# =========================================================

def finite_or_blank(value):

    if value is None:
        return ""

    try:
        value = float(value)
    except (ValueError, TypeError):
        return ""

    if not np.isfinite(value):
        return ""

    return value


# =========================================================
# MediaPipe 모델 생성
# =========================================================

def create_landmarker():

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(POSE_MODEL)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return vision.PoseLandmarker.create_from_options(options)


# =========================================================
# 프레임별 관절 추출
# =========================================================

def pose_from_frame(
    frame,
    landmarker,
    frame_index,
    time_sec,
    timestamp_ms,
    name,
):

    height, width = frame.shape[:2]

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb)
    )

    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )

    detected = bool(result.pose_landmarks)

    overlay = frame.copy()

    packet = {
        "source": name,
        "frame": frame_index,
        "time_sec": round(time_sec, 6),
        "timestamp_ms": timestamp_ms,
        "pose_detected": detected,
        "carried_forward": False,
        "carried_from_frame": None,
        "landmarks": [],
    }

    # 사람 인식 실패
    if not detected:
        return packet, overlay

    landmarks = result.pose_landmarks[0]

    if result.pose_world_landmarks:
        worlds = result.pose_world_landmarks[0]
    else:
        worlds = None

    # -----------------------------------------------------
    # Skeleton 선 그리기
    # -----------------------------------------------------

    for a, b in POSE_CONNECTIONS:

        p = landmarks[a]
        q = landmarks[b]

        if (
            p.visibility >= VISIBILITY_THRESHOLD
            and q.visibility >= VISIBILITY_THRESHOLD
        ):

            pxy = (
                int(p.x * width),
                int(p.y * height)
            )

            qxy = (
                int(q.x * width),
                int(q.y * height)
            )

            cv2.line(
                overlay,
                pxy,
                qxy,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

    # -----------------------------------------------------
    # 관절점 및 좌표 저장
    # -----------------------------------------------------

    for joint_id, landmark in enumerate(landmarks):

        px = int(landmark.x * width)
        py = int(landmark.y * height)

        valid = bool(
            landmark.visibility >= VISIBILITY_THRESHOLD
            and 0 <= px < width
            and 0 <= py < height
        )

        if valid:
            cv2.circle(
                overlay,
                (px, py),
                4,
                (0, 255, 255),
                -1,
                cv2.LINE_AA
            )

        if worlds is not None:
            world = worlds[joint_id]
        else:
            world = None

        packet["landmarks"].append({
            "joint_id": joint_id,
            "joint": JOINT_NAMES[joint_id],
            "x_norm": finite_or_blank(landmark.x),
            "y_norm": finite_or_blank(landmark.y),
            "mediapipe_z": finite_or_blank(landmark.z),
            "visibility": finite_or_blank(
                landmark.visibility
            ),
            "world_x": finite_or_blank(
                world.x if world else None
            ),
            "world_y": finite_or_blank(
                world.y if world else None
            ),
            "world_z": finite_or_blank(
                world.z if world else None
            ),
            "landmark_valid": valid,
        })

    return packet, overlay


# =========================================================
# 사람 인식 실패 시 직전 관절 좌표 유지
# =========================================================

def fill_missing_pose(
    packet,
    overlay,
    last_landmarks,
    last_detected_frame,
):

    # 사람이 정상 인식된 경우
    if packet["pose_detected"]:
        return packet, overlay

    # 이전에 인식한 좌표가 없으면 그대로 반환
    if last_landmarks is None:
        return packet, overlay

    # 직전 정상 인식 좌표 사용
    packet["carried_forward"] = True

    packet["carried_from_frame"] = last_detected_frame

    packet["landmarks"] = []

    for saved in last_landmarks:

        joint = saved.copy()

        # 이번 프레임에서 실제 인식한 좌표가 아님
        joint["landmark_valid"] = False

        packet["landmarks"].append(joint)

    # -----------------------------------------------------
    # 이전 좌표로 Skeleton 표시
    # -----------------------------------------------------

    h, w = overlay.shape[:2]

    for a, b in POSE_CONNECTIONS:

        p = packet["landmarks"][a]
        q = packet["landmarks"][b]

        if any(
            p[k] == "" or q[k] == ""
            for k in ("x_norm", "y_norm")
        ):
            continue

        pxy = (
            int(p["x_norm"] * w),
            int(p["y_norm"] * h)
        )

        qxy = (
            int(q["x_norm"] * w),
            int(q["y_norm"] * h)
        )

        # 주황색: 직전 프레임 좌표 사용
        cv2.line(
            overlay,
            pxy,
            qxy,
            (0, 180, 255),
            2,
            cv2.LINE_AA
        )

    cv2.putText(
        overlay,
        "LAST KNOWN POSE (NO DETECTION)",
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 180, 255),
        2,
        cv2.LINE_AA
    )

    return packet, overlay


# =========================================================
# CSV 저장
# =========================================================

def write_frame_rows(writer, packet, elapsed_ms):

    by_id = {
        j["joint_id"]: j
        for j in packet["landmarks"]
    }

    for i, name in enumerate(JOINT_NAMES):

        row = {
            "video": packet["source"],
            "frame": packet["frame"],
            "time_sec": packet["time_sec"],
            "timestamp_ms": packet["timestamp_ms"],
            "joint_id": i,
            "joint": name,
            "pose_detected": packet["pose_detected"],
            "landmark_valid": False,
            "carried_forward": packet["carried_forward"],
            "carried_from_frame": (
                packet["carried_from_frame"]
                if packet["carried_from_frame"] is not None
                else ""
            ),
            "processing_ms": round(elapsed_ms, 2),
        }

        row.update(by_id.get(i, {}))

        writer.writerow(row)


# =========================================================
# 메인 파이프라인
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Webcam / MP4 MediaPipe Pose Pipeline"
    )

    parser.add_argument(
        "--source",
        default="webcam",
        help="webcam 또는 input/동영상.mp4"
    )

    parser.add_argument(
        "--cam-index",
        type=int,
        default=0
    )

    parser.add_argument(
        "--width",
        type=int,
        default=480
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None
    )

    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None
    )

    parser.add_argument(
        "--preview",
        action="store_true"
    )

    parser.add_argument(
        "--no-video-save",
        action="store_true"
    )

    parser.add_argument(
        "--name",
        default=None
    )

    args = parser.parse_args()

    if not POSE_MODEL.is_file():
        parser.error(
            f"모델 파일 없음: {POSE_MODEL}"
        )

    if args.width < 64:
        parser.error("--width는 64 이상이어야 합니다")

    if args.max_frames is not None and args.max_frames < 0:
        parser.error("--max-frames는 0 이상이어야 합니다")

    if args.max_seconds is not None and args.max_seconds < 0:
        parser.error("--max-seconds는 0 이상이어야 합니다")

    # -----------------------------------------------------
    # 입력 종류 판별
    # -----------------------------------------------------

    is_webcam = args.source.lower() in (
        "webcam",
        "camera"
    )

    if args.max_frames is None:
        max_frames = 60 if is_webcam else 0
    else:
        max_frames = args.max_frames

    if args.max_seconds is None:
        max_seconds = 15.0 if is_webcam else 0.0
    else:
        max_seconds = args.max_seconds

    # -----------------------------------------------------
    # 웹캠 입력
    # -----------------------------------------------------

    if is_webcam:

        source = args.cam_index

        name = args.name or datetime.now().strftime(
            "webcam_%Y%m%d_%H%M%S"
        )

        cap = cv2.VideoCapture(
            source,
            cv2.CAP_DSHOW
        )

        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # -----------------------------------------------------
    # MP4 영상 입력
    # -----------------------------------------------------

    else:

        video_path = Path(args.source)

        if not video_path.is_absolute():
            video_path = ROOT / video_path

        if not video_path.is_file():
            parser.error(
                f"입력 영상 없음: {video_path}"
            )

        name = args.name or video_path.stem

        cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            "입력 영상 또는 카메라 열기 실패"
        )

    # -----------------------------------------------------
    # 출력 설정
    # -----------------------------------------------------

    out_dir = unique_output_dir(name)

    video_fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(video_fps) or video_fps <= 0:
        video_fps = 30.0

    if is_webcam:
        save_fps = 10.0
    else:
        save_fps = min(max(video_fps, 1.0), 30.0)

    writer = None

    frame_idx = 0

    recognized = 0

    carried_frames = 0

    # 마지막 정상 인식 좌표 기억
    last_landmarks = None
    last_detected_frame = None

    prev_timestamp = -1

    started = time.perf_counter()

    print("MediaPipe Pose Pipeline 시작")
    print("Depth Anything 미사용")
    print("결과 저장:", out_dir)

    # =====================================================
    # 프레임 처리 시작
    # =====================================================

    try:

        with create_landmarker() as landmarker:

            started = time.perf_counter()

            csv_path = out_dir / f"{name}_data.csv"

            jsonl_path = out_dir / f"{name}_frames.jsonl"

            with (
                csv_path.open(
                    "w",
                    encoding="utf-8-sig",
                    newline=""
                ) as csv_f,
                jsonl_path.open(
                    "w",
                    encoding="utf-8"
                ) as jsonl_f
            ):

                csv_writer = csv.DictWriter(
                    csv_f,
                    fieldnames=CSV_FIELDS
                )

                csv_writer.writeheader()

                while True:

                    if max_frames and frame_idx >= max_frames:
                        break

                    if (
                        is_webcam
                        and max_seconds
                        and time.perf_counter() - started >= max_seconds
                    ):
                        break

                    ok, captured = cap.read()

                    if not ok:
                        print("영상 종료 또는 카메라 읽기 실패")
                        break

                    # -------------------------------------
                    # 해상도 조절
                    # -------------------------------------

                    if captured.shape[1] > args.width:

                        new_h = max(
                            1,
                            round(
                                captured.shape[0]
                                * args.width
                                / captured.shape[1]
                            )
                        )

                        frame = cv2.resize(
                            captured,
                            (args.width, new_h),
                            interpolation=cv2.INTER_AREA
                        )

                    else:
                        frame = captured

                    # -------------------------------------
                    # 시간 정보
                    # -------------------------------------

                    if is_webcam:
                        time_sec = time.perf_counter() - started
                    else:
                        time_sec = frame_idx / video_fps

                    timestamp_ms = max(
                        prev_timestamp + 1,
                        int(round(time_sec * 1000))
                    )

                    prev_timestamp = timestamp_ms

                    # -------------------------------------
                    # MediaPipe 관절 추출
                    # -------------------------------------

                    t0 = time.perf_counter()

                    packet, overlay = pose_from_frame(
                        frame,
                        landmarker,
                        frame_idx,
                        time_sec,
                        timestamp_ms,
                        name
                    )

                    # -------------------------------------
                    # 인식 성공 / 실패 처리
                    # -------------------------------------

                    if packet["pose_detected"]:

                        last_landmarks = [
                            joint.copy()
                            for joint in packet["landmarks"]
                        ]

                        last_detected_frame = frame_idx

                    else:

                        packet, overlay = fill_missing_pose(
                            packet,
                            overlay,
                            last_landmarks,
                            last_detected_frame
                        )

                        if packet["carried_forward"]:
                            carried_frames += 1

                    elapsed_ms = (
                        time.perf_counter() - t0
                    ) * 1000

                    packet["processing_ms"] = round(
                        elapsed_ms,
                        2
                    )

                    recognized += int(
                        packet["pose_detected"]
                    )

                    # -------------------------------------
                    # CSV / JSONL 저장
                    # -------------------------------------

                    jsonl_f.write(
                        json.dumps(
                            packet,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    write_frame_rows(
                        csv_writer,
                        packet,
                        elapsed_ms
                    )

                    if frame_idx % 10 == 0:
                        csv_f.flush()
                        jsonl_f.flush()

                    # -------------------------------------
                    # Skeleton 영상 저장
                    # -------------------------------------

                    if not args.no_video_save:

                        if writer is None:

                            height, width = overlay.shape[:2]

                            video_output = (
                                out_dir / f"{name}_skeleton.mp4"
                            )

                            writer = cv2.VideoWriter(
                                str(video_output),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                save_fps,
                                (width, height)
                            )

                            if not writer.isOpened():
                                raise RuntimeError(
                                    "스켈레톤 영상 저장 실패"
                                )

                        writer.write(overlay)

                    # -------------------------------------
                    # 미리보기
                    # -------------------------------------

                    if args.preview:

                        cv2.imshow(
                            "MediaPipe Pose Only (Q to quit)",
                            overlay
                        )

                        if (
                            cv2.waitKey(1) & 0xFF
                        ) == ord("q"):
                            frame_idx += 1
                            break

                    frame_idx += 1

                    if frame_idx % 10 == 0:
                        print(
                            f"처리 {frame_idx}프레임 / "
                            f"인식 {recognized}프레임 / "
                            f"{elapsed_ms:.1f}ms"
                        )

    except KeyboardInterrupt:
        print(
            "사용자가 종료했습니다. "
            "지금까지 추출한 결과를 저장합니다."
        )

    finally:

        cap.release()

        if writer is not None:
            writer.release()

        if args.preview:
            cv2.destroyAllWindows()

    # =====================================================
    # 완료
    # =====================================================

    print()
    print("=" * 60)
    print("모든 처리 완료")
    print(f"전체 프레임: {frame_idx}")
    print(f"정상 인식: {recognized}")
    print(f"이전 좌표 사용: {carried_frames}")
    print(f"저장 폴더: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
