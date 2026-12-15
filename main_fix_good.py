"""주차 통합 앱: EasyOCR 한국어 + 입출차 차단봉.
기존 core.py, parking.db, plate_rois.json과 같은 폴더에 저장.
초기 준비: python main_fix_good.py --prepare-ocr (인터넷 필요)
실행: python main_fix_good.py (모델 준비 후 오프라인 가능)
닫힘 70도 / 열림 110도, 차량 10cm 이내 감지 후 비움 3초.
"""
import re
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import time
import json
import math
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import cv2

from core import Parking
import threading
import queue
import base64
import logging
from logging.handlers import RotatingFileHandler


# ==================================================
# 설정
# ==================================================
PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "parking.db"

# 현재 정상 작동하는 카메라 경로로 설정
ENTRY_DEVICE = "/dev/video0"
EXIT_DEVICE = "/dev/video2"
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 15
# 카메라가 고정된 주차 차선에서는 자동 사각형 탐지보다 보정된 번호판 영역이
# 훨씬 정확하다. GUI에서 한 번 지정하면 이 파일에 저장된다.
ROI_CONFIG_PATH = PROJECT_DIR / "plate_rois.json"
PREVIEW_WIDTH = 384
PREVIEW_HEIGHT = 216

PLATE_PATTERN = r"[0-9]{2,3}[가-힣][0-9]{4}"

REQUIRED_COUNT = 2
OCR_INTERVAL = 0.25
LOST_SECONDS = 3.0
MIN_OVERLAP = 0.3
TRACK_GRACE = 0.8
DISTANCE_LOG_INTERVAL = 0.5


def load_rois():
    """잘못된 설정은 무시하고 유효한 영역만 읽는다."""
    try:
        data = json.loads(ROI_CONFIG_PATH.read_text(encoding="utf-8"))
        result = {}
        if not isinstance(data, dict):
            return result
        for key, value in data.items():
            if key not in ("0", "1") or not isinstance(value, dict):
                continue
            spec = {k: int(value[k]) for k in ("x", "y", "w", "h", "frame_w", "frame_h")}
            if (min(spec["x"], spec["y"]) >= 0
                    and min(spec[k] for k in ("w", "h", "frame_w", "frame_h")) > 0):
                result[int(key)] = spec
        return result
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return {}


def save_rois(rois):
    temporary = ROI_CONFIG_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps({str(k): v for k, v in rois.items()},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(ROI_CONFIG_PATH)


def roi_for_frame(spec, frame):
    """저장 시점의 해상도에서 현재 프레임 해상도로 ROI를 비율 보정한다."""
    if not spec:
        return None
    frame_h, frame_w = frame.shape[:2]
    saved_w = max(1, int(spec.get("frame_w", frame_w)))
    saved_h = max(1, int(spec.get("frame_h", frame_h)))
    x = round(int(spec["x"]) * frame_w / saved_w)
    y = round(int(spec["y"]) * frame_h / saved_h)
    w = round(int(spec["w"]) * frame_w / saved_w)
    h = round(int(spec["h"]) * frame_h / saved_h)
    x = max(0, min(x, frame_w - 1))
    y = max(0, min(y, frame_h - 1))
    w = max(1, min(w, frame_w - x))
    h = max(1, min(h, frame_h - y))
    return x, y, w, h


def log(message):
    logging.getLogger('parking').info(message)


def setup_logging():
    logger = logging.getLogger('parking')
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return
    formatter = logging.Formatter('%(asctime)s %(message)s', datefmt='%H:%M:%S')
    console = logging.StreamHandler(__import__('sys').stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)
    try:
        file_handler = RotatingFileHandler(PROJECT_DIR / 'parking_runtime.log',
            maxBytes=2_000_000, backupCount=2, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:
        log(f'로그 파일 생성 실패: {exc}')



def open_camera(device, name):
    cam = cv2.VideoCapture(device, cv2.CAP_V4L2)

    if not cam.isOpened():
        cam.release()
        raise RuntimeError(
            f"{name} 카메라를 열 수 없습니다: {device}"
        )

    cam.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"),
    )
    # 번호판의 글자 높이를 확보해야 Tesseract가 숫자와 한글을 구분할 수 있다.
    # 지원하지 않는 USB 카메라는 실제 적용된 해상도를 아래 로그로 알려 준다.
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cam.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    fourcc = int(cam.get(cv2.CAP_PROP_FOURCC))
    format_name = "".join(
        chr((fourcc >> (8 * i)) & 255)
        for i in range(4)
    )

    width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cam.get(cv2.CAP_PROP_FPS)

    print(
        f"{name}: {device}, 형식={format_name!r}, "
        f"해상도={width}x{height}, FPS={fps}",
        flush=True,
    )

    if format_name != "MJPG":
        print(f"주의: {name}에 MJPG가 적용되지 않았습니다.")

    return cam


def overlap_ratio(a, b):
    x1, y1, w1, h1 = a
    x2, y2, w2, h2 = b

    width = max(
        0, min(x1 + w1, x2 + w2) - max(x1, x2)
    )
    height = max(
        0, min(y1 + h1, y2 + h2) - max(y1, y2)
    )

    intersection = width * height
    union = w1 * h1 + w2 * h2 - intersection

    return intersection / union if union > 0 else 0.0


def find_candidates(frame):
    """번호판 비율의 사각형을 찾고, 겹치는 후보는 하나만 남긴다."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    edges = cv2.Canny(gray, 60, 170)
    # 글자 경계가 끊겨 있어도 번호판 외곽을 하나의 윤곽으로 묶는다.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 800 or h < 20:
            continue
        ratio = w / h
        # 국내 승용차 번호판은 대체로 3:1~6.5:1이다.
        if not 3.0 <= ratio <= 6.5:
            continue
        contour_area = cv2.contourArea(contour)
        if contour_area < area * 0.08:
            continue
        boxes.append((x, y, w, h))

    boxes.sort(
        key=lambda box: box[2] * box[3],
        reverse=True,
    )

    selected = []

    for box in boxes:
        if any(
            overlap_ratio(box, other) > 0.8
            for other in selected
        ):
            continue

        selected.append(box)

        if len(selected) >= 3:
            break

    return selected


def plate_from_ocr(raw):
    """전체 번호만 허용한다. 숫자를 잘라내거나 한글을 추측하지 않는다."""
    text = re.sub(r"\s+", "", raw).strip(".·,;:'\"[](){}<>|!_—-")
    return text if re.fullmatch(PLATE_PATTERN, text) else None


# EasyOCR: 한국어 신경망을 한 번 로드하고 번호판 영역만 인식한다.
# 최초 1회: python main_fix_good.py --prepare-ocr
OCR_MODEL_DIR = PROJECT_DIR / 'easyocr_models'
OCR_MIN_CONFIDENCE = 0.35
_OCR_READER = None
_OCR_INIT_LOCK = threading.Lock()


def get_ocr_reader(download=False):
    global _OCR_READER
    with _OCR_INIT_LOCK:
        if _OCR_READER is None:
            try:
                import torch
                import easyocr
            except Exception as exc:
                raise RuntimeError(f'EasyOCR/PyTorch 불러오기 실패. 설치 환경을 확인하세요: {exc}') from exc
            torch.set_num_threads(2)
            log('[OCR] 한국어 EasyOCR 모델 로딩 중…')
            try:
                _OCR_READER = easyocr.Reader(
                    ['ko', 'en'], gpu=False, detector=False, recognizer=True,
                    model_storage_directory=str(OCR_MODEL_DIR),
                    user_network_directory=str(OCR_MODEL_DIR / 'user_network'),
                    download_enabled=download, verbose=download,
                )
            except Exception as exc:
                raise RuntimeError(
                    'EasyOCR 모델 준비 실패. 같은 환경에서 먼저 '
                    'python main_fix_good.py --prepare-ocr 를 실행하세요. '
                    f'상세: {exc}'
                ) from exc
            log('[OCR] EasyOCR 준비 완료 / CPU 2스레드 / 문자 인식 전용')
        return _OCR_READER


def prepare_plate_images(crop):
    """흰 번호판의 기울기를 보정. 잘못된 사각형이면 원본 영역 유지."""
    if crop is None or not crop.size:
        raise ValueError('빈 번호판 영상')
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    import numpy as np
    best = None
    best_area = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < gray.size * 0.3:
            continue
        poly = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            continue
        points = poly.reshape(4, 2).astype('float32')
        sums = points.sum(axis=1)
        diff = np.diff(points, axis=1).ravel()
        quad = np.array([points[sums.argmin()], points[diff.argmin()],
                         points[sums.argmax()], points[diff.argmax()]], dtype='float32')
        if len(np.unique(quad, axis=0)) != 4:
            continue
        width = int(max(np.linalg.norm(quad[1]-quad[0]), np.linalg.norm(quad[2]-quad[3])))
        height = int(max(np.linalg.norm(quad[3]-quad[0]), np.linalg.norm(quad[2]-quad[1])))
        if height < 16 or not 2.5 <= width / height <= 7:
            continue
        if area > best_area:
            dest = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype='float32')
            best = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(quad, dest),
                                       (width,height), borderMode=cv2.BORDER_REPLICATE)
            best_area = area
    corrected = best if best is not None else gray
    # 글자의 획을 과도하게 굵게/날카롭게 만들지 않는다.
    def scale_image(image):
        factor = min(3.0, 80.0 / image.shape[0], 1000.0 / image.shape[1])
        image = cv2.resize(image, None, fx=factor, fy=factor,
                           interpolation=cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA)
        return cv2.copyMakeBorder(image, 6,6,8,8,cv2.BORDER_CONSTANT,value=255)
    first = scale_image(corrected)
    # 두 번째 시도는 원본 구도로 남겨 잘못된 보정에 대한 대안으로 사용한다.
    second = scale_image(gray) if best is not None else cv2.createCLAHE(2.0,(8,8)).apply(first)
    return first, second


def read_plate(crop, stop_event=None):
    """한 촬영은 한 표만 제공한다. 모델 점수는 실제 정답 확률이 아니다."""
    reader = get_ocr_reader(download=False)
    images = prepare_plate_images(crop)
    best_raw = ''
    best_score = -1.0
    best_image = images[0]
    started = time.monotonic()
    for image in images:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError('OCR 종료 요청')
        h, w = image.shape
        results = reader.recognize(
            image, horizontal_list=[[0,w,0,h]], free_list=[],
            decoder='greedy', batch_size=1, workers=0,
            detail=1, paragraph=False,
        )
        for _, raw, confidence in results:
            confidence = float(confidence)
            plate = plate_from_ocr(raw)
            log(f'[EasyOCR] 원문={raw!r} / 점수={confidence:.3f} / {time.monotonic()-started:.2f}초')
            if confidence > best_score:
                best_raw, best_score, best_image = raw, confidence, image
            if plate is not None and confidence >= OCR_MIN_CONFIDENCE:
                return raw, plate, image
    return best_raw, None, best_image


class CameraState:
    """입구와 출구의 인식 상태를 각각 관리."""

    def __init__(self, name, window):
        self.name = name
        self.window = window
        self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        self.target = None
        self.visible = None
        self.last_seen = 0.0
        self.last_plate = None
        self.count = 0
        self.confirmed = None
        self.result = ""
        self.lost_invalidated = False
        self.next_ocr = 0.0
        self.blank_count = 0
        self.last_emitted = None
        self.last_emitted_at = -float("inf")

    def retry_registration(self, now):
        # DB가 보류한 요청은 성공한 중복 요청과 다르다. 다시 2회 확인을 허용한다.
        self.generation += 1  # 이전 OCR 작업의 늦은 결과도 무효화
        self.confirmed = None
        self.count = 0
        self.last_plate = None
        self.blank_count = 0
        self.last_emitted = None
        self.last_emitted_at = -float('inf')
        self.next_ocr = now + 2.0

    def accept(self, plate, now):
        if plate is None:
            self.count = 0
            self.last_plate = None
            self.blank_count += 1
            if self.blank_count >= 3:
                self.confirmed = None
            return False
        self.blank_count = 0
        if plate == self.confirmed:
            self.count = REQUIRED_COUNT
            self.last_plate = plate
            return False
        self.count = min(REQUIRED_COUNT, self.count + 1) if plate == self.last_plate else 1
        self.last_plate = plate
        if self.count < REQUIRED_COUNT:
            return False
        if plate == self.last_emitted and now - self.last_emitted_at < 15:
            return False
        self.confirmed = self.last_emitted = plate
        self.last_emitted_at = now
        return True

    def update(self, boxes, now):
        was_visible = self.visible is not None
        self.visible = None

        if self.target is None and boxes:
            self.target = boxes[0]
            self.last_seen = now
            self.generation += 1

        if self.target is not None and boxes:
            best = max(
                boxes,
                key=lambda box: overlap_ratio(self.target, box),
            )

            if overlap_ratio(self.target, best) >= MIN_OVERLAP:
                self.target = best
                self.visible = best
                self.last_seen = now
                self.lost_invalidated = False

        if self.target is not None and self.visible is None:
            if now - self.last_seen >= TRACK_GRACE and not self.lost_invalidated:
                self.lost_invalidated = True
                self.generation += 1
                self.last_plate = None
                self.count = 0

            if now - self.last_seen >= LOST_SECONDS:
                self.reset()
                print(
                    f"[{self.name}] 다음 번호판을 기다립니다.",
                    flush=True,
                )



class CameraService:
    """Worker owns cameras; GUI owns Tk and SQLite. No DB access here."""
    def __init__(self, rois=None):
        self.events = queue.Queue()
        self.commands = queue.Queue()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.previews = {}
        self.frame_sizes = {}
        self.rois = dict(rois or {})
        self.epoch = 0
        self.error = None
        self.ocr_previews = {}
        self.thread = threading.Thread(target=self.run, daemon=True)

    def reset(self):
        self.epoch += 1
        self.commands.put(("reset", self.epoch))

    def snapshot(self):
        with self.lock:
            return dict(self.previews)

    def frame_sizes_snapshot(self):
        with self.lock:
            return dict(self.frame_sizes)

    def update_rois(self, rois):
        """GUI에서 바꾼 보정 영역을 안전하게 다음 프레임부터 적용한다."""
        with self.lock:
            self.rois = dict(rois)
        # 이전 영역으로 진행 중이던 OCR 결과는 절대로 등록에 쓰지 않는다.
        self.reset()

    def run(self):
        cams = []
        pool = ThreadPoolExecutor(max_workers=1)
        states = [CameraState("입구", "Entry"), CameraState("출구", "Exit")]
        future = None
        owner = 0
        generation = 0
        epoch = 0
        job_epoch = 0
        next_camera = 0
        last_preview = 0
        last_report = 0
        try:
            cv2.setNumThreads(1)
            # 모델을 준비하지 못해도 GPIO 오류와 구분해서 원인을 표시한다.
            import importlib.util
            if importlib.util.find_spec('easyocr') is None:
                raise RuntimeError('EasyOCR 미설치: 설치한 OCR 가상환경에서 실행하세요.')
            if not (OCR_MODEL_DIR / 'korean_g2.pth').is_file():
                raise RuntimeError('먼저 python main_fix_good.py --prepare-ocr 를 실행하세요.')
            cams.append(open_camera(ENTRY_DEVICE, "입구"))
            cams.append(open_camera(EXIT_DEVICE, "출구"))
            self.events.put(("info", "카메라 연결 완료. 번호판을 보여주세요."))
            while not self.stop_event.is_set():
                while True:
                    try:
                        command = self.commands.get_nowait()
                    except queue.Empty:
                        break
                    if command[0] == "retry":
                        lane = command[1]
                        states[lane].retry_registration(time.monotonic())
                        continue
                    _, epoch = command
                    for state in states:
                        state.reset()
                frames = []
                boxes_list = []
                for i, cam in enumerate(cams):
                    ok, frame = cam.read()
                    if not ok or frame is None:
                        raise RuntimeError(f"{states[i].name} 영상 읽기 실패. USB와 장치 경로를 확인하세요.")
                    with self.lock:
                        roi_spec = self.rois.get(i)
                    manual_roi = roi_for_frame(roi_spec, frame)
                    # 보정된 ROI가 있으면 자동 사각형 탐지를 완전히 우회한다.
                    # 고정된 차선 카메라에서 오탐을 가장 확실하게 줄이는 방법이다.
                    boxes = [manual_roi] if manual_roi is not None else find_candidates(frame)
                    states[i].update(boxes, time.monotonic())
                    frames.append(frame)
                    boxes_list.append(boxes)
                    with self.lock:
                        self.frame_sizes[i] = (frame.shape[1], frame.shape[0])

                if future is not None and future.done():
                    state = states[owner]
                    valid = (job_epoch == epoch and generation == state.generation
                             and time.monotonic() - state.last_seen < TRACK_GRACE
                             and not self.stop_event.is_set())
                    try:
                        raw, plate, ocr_image = future.result()
                        log(f"[OCR {state.name}] 원문={raw!r} / 번호={plate} / 결과사용={valid}")
                        h, w = ocr_image.shape[:2]
                        preview = cv2.resize(ocr_image, (min(w, 700), max(1, round(h * min(w,700) / w))))
                        ok, encoded = cv2.imencode('.png', preview)
                        if ok:
                            with self.lock:
                                self.ocr_previews[owner] = base64.b64encode(encoded.tobytes()).decode('ascii')
                        if valid:
                            accepted = state.accept(plate, time.monotonic())
                            self.events.put(("ocr", owner, raw, plate, state.count, state.confirmed))
                            if accepted:
                                self.events.put(("plate", owner, plate, epoch, time.monotonic()))
                            log(f"[OCR {state.name}] {plate} 연속 {state.count}/{REQUIRED_COUNT}")
                    except Exception as exc:
                        if valid:
                            state.last_plate = None
                            state.count = 0
                            self.events.put(("info", f"{state.name} OCR 오류: {exc}"))
                    future = None
                    state.next_ocr = time.monotonic() + OCR_INTERVAL

                if time.monotonic() - last_report >= 3:
                    log(' | '.join(f"[카메라 {st.name}] 후보={len(boxes_list[i])}, 추적={st.visible is not None}, 확정={st.confirmed}" for i, st in enumerate(states)))
                    last_report = time.monotonic()
                if future is None:
                    for offset in range(2):
                        i = (next_camera + offset) % 2
                        state = states[i]
                        if (state.visible is None
                                or time.monotonic() < state.next_ocr):
                            continue
                        x, y, w, h = state.visible
                        crop = frames[i][y:y+h, x:x+w].copy()
                        if not crop.size:
                            continue
                        owner, generation, job_epoch = i, state.generation, epoch
                        future = pool.submit(read_plate, crop, self.stop_event)
                        next_camera = (i + 1) % 2
                        break

                if time.monotonic() - last_preview >= 0.15:
                    previews = {}
                    for i, state in enumerate(states):
                        display = frames[i].copy()
                        if state.visible is not None:
                            x, y, w, h = state.visible
                            cv2.rectangle(display, (x,y), (x+w,y+h), (0,255,255), 2)
                        text = "READ" if state.confirmed else f"CHECK {state.count}/{REQUIRED_COUNT}"
                        cv2.putText(display, text, (10,25), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0,255,255), 2)
                        display = cv2.resize(display, (PREVIEW_WIDTH, PREVIEW_HEIGHT))
                        ok, encoded = cv2.imencode(".png", display)
                        if ok:
                            previews[i] = base64.b64encode(encoded.tobytes()).decode("ascii")
                    with self.lock:
                        self.previews = previews
                    last_preview = time.monotonic()
        except Exception as exc:
            self.error = str(exc)
            log(f'[카메라 오류] {exc}')
            self.events.put(("error", self.error))
        finally:
            for cam in cams:
                cam.release()
            pool.shutdown(wait=True)
            self.events.put(("stopped",))

from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox
from core import Parking

LABELS = {'PARKED': '주차 중', 'WAITING': '결제 대기', 'PAID': '출차 대기', 'EXITED': '출차 완료'}


def timestamp(value):
    return datetime.fromtimestamp(value).strftime('%m-%d %H:%M:%S') if value is not None else '-'



# ===== 실제 차단봉 설정 (BCM GPIO 번호) =====
SERVO_PIN = 18
TRIG_PIN = 23
ECHO_PIN = 24
CLOSED_ANGLE = 70
OPEN_ANGLE = 115
VEHICLE_CM = 10.0
MIN_DISTANCE_CM = 2.0
# HC-SR04 계열의 일반적인 유효 최대 거리. 기존 100cm 제한 때문에
# 빈 차선의 반사판이 멀면 정상 거리도 '측정 실패'로 버려졌습니다.
MAX_DISTANCE_CM = 400.0
CLEAR_SECONDS = 3.0
MOVE_SECONDS = 0.7


class GateLogic:
    """측정 실패는 빈 공간으로 간주하지 않는 상태 기계."""
    def __init__(self):
        self.state = 'UNINITIALIZED'
        self.visit_id = None
        self.seen = False
        self.near_count = 0
        self.clear_since = None
        self.deadline = 0
        self.last_sample = None

    def request(self, command, visit_id, now):
        if command == 'initialize' and self.state == 'UNINITIALIZED':
            self.state = 'INITIALIZING'
            self.clear_since = None
            return None
        if command == 'open' and self.state in ('CLOSED', 'UNINITIALIZED'):
            self.visit_id = visit_id
            self.seen = False
            self.near_count = 0
            self.clear_since = None
            self.state = 'OPENING'
            self.deadline = now + MOVE_SECONDS
            return ('move', OPEN_ANGLE)
        return None

    def sample(self, distance, now):
        actions = []
        if self.last_sample is not None and now - self.last_sample > 0.3:
            self.clear_since = None
            self.near_count = 0
        self.last_sample = now
        valid = distance is not None and math.isfinite(distance) and MIN_DISTANCE_CM <= distance <= MAX_DISTANCE_CM
        near = valid and distance <= VEHICLE_CM
        clear = valid and distance > VEHICLE_CM

        if self.state in ('OPENING', 'OPEN'):
            self.near_count = self.near_count + 1 if near else 0
            if self.near_count >= 2:
                self.seen = True

        if self.state == 'OPENING':
            if now >= self.deadline:
                actions.append(('detach', None))
                self.state = 'OPEN'
            return actions

        if self.state in ('OPEN', 'INITIALIZING'):
            allowed = self.state == 'INITIALIZING' or self.visit_id is None or self.seen
            if clear and allowed:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= CLEAR_SECONDS:
                    self.state = 'CLOSING'
                    self.deadline = now + MOVE_SECONDS
                    actions.append(('move', CLOSED_ANGLE))
            else:
                self.clear_since = None

        elif self.state == 'CLOSING':
            if not clear:
                # 닫히는 도중 차량 재감지 또는 센서 실패 -> 다시 열기
                self.state = 'OPENING'
                self.deadline = now + MOVE_SECONDS
                self.clear_since = None
                actions.append(('move', OPEN_ANGLE))
            elif now >= self.deadline:
                actions.append(('detach', None))
                self.state = 'CLOSED'
                if self.visit_id is not None:
                    actions.append(('passed', self.visit_id))
                    self.visit_id = None
        return actions



class EchoDistance:
    """강의와 같은 DistanceSensor 측정, 매 측정의 성공/실패와 시각을 보존."""
    def __init__(self, factory):
        from gpiozero import DistanceSensor
        self.last_status = '센서 준비 중'
        self.condition = threading.Condition()
        self.sequence = 0
        self.consumed = 0
        self.latest = (None, 0.0)
        owner = self

        class FreshDistanceSensor(DistanceSensor):
            # gpiozero 2.0.1의 _read 결과를 보존한다. distance 속성의 평균
            # 큐는 실패(None)를 버려 과거 정상값을 계속 반환할 수 있다.
            def _read(self):
                try:
                    value = super()._read()
                except Exception:
                    value = None
                    raise
                finally:
                    with owner.condition:
                        owner.latest = (value, time.monotonic())
                        owner.sequence += 1
                        owner.condition.notify_all()
                return value

        self.sensor = FreshDistanceSensor(
            echo=ECHO_PIN, trigger=TRIG_PIN,
            max_distance=MAX_DISTANCE_CM / 100.0,
            threshold_distance=VEHICLE_CM / 100.0,
            queue_len=1, partial=True, pin_factory=factory,
        )

    def measure(self):
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != self.consumed, timeout=0.2)
            if self.sequence == self.consumed:
                self.last_status = '새 측정 없음'
                return None
            self.consumed = self.sequence
            value, measured_at = self.latest
        if value is None or time.monotonic() - measured_at > 0.3:
            self.last_status = 'ECHO 측정 실패 또는 오래된 결과'
            return None
        cm = value * MAX_DISTANCE_CM
        if not math.isfinite(cm) or not MIN_DISTANCE_CM <= cm <= MAX_DISTANCE_CM:
            self.last_status = '유효 범위 밖'
            return None
        self.last_status = '정상 (새 측정)'
        return cm

    def close(self):
        self.sensor.close()


class GateHardware:
    def __init__(self):
        self.commands = queue.Queue()
        self.events = queue.Queue()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.view = ('STARTING', None, False, 0.0, '')
        self.thread = threading.Thread(target=self.run, daemon=True)

    def snapshot(self):
        with self.lock:
            return self.view

    def request(self, command, visit_id=None):
        self.commands.put((command, visit_id))

    def run(self):
        factory = servo = ranger = None
        logic = GateLogic()
        last_log = 0
        previous_phase = None
        try:
            from gpiozero import AngularServo
            from gpiozero.pins.lgpio import LGPIOFactory
            factory = LGPIOFactory()
            servo = AngularServo(SERVO_PIN, min_angle=0, max_angle=180,
                initial_angle=None, min_pulse_width=0.0005,
                max_pulse_width=0.0025, pin_factory=factory)
            ranger = EchoDistance(factory)
            log("[GPIO] 연결 완료: 서보18 / TRIG23 / ECHO24")
            while not self.stop_event.is_set():
                actions = []
                try:
                    command, visit_id = self.commands.get_nowait()
                except queue.Empty:
                    pass
                else:
                    action = logic.request(command, visit_id, time.monotonic())
                    if action:
                        actions.append(action)
                    elif command == 'open':
                        self.events.put(('rejected', logic.state))
                distance = ranger.measure()
                now = time.monotonic()
                actions.extend(logic.sample(distance, now))
                for kind, value in actions:
                    if kind == 'move':
                        servo.angle = value
                        logic.deadline = time.monotonic() + MOVE_SECONDS
                        log(f'[차단봉] {value}도 이동 명령')
                    elif kind == 'detach':
                        servo.detach()
                        log('[차단봉] 이동 대기 완료, PWM 신호 해제')
                    elif kind == 'passed':
                        self.events.put(('passed', value))
                elapsed = 0 if logic.clear_since is None else now - logic.clear_since
                with self.lock:
                    self.view = (logic.state, distance, logic.seen, elapsed, ranger.last_status)
                if now - last_log >= DISTANCE_LOG_INTERVAL or previous_phase != logic.state:
                    reading = '측정 실패(차량 없음으로 처리하지 않음)' if distance is None else f'{distance:.1f}cm'
                    log(f'[초음파] {reading} | 원인={ranger.last_status} | 상태={logic.state} | 차량감지={logic.seen} | 비움={min(elapsed,3):.1f}/3초')
                    last_log = now
                    previous_phase = logic.state
                self.stop_event.wait(0.07)
        except Exception as exc:
            with self.lock:
                self.view = ('ERROR', None, False, 0, str(exc))
            log(f'[GPIO 오류] {exc}')
            self.events.put(('error', str(exc)))
        finally:
            for device in (ranger, servo):
                if device is not None:
                    device.close()
            if factory is not None:
                factory.close()



class App:
    def __init__(self, root):
        self.root = root
        self.parking = Parking(DB_PATH)
        root.title('주차 정산 시스템 | EasyOCR 한국어 · 입출차 차단봉')
        root.geometry(f'{min(1100, root.winfo_screenwidth()-40)}x{min(950, root.winfo_screenheight()-80)}')
        root.minsize(800, 600)
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TButton', padding=8)
        style.configure('Treeview', rowheight=28)
        scroll = tk.Canvas(root, highlightthickness=0)
        scrollbar = ttk.Scrollbar(root, orient='vertical', command=scroll.yview)
        scrollbar.pack(side='right', fill='y')
        scroll.pack(side='left', fill='both', expand=True)
        scroll.configure(yscrollcommand=scrollbar.set)
        outer = ttk.Frame(scroll, padding=16)
        outer_id = scroll.create_window((0,0), window=outer, anchor='nw')
        outer.bind('<Configure>', lambda e: scroll.configure(scrollregion=scroll.bbox('all')))
        scroll.bind('<Configure>', lambda e: scroll.itemconfigure(outer_id, width=e.width))
        ttk.Label(outer, text='무인 주차 정산 시스템', font=('', 22, 'bold')).pack(anchor='w')
        ttk.Label(outer, text='카메라 자동 인식 · 모의 결제 · 실제 서보/초음파 연동').pack(anchor='w', pady=(5, 15))
        self.gate = GateHardware()
        self.pending_pass = None
        self.gate_reserved = False
        self.camera = None
        self.closing = False
        self.payment_dialog = False
        self.preview_images = {}
        self.ocr_window = None
        self.ocr_image_labels = []
        self.ocr_photos = {}
        self.rois = load_rois()
        self.roi_edit_lane = None
        self.roi_drag_start = None
        video_row = ttk.Frame(outer)
        video_row.pack(fill='x')
        self.video_labels = []
        self.ocr_labels = []
        self.registration_status = ['', '']
        for lane, title in enumerate(('입구 카메라', '출구 카메라')):
            group = ttk.LabelFrame(video_row, text=title, padding=4)
            group.pack(side='left', expand=True)
            label = ttk.Label(group, text='카메라 시작 대기', anchor='center')
            label.pack()
            label.bind('<ButtonPress-1>', lambda event, n=lane: self.roi_press(n, event))
            label.bind('<ButtonRelease-1>', lambda event, n=lane: self.roi_release(n, event))
            self.video_labels.append(label)
            info = tk.StringVar(value='인식 대기')
            ttk.Label(group, textvariable=info).pack()
            self.ocr_labels.append(info)
        camera_controls = ttk.Frame(outer)
        camera_controls.pack(fill='x', pady=5)
        ttk.Button(camera_controls, text='카메라 시작 / 재연결', command=self.start_cameras).pack(side='left')
        ttk.Button(camera_controls, text='카메라 중지', command=self.stop_cameras).pack(side='left', padx=5)
        ttk.Button(camera_controls, text='OCR 초기화', command=self.reset_cameras).pack(side='left')
        ttk.Button(camera_controls, text='OCR 입력 영상 확인', command=self.show_ocr).pack(side='left', padx=5)
        roi_controls = ttk.Frame(outer)
        roi_controls.pack(fill='x', pady=5)
        ttk.Button(roi_controls, text='입구 번호판 영역 지정', command=lambda: self.action(lambda: self.begin_roi(0))).pack(side='left', padx=(16, 3))
        ttk.Button(roi_controls, text='출구 번호판 영역 지정', command=lambda: self.action(lambda: self.begin_roi(1))).pack(side='left', padx=3)
        ttk.Button(roi_controls, text='영역 초기화', command=lambda: self.action(self.clear_rois)).pack(side='left', padx=3)
        entry = ttk.LabelFrame(outer, text='수동 입차 등록 (테스트용)', padding=10)
        entry.pack(fill='x')
        self.plate = tk.StringVar(value='12가3456')
        ttk.Entry(entry, textvariable=self.plate, width=22).pack(side='left', padx=5)
        ttk.Button(entry, text='입차 등록', command=lambda: self.action(lambda: self.register_entry(self.plate.get()))).pack(side='left', padx=5)
        ttk.Button(entry, text='65분 전 입차로 등록 (시연)', command=lambda: self.action(lambda: self.register_entry(self.plate.get(), demo=True))).pack(side='left', padx=5)
        ttk.Label(outer, text='요금: 최초 10분 무료 / 이후 시작된 10분마다 500원 · 결제 시 금액 확정').pack(anchor='w', pady=10)
        columns = ('plate', 'entered', 'status', 'amount', 'paid', 'exited')
        table_frame = ttk.Frame(outer)
        table_frame.pack(fill='both', expand=True)
        self.table = ttk.Treeview(table_frame, columns=columns, show='headings', selectmode='browse', height=5)
        for name, title in zip(columns, ['차량 번호', '입차 시각', '상태', '결제액', '결제 시각', '출차 시각']):
            self.table.heading(name, text=title)
            self.table.column(name, width=140, anchor='center')
        scrollbar = ttk.Scrollbar(table_frame, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')  
        self.table.pack(side='left', fill='both', expand=True)
        actions = ttk.Frame(outer)
        actions.pack(fill='x', pady=10)
        ttk.Button(actions, text='2. 선택 차량 출구 접근 (모의 센서)', command=lambda: self.action(self.approach)).pack(side='left', padx=3)
        ttk.Button(actions, text='접근 취소 / 차량 후진', command=lambda: self.action(self.cancel_waiting)).pack(side='left', padx=3)
        self.info = tk.StringVar()
        ttk.Label(outer, textvariable=self.info, font=('', 14, 'bold')).pack(anchor='w', pady=8)
        gate_row = ttk.Frame(outer)
        gate_row.pack(fill='x')
        self.canvas = tk.Canvas(gate_row, width=260, height=135, bg='#edf2f7', highlightthickness=0)
        self.canvas.pack(side='left', padx=(0, 15))
        controls = ttk.Frame(gate_row)
        controls.pack(side='left', fill='y')
        self.pay_button = ttk.Button(controls, text='3. 모의 결제 성공', command=lambda: self.action(self.pay))
        self.pay_button.pack(fill='x', pady=3)
        self.fail_button = ttk.Button(controls, text='모의 결제 실패 / 취소', command=self.failed_payment)
        self.fail_button.pack(fill='x', pady=3)
        self.pass_button = ttk.Button(controls, text='결제 완료 차량 열기 / 재시작 복구', command=lambda: self.action(self.resume_paid))
        self.pass_button.pack(fill='x', pady=3)
        ttk.Button(controls, text='시작 전 닫힘 준비 (차선 비우기)',
                   command=lambda: self.action(self.initialize_gate)).pack(fill='x', pady=3)
        self.hardware_info = tk.StringVar(value='GPIO 연결 중…')
        ttk.Label(outer, textvariable=self.hardware_info, wraplength=980).pack(anchor='w')
        self.notice = tk.StringVar(value='카메라를 시작합니다. 닫힘 준비 후 입구 인식은 등록과 차단봉 열기, 출구 인식은 결제 화면에 반영됩니다.')
        ttk.Label(outer, textvariable=self.notice, wraplength=980).pack(anchor='w', pady=10)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.gate.thread.start()
        self.refresh()
        self.tick()
        self.poll_timer = self.root.after(100, self.poll_camera)
        self.root.after(300, self.start_cameras)

    def register_entry(self, plate, demo=False):
        """입차 저장과 열기를 연결. 입차 토큰은 출차 DB 처리와 구분한다."""
        plate = re.sub(r'\s+', '', plate)
        self.require_gate_ready()
        if self.parking.current() is not None:
            raise ValueError('출구 결제/통과 대기 차량을 먼저 처리하세요. 차단봉을 함께 사용합니다.')
        exists = self.parking.db.execute(
            "SELECT id FROM visits WHERE plate=? AND status!='EXITED'", (plate,)
        ).fetchone()
        if exists:
            raise ValueError(f'{plate}: 이미 등록된 차량입니다.')
        self.parking.enter(plate, demo=demo)
        row = self.parking.db.execute(
            "SELECT id, plate FROM visits WHERE plate=? AND status='PARKED'", (plate,)
        ).fetchone()
        if row is None:
            raise RuntimeError('입차 기록을 확인하지 못했습니다. DB를 확인하세요.')
        # 하드웨어 스레드가 명령을 받기 전에도 다음 열기 요청을 막는다.
        self.gate_reserved = True
        self.gate.request('open', ('entry', row['id']))
        log(f"[입구] {row['plate']} 입차 저장 / 차단봉 열기 요청")
        self.notice.set(f"[입구] {row['plate']} 입차 등록 완료. 차량 통과 후 자동으로 닫힙니다.")

    def approach(self):
        selected = self.table.selection()
        if not selected:
            raise ValueError('목록에서 차량을 선택하세요.')
        self.parking.approach(int(selected[0]))

    def pay(self):
        q = self.parking.quote()
        if not q or q[0]['status'] != 'WAITING':
            raise ValueError('결제 대기 차량이 없습니다.')
        self.require_gate_ready()
        self.payment_dialog = True
        try:
            approved = messagebox.askyesno('모의 결제',
                f"{q[0]['plate']} / {q[2]:,}원을 모의 결제할까요?\n실제 돈은 결제되지 않습니다.")
            if approved:
                current = self.parking.current()
                if not current or current['id'] != q[0]['id']:
                    raise ValueError('결제 대상이 변경됐습니다. 다시 확인하세요.')
                self.require_gate_ready()
                self.parking.pay(q[2])
                log(f"[결제] {q[0]['plate']} / {q[2]}원 / PAID")
                self.gate_reserved = True
                self.gate.request("open", q[0]["id"])
        finally:
            self.payment_dialog = False

    def failed_payment(self):
        self.notice.set('모의 결제 실패: 미결제 상태를 유지합니다. 차단봉은 열리지 않습니다.')

    def action(self, func):
        try:
            func()
            self.notice.set('처리가 완료됐습니다. 아래 상태와 목록을 확인하세요.')
            log(f'[GUI] {func.__name__} 처리 완료')
        except Exception as exc:
            log(f'[GUI 오류] {exc}')
            messagebox.showerror('처리할 수 없음', str(exc))
        self.refresh()
        self.update_gate()

    def refresh(self):
        selection = self.table.selection()
        self.table.delete(*self.table.get_children())
        for r in self.parking.rows():
            self.table.insert('', 'end', iid=str(r['id']), values=(r['plate'], timestamp(r['entered']), LABELS[r['status']],
                '-' if r['amount'] is None else f"{r['amount']:,}원", timestamp(r['paid_at']), timestamp(r['exited'])))
        if selection and self.table.exists(selection[0]):
            self.table.selection_set(selection[0])

    def update_gate(self):
        r = self.parking.current()
        phase = self.gate.snapshot()[0]
        opened = phase in ('OPEN', 'OPENING')
        waiting = bool(r and r['status'] == 'WAITING')
        self.pay_button.configure(state='normal' if waiting and phase == 'CLOSED' and not self.gate_reserved else 'disabled')
        self.fail_button.configure(state='normal' if waiting else 'disabled')
        self.pass_button.configure(state='normal' if r and r['status'] == 'PAID' and phase in ('CLOSED','UNINITIALIZED') and not self.gate_reserved else 'disabled')
        try:
            q = self.parking.quote()
            self.info.set(f"{q[0]['plate']}  |  {q[1] // 60}분 {q[1] % 60}초  |  {q[2]:,}원  |  {LABELS[q[0]['status']]}" if q else '출구 대기 차량 없음')
        except ValueError as exc:
            self.info.set(str(exc))
        c = self.canvas
        c.delete('all')
        c.create_rectangle(35, 70, 65, 125, fill='#334155', outline='')
        c.create_line(50, 75, 50 if opened else 225, 15 if opened else 75, fill='#16a34a' if opened else '#ef4444', width=10)
        c.create_text(155, 115, text={'OPEN':'열림 명령 완료','OPENING':'열리는 중','CLOSING':'닫히는 중','CLOSED':'닫힘 명령 완료'}.get(phase,'장치 준비 필요'), font=('', 14, 'bold'))

    def tick(self):
        self.refresh()
        self.update_gate()
        self.timer = self.root.after(1000, self.tick)

    def start_cameras(self):
        if self.closing:
            return
        if self.camera and self.camera.thread.is_alive():
            self.notice.set('카메라가 실행 중이거나 종료 중입니다.')
            return
        self.camera = CameraService(self.rois)
        self.camera.thread.start()
        self.notice.set('카메라 연결 중…')

    def stop_cameras(self):
        if self.camera:
            self.camera.reset()
            self.camera.stop_event.set()
        self.notice.set('카메라 중지 요청. DB 기록은 유지합니다.')

    def reset_cameras(self):
        if self.camera:
            self.camera.reset()
        self.notice.set('OCR 초기화. 결제 대기 및 결제 완료 상태는 유지합니다.')

    def begin_roi(self, lane):
        """한 차선의 미리보기에서 번호판 위치를 마우스로 지정하도록 준비한다."""
        if not self.camera or not self.camera.thread.is_alive():
            raise ValueError('먼저 카메라를 시작하고 영상이 보이는지 확인하세요.')
        if lane not in self.camera.frame_sizes_snapshot():
            raise ValueError('아직 카메라 프레임이 도착하지 않았습니다. 잠시 후 다시 누르세요.')
        self.roi_edit_lane = lane
        self.roi_drag_start = None
        name = '입구' if lane == 0 else '출구'
        self.notice.set(f'{name} 영상에서 번호판 전체를 왼쪽 버튼으로 드래그해 감싸세요. 선택 후 즉시 저장됩니다.')

    def roi_press(self, lane, event):
        if self.roi_edit_lane != lane:
            return
        self.roi_drag_start = (event.x, event.y)

    def roi_release(self, lane, event):
        """미리보기 좌표를 실제 카메라 해상도로 변환해 영구 저장한다."""
        if self.roi_edit_lane != lane or self.roi_drag_start is None:
            return
        x0, y0 = self.roi_drag_start
        self.roi_drag_start = None
        x1 = max(0, min(PREVIEW_WIDTH, event.x))
        y1 = max(0, min(PREVIEW_HEIGHT, event.y))
        x0 = max(0, min(PREVIEW_WIDTH, x0))
        y0 = max(0, min(PREVIEW_HEIGHT, y0))
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        if right - left < 20 or bottom - top < 10:
            self.notice.set('선택 영역이 너무 작습니다. 번호판보다 약간 넓게 다시 드래그하세요.')
            return
        if not self.camera:
            return
        frame_size = self.camera.frame_sizes_snapshot().get(lane)
        if frame_size is None:
            self.notice.set('카메라 영상 정보를 받지 못했습니다. 다시 시도하세요.')
            return
        frame_w, frame_h = frame_size
        x = round(left * frame_w / PREVIEW_WIDTH)
        y = round(top * frame_h / PREVIEW_HEIGHT)
        w = max(1, round((right - left) * frame_w / PREVIEW_WIDTH))
        h = max(1, round((bottom - top) * frame_h / PREVIEW_HEIGHT))
        # 차량 위치가 약간 흔들려도 번호판의 모든 글자가 남도록 여백을 준다.
        pad_x, pad_y = max(4, round(w * 0.12)), max(3, round(h * 0.18))
        x, y = max(0, x - pad_x), max(0, y - pad_y)
        w = min(frame_w - x, w + pad_x * 2)
        h = min(frame_h - y, h + pad_y * 2)
        self.rois[lane] = {
            'x': x, 'y': y, 'w': w, 'h': h,
            'frame_w': frame_w, 'frame_h': frame_h,
        }
        try:
            save_rois(self.rois)
        except OSError as exc:
            self.notice.set(f'번호판 영역을 저장하지 못했습니다: {exc}')
            return
        self.roi_edit_lane = None
        self.camera.update_rois(self.rois)
        name = '입구' if lane == 0 else '출구'
        self.notice.set(f'{name} 번호판 영역을 저장했습니다. 노란 사각형 안만 OCR로 읽습니다.')
        log(f'[{name} ROI] x={x}, y={y}, w={w}, h={h}, frame={frame_w}x{frame_h}')

    def clear_rois(self):
        self.rois = {}
        self.roi_edit_lane = None
        self.roi_drag_start = None
        try:
            save_rois(self.rois)
        except OSError as exc:
            raise ValueError(f'번호판 영역 초기화 파일을 저장하지 못했습니다: {exc}') from exc
        if self.camera and self.camera.thread.is_alive():
            self.camera.update_rois(self.rois)
        self.notice.set('번호판 영역을 초기화했습니다. 자동 사각형 탐지로 전환되었습니다.')

    def cancel_waiting(self):
        self.parking.cancel()
        # 확정된 OCR을 즉시 초기화하지 않아 같은 차량의 자동 재접수를 방지

    def require_gate_ready(self):
        phase, distance, *_ = self.gate.snapshot()
        if self.gate_reserved:
            raise ValueError('이전 차량의 차단봉 통과 동작이 진행 중입니다.')
        if self.pending_pass is not None:
            raise ValueError('이전 출차 기록 저장을 기다려주세요.')
        if distance is None:
            raise ValueError('초음파의 정상 측정을 기다려주세요.')
        if phase != 'CLOSED' or not self.gate.thread.is_alive():
            raise ValueError('차단봉 닫힘 준비를 먼저 완료하세요.')

    def initialize_gate(self):
        if self.parking.current() and self.parking.current()['status'] == 'PAID':
            raise ValueError('결제 차량이 있습니다. 복구 열기 버튼을 사용하세요.')
        if self.gate.snapshot()[0] != 'UNINITIALIZED':
            raise ValueError('최초 준비 상태에서만 사용할 수 있습니다.')
        self.gate.request('initialize')

    def resume_paid(self):
        current = self.parking.current()
        if not current or current['status'] != 'PAID':
            raise ValueError('결제 완료 차량이 없습니다.')
        if self.gate.snapshot()[0] not in ('CLOSED', 'UNINITIALIZED'):
            raise ValueError('이미 동작 중이거나 장치 오류 상태입니다.')
        if not self.gate.thread.is_alive() or self.gate.snapshot()[1] is None:
            raise ValueError('GPIO 연결 및 초음파 측정을 먼저 확인하세요.')
        if self.pending_pass is not None or self.gate_reserved:
            raise ValueError('이전 차량의 통과 처리 중입니다.')
        self.gate_reserved = True
        self.gate.request('open', current['id'])

    def poll_hardware(self):
        phase, distance, seen, elapsed, error = self.gate.snapshot()
        distance_text = '측정 실패 / 닫힘 대기 중지' if distance is None else f'{distance:.1f}cm'
        self.hardware_info.set(f'차단봉: {phase} | 거리: {distance_text} | 차량 감지 이력: {seen} | 빈 구간: {min(elapsed,3):.1f}/3초 {error}')
        while True:
            try:
                kind, value = self.gate.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'passed':
                self.gate_reserved = False
                if isinstance(value, tuple) and len(value) == 2 and value[0] == 'entry':
                    # 입차 후에도 PARKED를 유지한다. 결제/출차 완료를 호출하지 않는다.
                    log(f'[입차 통과] 기록 ID={value[1]} / 차단봉 닫힘 / 주차 중 유지')
                    self.notice.set('입차 통과 완료. 차단봉을 닫았습니다. 주차 기록은 유지합니다.')
                else:
                    self.pending_pass = value
            elif kind == 'rejected':
                self.gate_reserved = False
                self.notice.set(f'차단봉 열기 거절: {value}. 등록/결제 기록을 확인하세요.')
            elif kind == 'error':
                self.gate_reserved = False
                self.notice.set(f'GPIO 오류: {value}. 출차 완료로 처리하지 않습니다.')
        if self.pending_pass is not None:
            try:
                current = self.parking.current()
                if not current or current['id'] != self.pending_pass or current['status'] != 'PAID':
                    raise ValueError('통과 차량과 DB 결제 차량 불일치')
                self.parking.pass_and_clear()
                log(f"[출차] {current['plate']} / EXITED 저장 완료")
                self.pending_pass = None
                self.notice.set(f"{current['plate']} 자동 출차 완료 (닫힘 명령 후 저장)")
                self.refresh()
                self.update_gate()
            except Exception as exc:
                self.notice.set(f'출차 저장 실패, 재시도 중: {exc}')

    def receive_plate(self, lane, plate):
        try:
            if lane == 0:
                exists = self.parking.db.execute(
                    "SELECT id FROM visits WHERE plate=? AND status!='EXITED'", (plate,)
                ).fetchone()
                if exists:
                    self.registration_status[lane] = f'{plate}: 이미 등록됨'
                    self.notice.set(f'[입구] {plate}: 이미 등록된 차량입니다.')
                    return
                self.register_entry(plate)
                self.registration_status[lane] = f'{plate}: 입차 등록 / 열기 요청 완료'
            else:
                row = self.parking.db.execute(
                    "SELECT * FROM visits WHERE plate=? AND status!='EXITED'",
                    (plate,)).fetchone()
                if row is None:
                    raise ValueError(f'{plate}: 미출차 입차 기록이 없습니다.')
                if row['status'] == 'PARKED':
                    if int(self.parking.clock()) < row['entered']:
                        raise ValueError('현재 시간이 입차 시간보다 과거입니다.')
                    self.parking.approach(row['id'])
                self.registration_status[lane] = f"{plate}: {LABELS[self.parking.current()['status']]}"
                log(f'[출구] {plate} DB 조회 및 결제 상태 확인 완료')
                self.notice.set(f"[출구] {plate} 확인 완료. 아래 결제 상태를 확인하세요.")
                self.refresh()
                self.table.selection_set(str(row['id']))
                self.table.see(str(row['id']))
        except Exception as exc:
            self.registration_status[lane] = f'{plate}: 등록 보류 — {exc}'
            self.ocr_labels[lane].set(self.registration_status[lane])
            log(f'[등록 보류 / OCR 확정됨] {plate}: {exc}')
            if self.camera and not self.camera.stop_event.is_set():
                self.camera.commands.put(('retry', lane))
            self.notice.set(f"[{'입구' if lane == 0 else '출구'}] {exc} / 2초 후 다시 인식")
        self.refresh()
        self.update_gate()

    def show_ocr(self):
        if self.ocr_window is not None and self.ocr_window.winfo_exists():
            self.ocr_window.lift()
            return
        self.ocr_window = tk.Toplevel(self.root)
        self.ocr_window.title('실제로 OCR에 입력된 영상')
        self.ocr_image_labels = []
        for name in ('입구', '출구'):
            ttk.Label(self.ocr_window, text=name).pack()
            label = ttk.Label(self.ocr_window, text='아직 OCR 입력 없음')
            label.pack(padx=10, pady=10)
            self.ocr_image_labels.append(label)

    def poll_camera(self):
        if self.closing:
            return
        self.poll_hardware()
        if self.camera:
            # 결제 확인 창이 떠 있는 동안에는 DB 변경 이벤트 처리를 보류
            if not self.payment_dialog:
                for _ in range(30):
                    try:
                        event = self.camera.events.get_nowait()
                    except queue.Empty:
                        break
                    kind = event[0]
                    if kind == 'plate':
                        _, lane, plate, epoch, emitted_at = event
                        if (epoch == self.camera.epoch and not self.camera.stop_event.is_set()
                                and time.monotonic() - emitted_at <= 5):
                            self.receive_plate(lane, plate)
                        elif epoch == self.camera.epoch and not self.camera.stop_event.is_set():
                            self.camera.commands.put(('retry', lane))
                    elif kind == 'ocr':
                        _, lane, raw, plate, count, confirmed = event
                        status = f'확정 {confirmed}' if confirmed else f'확인 {count}/{REQUIRED_COUNT}'
                        self.ocr_labels[lane].set(f"OCR: {raw[:25]} | {status}\n{self.registration_status[lane]}")
                    elif kind in ('info', 'error'):
                        self.notice.set(event[1])
                    elif kind == 'stopped':
                        self.notice.set(f'카메라 중지: {self.camera.error}' if self.camera.error else '카메라 중지됨. 시작 버튼으로 다시 연결할 수 있습니다.')
            if self.ocr_window is not None and self.ocr_window.winfo_exists():
                with self.camera.lock:
                    debug_images = dict(self.camera.ocr_previews)
                for lane, data in debug_images.items():
                    photo = tk.PhotoImage(data=data, format='png')
                    self.ocr_photos[lane] = photo
                    self.ocr_image_labels[lane].configure(image=photo, text='')
            for lane, data in self.camera.snapshot().items():
                photo = tk.PhotoImage(data=data, format='png')
                self.preview_images[lane] = photo
                self.video_labels[lane].configure(image=photo, text='')
        self.poll_timer = self.root.after(150, self.poll_camera)

    def close(self):
        phase = self.gate.snapshot()[0]
        if phase not in ('CLOSED', 'UNINITIALIZED', 'ERROR'):
            if not messagebox.askyesno('종료 확인', '차단봉 동작 중입니다. 종료하면 자동 통과 감지가 중단됩니다. 막대를 받친 뒤 종료할까요?'):
                return
        self.closing = True
        self.gate.stop_event.set()
        self.gate.thread.join(timeout=1)
        self.root.after_cancel(self.timer)
        self.root.after_cancel(self.poll_timer)
        if self.camera:
            self.camera.stop_event.set()
        self.parking.close()
        self.root.destroy()


if __name__ == '__main__':
    setup_logging()
    import sys
    if '--prepare-ocr' in sys.argv:
        try:
            get_ocr_reader(download=True)
        except Exception as exc:
            raise SystemExit(f'모델 준비 실패: {exc}') from exc
        print('한국어 모델 준비 완료. 이제 옵션 없이 실행하세요.', flush=True)
        raise SystemExit(0)
    log('=== PARKING EasyOCR / 2회 연속 확인 시작 ===')
    log(f'실행 파일: {Path(__file__).resolve()}')
    log(f'DB: {DB_PATH} / 입구: {ENTRY_DEVICE} / 출구: {EXIT_DEVICE}')
    # 중복 실행으로 같은 카메라/서보를 동시에 제어하지 않도록 프로세스 잠금.
    import fcntl
    instance_lock = (PROJECT_DIR / '.parking_app.lock').open('a')
    try:
        fcntl.flock(instance_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('주차 프로그램이 이미 실행 중입니다. 기존 창을 종료하세요.')
    App(tk.Tk()).root.mainloop()
