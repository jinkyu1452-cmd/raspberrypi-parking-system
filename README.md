# 라즈베리파이 무인 주차 정산·차단기 제어

카메라로 차량 번호를 인식하고 입차 기록·요금 정산·출차 상태를 관리하며, GPIO 차단봉 제어와 연결하는 개인 프로젝트입니다.

| 구분 | 내용 |
| --- | --- |
| 개발 | 김상원 개인 프로젝트 |
| 기간 | 제공 자료에 미기재 |
| 기술 | Python, Tkinter, OpenCV, EasyOCR, PyTorch, SQLite, gpiozero |
| 시연 | [시연영상 보기·다운로드](https://github.com/jinkyu1452-cmd/raspberrypi-parking-system/releases/download/demo-v1/demo.mp4) |

## 내가 구현한 부분

개인 프로젝트로 번호 인식부터 정산·차단봉 제어까지의 프로그램을 구성했습니다.

| 기능 | 구현 내용 |
| --- | --- |
| 번호판 인식 | 카메라 입력·번호판 후보 영역·영상 전처리·한국어 OCR·번호 형식 확인 — [main_fix_good.py](main_fix_good.py) |
| 화면·비동기 처리 | Tkinter 화면, 카메라/OCR 작업 스레드·큐, 이벤트 표시 |
| 주차 업무 | 입차·접근 대기·결제 완료·출차 상태 전환 — [core.py](core.py) |
| 정산·기록 | SQLite 기록과 10분 무료/추가 10분 단위 요금 계산, 중복 입차·동시 출구 대기 방지 |
| 장치 연동 | gpiozero 거리 센서와 서보 차단봉 제어, 카메라별 ROI 설정 |

`core.py`는 GUI·실제 GPIO와 분리한 업무 로직입니다. 결제는 상태·금액 처리 시뮬레이션이며 실제 결제 사업자 연동은 포함하지 않습니다.

## 실행 방법

1. Raspberry Pi OS에서 카메라·Tkinter·GPIO 환경을 준비합니다.
2. [requirements.txt](requirements.txt)를 참고해 Python 의존성을 설치합니다. 제공본에 패키지 버전 기록이 없어 버전을 임의로 고정하지 않았습니다.
3. `python main_fix_good.py --prepare-ocr`로 OCR 모델을 준비합니다. 최초 준비에는 인터넷이 필요합니다.
4. `python main_fix_good.py`를 실행합니다. 카메라 장치·GPIO 배선·차단봉 설정은 실제 환경에 맞춥니다.
5. 화면에서 번호판 ROI를 설정한 뒤 입차·접근·정산·출차 흐름을 확인합니다.

## 공개본과 확인 범위

요금 경계값·결제 전 출차 차단·정상 출차 흐름의 8개 점검을 통과했고 Python 문법을 확인했습니다. 실제 주차 기록이 담길 수 있는 `parking.db`와 OCR 가중치는 제외했습니다. DB는 프로그램이 생성하며 OCR 모델은 준비 명령으로 내려받습니다. 제공 영상은 당시 시연 자료입니다. 이번 정리에서 실제 Pi·카메라·서보 동작은 재검증하지 않았습니다.

## 다른 프로젝트

[C# 굿즈샵 키오스크](https://github.com/jinkyu1452-cmd/csharp-goods-kiosk) · [AI 이미지 편집 프로그램](https://github.com/jinkyu1452-cmd/ai-image-editor) · [PIRATE DEFENSE — 실시간 협동 디펜스](https://github.com/jinkyu1452-cmd/pirate-defense) · [원격근무 업무처리 시스템](https://github.com/jinkyu1452-cmd/remote-work-management) · [웨이퍼 모형 검사·분류 자동화 라인](https://github.com/jinkyu1452-cmd/wafer-inspection-automation)

[소스·기여 안내](SOURCE_NOTICE.md)

