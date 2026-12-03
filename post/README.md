# 😀 posture

자세 알림 장치 (Arduino UNO Q · App Lab). 웹캠 + YOLOv8n-pose로 자세를 판정하고, 신호등 LED와 관람객 화면(`http://<보드 IP>:7000`)으로 알려 준다.

## 추적 레이저 (모니터 측면 + 서보)

VL53L0X를 모니터 옆에 붙이면 고개 위치에 따라 머리가 센서의 원뿔(약 25°) 밖으로 나갈 수 있다. 그래서 센서를 팬(좌우) 서보 위에 올리고, 라인트레이서 방식으로 머리를 따라가게 했다.

### 배선
| 부품 | 연결 |
|---|---|
| VL53L0X | VIN→3.3V, GND→GND, SDA→SDA, SCL→SCL (서보 혼 위, 머리 높이, 선은 여유 있게) |
| 서보 (SG90/MG90S) | 신호→D3, V+→5V (가능하면 별도 5V 전원 + GND 공통), V+/GND 사이 470µF |
| LED | D8 빨강, D9 노랑, D10 초록 (각각 220Ω) |

### 설치 순서
1. App Lab 라이브러리 관리자에서 **Servo**(UNO Q 지원 버전, 1.2.2보다 새것)와 **VL53L0X**(Pololu)를 추가한다.
2. 서보를 90°에 두고 센서가 **의자 쪽으로 약 20° 안쪽**을 보게 붙인다.
3. `python/main.py`의 `LASER = LaserGeometry(...)`에 실제 값을 넣는다.
   - `side`: 앉은 사람 기준 센서가 있는 모니터 쪽 (`"right"`/`"left"`)
   - `offset_mm`: 카메라에서 센서까지 가로 거리
   - `mount_inward_deg`: 2번에서 돌린 각도
   - `camera_hfov_deg`: 웹캠 가로 화각 (모르면 70 그대로. 틀려도 라인트레이서가 보정함)
4. 앱을 켜면 서보 자가 테스트(가운데 → -20° → +20° → 가운데)가 돈다. 앉아서 몸을 의자 쪽으로 옮겼을 때 서보가 **반대로** 돌면 `servo_direction=-1`로 바꾼다.
5. 로그의 `[POSTURE] ... laser=track/ok servo=..°`, CSV의 `laser_mode`, `servo_deg`, `laser_raw_mm`로 동작을 확인한다.

### 동작 방식
- **MCU (`sketch/tracker.h`)**: 레이저 하나를 `조준 / 조준-3° / 조준+3°`로 번갈아 찍어 가상 3채널 라인 센서로 쓴다. 가까이 읽힌 쪽일수록 머리를 많이 본 것이므로, 라인 위치처럼 가중 평균 오차를 만들어 P 제어로 조준을 옮긴다. 세 값이 모두 머리에서 벗어나면 카메라가 알려 준 방향을 중심으로 한 번 훑어서 가장 가까운 골(=머리)을 다시 잡는다. 안정되면 흔들기를 멈춰 서보 소음을 줄이고, 카메라가 얼굴을 놓쳐도 최대 20초는 레이저 혼자 따라간다.
- **Linux (`python/laser_tracker.py`)**: 카메라 방향(정밀) + 레이저 거리(정밀)로 머리 위치를 구해 `posture.py`에 예전과 같은 "카메라→얼굴 거리"로 넘긴다. 빔이 머리를 향하지 않으면 그 프레임 값은 버린다. VL53L0X는 원뿔 안을 평균 내기 때문에 뒤에 벽이 있으면 머리가 다가올 때 거리가 실제보다 더 줄어든다(시뮬레이션 0.6~2.2배). 그래서 얼굴 크기 변화와 비교해 이 배율을 계속 학습해서 보정한다.
- **화면 (`assets/avatar3d.bundle.js`)**: 3D 모형 옆에 모니터·센서·서보를 그리고, 서보 각도대로 빔과 25° 원뿔을 보여 준다. 원본은 `tools/web_src/avatar3d.js`이고, 고친 뒤에는 다음 명령으로 다시 묶는다:
  `npx esbuild tools/web_src/avatar3d.js --bundle --minify --format=iife --outfile=assets/avatar3d.bundle.js`

### 시뮬레이션 (`tools/sim`)
보드와 같은 `tracker.h`를 PC용으로 컴파일해, 가상 인물 8명과 25° 원뿔 레이저 모델로 돌린다.
```
cd tools/sim
gcc -O2 -shared -fPIC -o libtrk.so tracker_sim.c -lm     # Windows(MinGW): -o libtrk.dll
python compare2.py            # basic / edge / hfov
```
`data/posture_yolo_2d_20261203_131317.csv`(첫 줄 = 기준 자세 프레임)로 몸 모형을 만든다.
