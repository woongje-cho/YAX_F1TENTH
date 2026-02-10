# YAX F1TENTH 자율주행 레이싱 베이스라인 코드

![ROS2](https://img.shields.io/badge/ROS2-Humble-blue)
![Platform](https://img.shields.io/badge/Platform-Jetson%20Orin%20Nano-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

> **YAX (Yonsei Autonomous eXperience)** - 연세대학교 AI 자율주행 크루

이 저장소는 F1TENTH 자율주행 레이싱 플랫폼을 위한 완전한 베이스라인 코드를 제공합니다.
신입 부원들이 자율주행의 기초부터 딥러닝 기반 End-to-End 주행까지 학습할 수 있도록 설계되었습니다.

---

## 목차

1. [하드웨어 구성](#1-하드웨어-구성)
2. [소프트웨어 요구사항](#2-소프트웨어-요구사항)
3. [설치 가이드](#3-설치-가이드)
4. [패키지 구조](#4-패키지-구조)
5. [센서 설정](#5-센서-설정)
6. [실행 방법](#6-실행-방법)
7. [자율주행 알고리즘](#7-자율주행-알고리즘)
8. [데이터 수집 및 학습](#8-데이터-수집-및-학습)
9. [트러블슈팅](#9-트러블슈팅)
10. [참고 자료](#10-참고-자료)

---

## 1. 하드웨어 구성

### 1.1 차량 플랫폼
| 구성요소 | 사양 | 설명 |
|---------|------|------|
| 차량 | 1:10 스케일 RC카 | Traxxas Slash 4x4 또는 호환 차량 |
| 휠베이스 | 0.33m | 앞뒤 축 사이 거리 |
| 트랙 폭 | 0.22m | 좌우 바퀴 사이 거리 |
| 최대 조향각 | ±25° (0.43 rad) | Ackermann 조향 |

### 1.2 컴퓨팅
| 구성요소 | 사양 | 설명 |
|---------|------|------|
| 컴퓨터 | NVIDIA Jetson Orin Nano 8GB | AI 엣지 컴퓨팅 |
| OS | JetPack 6.2.2 (Ubuntu 22.04) | CUDA 12.6 포함 |
| 전원 | DC 5V 4A | USB-C PD 또는 배럴잭 |

### 1.3 센서
| 센서 | 모델 | 연결 방식 | 설명 |
|------|------|----------|------|
| LiDAR | Hokuyo UST-10LX | Ethernet | 270° FOV, 10m 거리, 40Hz |
| 카메라 | Intel RealSense D435 | USB 3.0 | RGB 640x480@30fps |
| IMU | MPU6050 (옵션) | I2C | 6축 가속도/자이로 |

### 1.4 구동계
| 구성요소 | 모델 | 연결 방식 | 설명 |
|---------|------|----------|------|
| 모터 컨트롤러 | VESC 6+ | USB | BLDC 모터 제어 |
| 모터 | 브러시리스 DC | - | 540 사이즈 |
| 조이스틱 | Logitech F710 | USB 무선 | 텔레옵 제어용 |

### 1.5 배선도
```
┌─────────────────────────────────────────────────────┐
│                    Jetson Orin Nano                  │
├──────────┬──────────┬──────────┬──────────┬─────────┤
│ Ethernet │  USB 1   │  USB 2   │  USB 3   │  GPIO   │
│    ↓     │    ↓     │    ↓     │    ↓     │    ↓    │
│  LiDAR   │   VESC   │ RealSense│ Joystick │   IMU   │
│192.168.0.10│/dev/ttyACM0│         │          │  I2C   │
└──────────┴──────────┴──────────┴──────────┴─────────┘
```

---

## 2. 소프트웨어 요구사항

### 2.1 운영체제
- **JetPack 6.2.2** (Ubuntu 22.04 기반)
- CUDA 12.6, cuDNN 9.x, TensorRT 10.x 포함

### 2.2 ROS2 설치
이 코드는 **ROS2 Humble**을 사용합니다.

```bash
# ROS2 Humble 설치 (Jetson용)
# 1. locale 설정
sudo apt update && sudo apt install locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

# 2. ROS2 저장소 추가
sudo apt install software-properties-common
sudo add-apt-repository universe
sudo apt update && sudo apt install curl -y
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# 3. ROS2 Humble 설치
sudo apt update
sudo apt install ros-humble-desktop ros-humble-ros-base ros-dev-tools -y

# 4. 환경 설정
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### 2.3 필수 ROS2 패키지
```bash
# 센서 드라이버
sudo apt install ros-humble-urg-node          # Hokuyo LiDAR
sudo apt install ros-humble-realsense2-camera # RealSense 카메라
sudo apt install ros-humble-joy               # 조이스틱

# VESC 드라이버 (소스 빌드 필요)
cd ~/ros2_ws/src
git clone https://github.com/f1tenth/vesc.git
cd ~/ros2_ws && colcon build --packages-select vesc_driver vesc_msgs vesc_ackermann

# 메시지 타입
sudo apt install ros-humble-ackermann-msgs
sudo apt install ros-humble-nav-msgs

# 유틸리티
sudo apt install ros-humble-cv-bridge
sudo apt install ros-humble-tf2-ros
```

### 2.4 Python 패키지
```bash
# 기본 패키지
pip3 install numpy scipy matplotlib

# 딥러닝 (Jetson용 PyTorch)
# JetPack 6.x용 PyTorch wheel 다운로드
wget https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.3.0+nv24.05-cp310-cp310-linux_aarch64.whl
pip3 install torch-2.3.0+nv24.05-cp310-cp310-linux_aarch64.whl

# ONNX Runtime (TensorRT 지원)
pip3 install onnxruntime-gpu  # Jetson용은 별도 빌드 필요할 수 있음

# 기타
pip3 install opencv-python
pip3 install tensorboard
```

---

## 3. 설치 가이드

### 3.1 워크스페이스 생성
```bash
# ROS2 워크스페이스 생성
mkdir -p ~/yax_ws/src
cd ~/yax_ws/src

# YAX F1TENTH 코드 클론
git clone https://github.com/woongje-cho/YAX_F1TENTH.git

# 의존성 설치
cd ~/yax_ws
rosdep install --from-paths src --ignore-src -r -y
```

### 3.2 빌드
```bash
cd ~/yax_ws

# 전체 빌드
colcon build --symlink-install

# 특정 패키지만 빌드
colcon build --packages-select yax_bringup yax_control

# 환경 설정 (매 터미널마다 또는 .bashrc에 추가)
source ~/yax_ws/install/setup.bash
```

### 3.3 udev 규칙 설정
센서가 항상 같은 경로에 마운트되도록 설정합니다.

```bash
# udev 규칙 복사
sudo cp ~/yax_ws/src/YAX_F1TENTH/yax_drivers/udev/99-yax-f1tenth.rules /etc/udev/rules.d/

# udev 재로드
sudo udevadm control --reload-rules
sudo udevadm trigger

# 확인 (VESC 연결 후)
ls -la /dev/sensors/
# 출력: vesc -> /dev/ttyACM0
```

### 3.4 네트워크 설정 (LiDAR)
Hokuyo LiDAR는 Ethernet으로 연결됩니다.

```bash
# Jetson의 Ethernet 인터페이스 IP 설정
sudo nmcli con add type ethernet ifname eth0 con-name lidar-connection \
    ipv4.addresses 192.168.0.15/24 \
    ipv4.method manual

# 또는 수동으로 설정
sudo ip addr add 192.168.0.15/24 dev eth0
sudo ip link set eth0 up

# LiDAR 연결 확인 (LiDAR IP: 192.168.0.10)
ping 192.168.0.10
```

---

## 4. 패키지 구조

```
YAX_F1TENTH/
├── yax_bringup/              # 런치 파일 및 차량 설정
│   ├── launch/
│   │   ├── bringup.launch.py      # 전체 시스템 시작
│   │   ├── sensors.launch.py      # 센서만 시작
│   │   ├── teleop.launch.py       # 텔레옵 시작
│   │   ├── autonomy.launch.py     # 자율주행 시작
│   │   └── record.launch.py       # 데이터 녹화
│   └── config/
│       └── vehicle_params.yaml    # 차량 파라미터
│
├── yax_drivers/              # 센서 드라이버 설정
│   ├── config/
│   │   ├── lidar_params.yaml      # LiDAR 설정
│   │   ├── camera_params.yaml     # 카메라 설정
│   │   └── vesc_params.yaml       # VESC 설정
│   └── udev/
│       └── 99-yax-f1tenth.rules   # udev 규칙
│
├── yax_control/              # 제어 노드
│   └── yax_control/nodes/
│       ├── teleop_node.py         # 조이스틱 텔레옵
│       ├── safety_node.py         # 비상 정지
│       └── mux_node.py            # 명령 멀티플렉서
│
├── yax_autonomy/             # 자율주행 알고리즘
│   └── yax_autonomy/nodes/
│       ├── wall_follow_node.py    # 벽 따라가기
│       ├── gap_follow_node.py     # 갭 따라가기 (FTG)
│       ├── pure_pursuit_node.py   # Pure Pursuit
│       ├── stanley_node.py        # Stanley Controller
│       └── waypoint_recorder_node.py  # 웨이포인트 기록
│
├── yax_perception/           # 센서 처리
│   └── yax_perception/nodes/
│       ├── lidar_processor_node.py    # LiDAR 필터링
│       └── camera_processor_node.py   # 카메라 전처리
│
├── yax_data_collection/      # 데이터 수집
│   └── yax_data_collection/scripts/
│       ├── record_bag.py          # ROS bag 녹화
│       ├── extract_dataset.py     # 데이터셋 추출
│       └── visualize_data.py      # 데이터 시각화
│
└── yax_ml/                   # 머신러닝
    └── yax_ml/
        ├── models/                # 모델 정의
        ├── nodes/
        │   └── inference_node.py  # 추론 노드
        └── scripts/
            ├── train.py           # 학습
            ├── export_onnx.py     # ONNX 변환
            └── convert_tensorrt.py # TensorRT 변환
```

---

## 5. 센서 설정

### 5.1 LiDAR 설정 (`lidar_params.yaml`)
```yaml
urg_node2:
  ros__parameters:
    ip_address: "192.168.0.10"  # LiDAR IP
    ip_port: 10940
    laser_frame_id: "laser"
    angle_min: -2.356  # -135도
    angle_max: 2.356   # +135도
    range_min: 0.06    # 6cm
    range_max: 10.0    # 10m
```

### 5.2 카메라 설정 (`camera_params.yaml`)
```yaml
realsense2_camera:
  ros__parameters:
    enable_color: true
    rgb_camera.profile: "640x480x30"
    enable_depth: true
    align_depth.enable: true
```

### 5.3 VESC 설정 (`vesc_params.yaml`)
```yaml
vesc_driver:
  ros__parameters:
    port: "/dev/sensors/vesc"
    baudrate: 115200
    servo_min: 0.15
    servo_max: 0.85
    servo_center: 0.50

vesc_ackermann:
  ros__parameters:
    wheelbase: 0.33
    steering_angle_max: 0.43
    speed_max: 3.0
```

---

## 6. 실행 방법

### 6.1 전체 시스템 시작
```bash
# 터미널 1: 전체 시스템 (센서 + 안전 노드 + mux)
ros2 launch yax_bringup bringup.launch.py

# 터미널 2: 텔레옵 (조이스틱 제어)
ros2 launch yax_bringup teleop.launch.py
```

### 6.2 조이스틱 조작법
| 버튼/축 | 기능 |
|--------|------|
| 왼쪽 스틱 상하 | 전진/후진 |
| 오른쪽 스틱 좌우 | 조향 |
| RB (오른쪽 범퍼) | 주행 활성화 (데드맨 스위치) |
| LB (왼쪽 범퍼) | 터보 모드 (1.5배 속도) |

**중요**: RB 버튼을 누르고 있어야 차가 움직입니다! (안전 기능)

### 6.3 자율주행 실행
```bash
# 벽 따라가기 (가장 쉬운 알고리즘)
ros2 launch yax_bringup autonomy.launch.py algorithm:=wall_follow

# 갭 따라가기 (장애물 회피)
ros2 launch yax_bringup autonomy.launch.py algorithm:=gap_follow

# Pure Pursuit (경로 추종)
ros2 launch yax_bringup autonomy.launch.py algorithm:=pure_pursuit \
    waypoints_file:=/path/to/waypoints.csv

# Stanley Controller (경로 추종)
ros2 launch yax_bringup autonomy.launch.py algorithm:=stanley \
    waypoints_file:=/path/to/waypoints.csv

# End-to-End 딥러닝
ros2 launch yax_bringup autonomy.launch.py algorithm:=e2e \
    model_path:=/path/to/model.onnx
```

### 6.4 토픽 확인
```bash
# 전체 토픽 목록
ros2 topic list

# 주요 토픽
ros2 topic echo /scan              # LiDAR 데이터
ros2 topic echo /camera/color/image_raw  # 카메라 이미지
ros2 topic echo /drive             # 최종 구동 명령
ros2 topic echo /odom              # 오도메트리
ros2 topic echo /mux_status        # 현재 제어 소스
ros2 topic echo /safety_status     # 안전 상태

# 토픽 주파수 확인
ros2 topic hz /scan
```

---

## 7. 자율주행 알고리즘

### 7.1 Wall Following (벽 따라가기)
**원리**: 오른쪽 벽과 일정 거리를 유지하며 주행

```
       차량
         ↓
    ┌────●────┐
    │    │    │
    │    └────│→ 목표 거리
    │         │
    ▓▓▓▓▓▓▓▓▓▓▓  벽
```

**파라미터**:
- `desired_distance`: 목표 벽 거리 (기본 0.8m)
- `lookahead`: 전방 주시 거리 (기본 1.0m)
- `kp`: 비례 게인 (기본 1.0)
- `kd`: 미분 게인 (기본 0.1)

### 7.2 Gap Following (갭 따라가기 / Follow The Gap)
**원리**: LiDAR로 가장 넓은 빈 공간을 찾아 그 방향으로 주행

```
    장애물 A          장애물 B
    ████████         ████████
            ↖ 갭 ↗
              ●
             차량
```

**파라미터**:
- `disparity_threshold`: 깊이 차이 임계값 (기본 0.5m)
- `bubble_radius`: 안전 버블 크기 (기본 0.3m)

### 7.3 Pure Pursuit (순수 추적)
**원리**: 전방 lookahead 지점을 향해 호를 그리며 주행

```
    웨이포인트 경로
    ○───○───○───●←lookahead point
               ╱
              ╱
             ●
            차량
```

**수식**:
```
steering = arctan(2 * wheelbase * sin(alpha) / lookahead_distance)
```

**파라미터**:
- `lookahead_distance`: 전방 주시 거리 (기본 1.0m)
- `waypoints_file`: 웨이포인트 CSV 파일

### 7.4 Stanley Controller
**원리**: 전륜 기준으로 경로 오차와 방향 오차를 모두 보정

**수식**:
```
steering = heading_error + arctan(k * cross_track_error / (velocity + k_soft))
```

**파라미터**:
- `k_gain`: 횡방향 오차 게인 (기본 0.5)
- `k_soft`: 저속 보정 상수 (기본 0.1)

### 7.5 End-to-End 딥러닝
**원리**: 카메라 이미지에서 직접 조향각을 예측

```
    카메라 이미지 → CNN → 조향각
    [RGB 640x480]   [PilotNet]   [steering]
```

---

## 8. 데이터 수집 및 학습

### 8.1 데이터 녹화
```bash
# 기본 녹화 (LiDAR, 카메라, 구동 명령)
ros2 launch yax_bringup record.launch.py

# 커스텀 이름으로 녹화
ros2 launch yax_bringup record.launch.py bag_name:=my_dataset_001

# 깊이 이미지 포함 녹화
ros2 launch yax_bringup record.launch.py record_depth:=true
```

녹화된 파일은 `~/yax_bags/` 폴더에 저장됩니다.

### 8.2 데이터셋 추출
```bash
# rosbag에서 학습용 데이터셋 추출
cd ~/yax_ws/src/YAX_F1TENTH/yax_data_collection/scripts

python3 extract_dataset.py \
    --bag_path ~/yax_bags/my_dataset_001 \
    --output_dir ~/datasets/run_001 \
    --image_topic /camera/color/image_raw \
    --steering_topic /drive \
    --format hdf5
```

### 8.3 모델 학습
```bash
cd ~/yax_ws/src/YAX_F1TENTH/yax_ml/scripts

# 학습 시작
python3 train.py \
    --data_dir ~/datasets/run_001 \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.001 \
    --checkpoint_dir ~/checkpoints
```

### 8.4 모델 변환
```bash
# PyTorch → ONNX
python3 export_onnx.py \
    --checkpoint ~/checkpoints/best_model.pth \
    --output ~/models/pilot_net.onnx \
    --input_size 224 224

# ONNX → TensorRT (Jetson에서 실행)
python3 convert_tensorrt.py \
    --onnx ~/models/pilot_net.onnx \
    --output ~/models/pilot_net.trt \
    --precision fp16
```

### 8.5 추론 실행
```bash
ros2 launch yax_bringup autonomy.launch.py \
    algorithm:=e2e \
    model_path:=~/models/pilot_net.onnx
```

---

## 9. 트러블슈팅

### 9.1 LiDAR 연결 안됨
```bash
# 1. IP 설정 확인
ip addr show eth0
# 192.168.0.x 대역이어야 함

# 2. LiDAR ping 테스트
ping 192.168.0.10

# 3. 방화벽 확인
sudo ufw status
sudo ufw allow from 192.168.0.0/24
```

### 9.2 VESC 연결 안됨
```bash
# 1. USB 연결 확인
lsusb | grep STM
# "STMicroelectronics Virtual COM Port" 출력되어야 함

# 2. 장치 확인
ls -la /dev/ttyACM*

# 3. udev 규칙 재로드
sudo udevadm control --reload-rules
sudo udevadm trigger

# 4. 권한 추가
sudo usermod -aG dialout $USER
# 로그아웃 후 다시 로그인
```

### 9.3 카메라 연결 안됨
```bash
# 1. USB 연결 확인
lsusb | grep Intel

# 2. RealSense 도구로 확인
realsense-viewer

# 3. 권한 설정
sudo cp /lib/udev/rules.d/99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
```

### 9.4 빌드 에러
```bash
# 의존성 재설치
cd ~/yax_ws
rosdep update
rosdep install --from-paths src --ignore-src -r -y

# 클린 빌드
rm -rf build install log
colcon build --symlink-install
```

### 9.5 조이스틱 인식 안됨
```bash
# 1. 장치 확인
ls /dev/input/js*

# 2. joy 노드 테스트
ros2 run joy joy_node

# 3. 입력 확인
ros2 topic echo /joy
```

---

## 10. 참고 자료

### 10.1 공식 문서
- [F1TENTH 공식 문서](https://f1tenth.org/learn.html)
- [ROS2 Humble 튜토리얼](https://docs.ros.org/en/humble/Tutorials.html)
- [VESC Project](https://vesc-project.com/documentation)

### 10.2 알고리즘 논문
- Wall Following: Classic PID-based approaches
- Follow The Gap: "Reactive Motion Planning" (1998)
- Pure Pursuit: "Implementation of the Pure Pursuit Path Tracking Algorithm" (1992)
- Stanley Controller: "Stanley: The Robot that Won the DARPA Grand Challenge" (2006)
- End-to-End: "End to End Learning for Self-Driving Cars" (NVIDIA, 2016)

### 10.3 유용한 명령어
```bash
# ROS2 노드 목록
ros2 node list

# 파라미터 확인
ros2 param list /safety_node
ros2 param get /safety_node emergency_distance

# 런타임 파라미터 변경
ros2 param set /wall_follow_node desired_distance 1.0

# TF 확인
ros2 run tf2_tools view_frames

# rqt 도구
rqt_graph          # 노드/토픽 그래프
rqt_image_view     # 카메라 이미지
rviz2              # 시각화
```

---

## 라이선스

MIT License - 자유롭게 사용, 수정, 배포 가능

---

## 기여

버그 리포트, 기능 제안, PR 모두 환영합니다!

1. Fork
2. Feature branch 생성 (`git checkout -b feature/amazing-feature`)
3. Commit (`git commit -m 'Add amazing feature'`)
4. Push (`git push origin feature/amazing-feature`)
5. Pull Request

---

**YAX Team** - Yonsei Autonomous eXperience

*"Racing at the speed of AI"*
