# 비전 기반 2축(Y·Θ) 로봇 얼라인먼트 자동 보정

**SEMES × SSAFY 기업연계 프로젝트 · 팀 A507 · 우수상 수상**

카메라 영상에서 로봇의 좌우 위치 오차 **Y(mm)** 와 수평 회전 오차 **Θ(°)** 를 추정하고, 두 축을 구동해 정렬 기준점으로 복귀시키는 시스템입니다. 명세서의 비전 소프트웨어를 바탕으로 2축 검증 장비, 데이터 수집 도구, 웹 검증 화면까지 구현했습니다.

![카메라, 2축 스테이지, 제어 보드와 QR 타깃으로 구성된 실물 검증 장비](docs/media/alignment-prototype.jpg)

## 문제와 개발 과정

Y축 이동과 Θ축 회전은 2D 영상에서 모두 가로 방향 변화로 나타납니다. 초기 과제는 좌·중·우 QR 마커가 부착된 플레이트를 촬영해 두 움직임을 구분하고, 기준 위치로 돌아가는 데 필요한 이동량과 회전량을 산출하는 것이었습니다.

1. **명세 기반 개발** — 초기에는 한 번의 보정 이동으로 정렬을 끝내는 조건을 전제로 알고리즘을 개발했습니다. 제공된 영상만으로는 다양한 Y·Θ 포즈에서 모델을 학습하고 검증하기에 데이터가 부족했습니다.
2. **보정 목표 변경** — 목표 횟수가 1회에서 20회로 조정되면서, 보정 이동 뒤 영상을 다시 측정하고 허용 오차에 들어올 때까지 반복하는 흐름으로 요구사항을 구체화했습니다. 검증 웹의 기본 보정 이동 한도는 20회입니다.
3. **실물 검증 환경 구축** — 알고리즘을 기존 장비 환경으로 포팅하는 데 시간이 걸려, 개발 중에도 데이터를 확보하고 보정 동작을 확인할 수 있도록 Raspberry Pi 카메라와 STM32 구동부를 갖춘 2축 시제품을 제작했습니다. 스테이지를 Y·Θ 격자 좌표로 움직이며 이미지와 좌표를 자동으로 기록해 모델 학습과 재검증에 활용했습니다.

## 시스템 구성

| 구성 | 구현 내용 |
| --- | --- |
| 비전 알고리즘 | C++17·OpenCV 기반으로 영상에서 QR 마커와 주변 특징점을 사용해 Y·Θ 오차를 추정합니다. 검증 웹에서 세 가지 알고리즘을 선택할 수 있습니다. [비전 소스](src), [실험 코드](experiments) |
| 카메라와 데이터 수집 | Raspberry Pi HQ Camera 영상의 렌즈 왜곡을 보정하고, 알고리즘 입력 조건에 맞게 화각을 조정합니다. 스테이지 이동, 촬영, 좌표 기록을 자동화했습니다. [카메라](hardware/camera/README.md), [데이터 수집](hardware/capture/README.md) |
| 2축 구동부 | STM32로 Y축 선형 이동과 Θ축 회전을 제어합니다. QR 타깃과 카메라·스테이지 마운트의 제작 파일을 포함합니다. [펌웨어](STM32), [스테이지](hardware/stage/README.md), [제작 파일](hardware/3d-print/README.md) |
| 알고리즘 검증 웹 | 촬영과 보정 이동을 반복하고, 영상에서 추정한 오차와 스테이지가 보고한 좌표 기준 오차를 함께 표시합니다. [검증 웹](verify_web/README.md) |
| 발표용 시연 웹 | 미리 저장한 보정 시나리오를 재생하며 카메라 영상과 이동 상태를 표시합니다. [시연 웹](demo_web/README.md) |

## 실물 자동 보정 시연

검증 웹에서 시작 위치를 지정한 뒤 **안정화 대기 → 촬영 → Y·Θ 오차 추정 → 보정 이동**을 반복합니다. 각 측정의 오차와 이동 경로를 그래프로 확인할 수 있고, 스테이지 보고 좌표와 추정값은 측정 기록에서 비교할 수 있습니다.

![검증 웹에서 보정 이동 5회 후 센터 OK로 판정된 화면](docs/media/alignment-verification.jpg)

위 시연에서 **보정 이동 5회 후 `센터 OK`** 가 표시됐습니다. 화면에 기록된 최종 영상 추정 오차는 **Y −0.013 mm, Θ +0.006°** 였고, 스테이지 보고 좌표 기준 오차는 **Y −0.011 mm, Θ −0.003°** 였습니다. [보정 시연 보기 (GIF, 4배속)](docs/media/alignment-verification.gif)

## 실행 방법

### 검증 웹 모의 실행 (Raspberry Pi / Linux)

저장소 루트에서 실행합니다. 모의 카메라, 스테이지, 알고리즘으로 웹 화면과 보정 흐름을 확인할 수 있습니다.

```bash
python3 -m venv --system-site-packages demo_web/.venv
demo_web/.venv/bin/python -m pip install -r demo_web/requirements.txt
demo_web/.venv/bin/python -m verify_web serve --mode mock --camera off --algo mock
```

브라우저에서 `http://127.0.0.1:8090`을 엽니다. 실물 구동과 C++ 알고리즘 빌드는 [검증 웹 실행 가이드](verify_web/README.md)를 참고하세요.

### C++ 비전 프로젝트 빌드 (Windows x64)

VS Code, CMake, Visual Studio Build Tools 2026(MSVC v141), OpenCV 3.4.15(`C:\opencv`, vc15)가 설치된 환경에서 프로젝트 루트의 PowerShell로 실행합니다.

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -T v141 -DCMAKE_GENERATOR_INSTANCE="C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools" -DOpenCV_DIR="C:/opencv/build"
cmake --build build --config Release
.\build\Release\main.exe
```

설치 절차와 빌드 문제 해결은 [Windows 개발환경 설정](docs/windows-setup.md)을 참고하세요.

