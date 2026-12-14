# A0912 + Robotiq 2F-85 peg-in-hole 모방학습 (MuJoCo)

두산 A0912 협동로봇과 Robotiq 2F-85 그리퍼를 MuJoCo에 직접 구성하고, 사각 못을 구멍에 꽂는 조립 작업을
전문가 시연 데이터로 모방학습(ACT)해 학습에 쓰지 않은 새 배치에서 성공률을 잰다.

- 시뮬레이터: MuJoCo 4.1 (CPU만 사용, NVIDIA GPU 불필요)
- 로봇: Doosan A0912 (doosan-robot2 URDF에서 직접 변환) + Robotiq 2F-85 (MuJoCo Menagerie)
- 작업: 25 mm 사각 못 → 28 mm 사각 구멍(틈새 3 mm), 깊이 ≥ 20 mm & 축 오차 ≤ 3 mm 1초 유지 시 성공
- 설계 선택과 이유: [DECISIONS.md](DECISIONS.md)

## 진행 상태

| 단계 | 내용 | 상태 |
|---|---|---|
| 1 | 로봇 모델 변환·결합·점검, 장면, 성공 조건 | 완료 |
| 2 | 스크립트 전문가, 시연 데이터 | 완료 |
| 3 | ACT 학습, 평가 50회 | 진행 예정 |
| 4 | 결과 영상, 실패 분석, 리포트 | 진행 예정 |

## 설치

Python 3.12와 [uv](https://docs.astral.sh/uv/)가 필요하다. Windows 11과 Linux에서 같은 명령으로 동작한다.

```bash
uv sync            # .venv 생성, 의존성 설치 (uv.lock 고정 버전)
```

CPU 스레드는 4개로 제한해 실행한다 (`OMP_NUM_THREADS=4`; 스크립트 안에서도 기본값으로 설정).

## 실행

```bash
# (선택) 원본 로봇 파일 내려받기 + 변환. 변환 결과는 assets/robot/에 이미 들어 있다.
uv run python scripts/fetch_assets.py     # doosan-robot2, mujoco_menagerie를 고정 커밋으로 third_party/에
uv run python scripts/build_robot.py      # .dae -> .stl, URDF -> MJCF, 그리퍼 결합 -> assets/robot/a0912_2f85.xml

# 모델 점검 (약 1분): 관절 한계, 서보 응답, 그리퍼 개폐, 충돌, 집어 들기, IK, 두산 MJCF와 FK 비교
uv run python scripts/check_robot.py      # -> report/robot_check.json, report/figures/*.png

# 성공 조건 점검: 못을 손으로 배치한 5가지 경우의 판정
uv run python scripts/check_task.py       # -> report/task_check.json

# 스크립트 전문가 성공률 (렌더링 없이, 200개 약 1분)
uv run python scripts/run_expert.py --n 200 --start-seed 0                 # -> outputs/expert_eval.json
uv run python scripts/run_expert.py --n 100 --noise-deg 0.3                # 시연에 쓰는 노이즈를 넣었을 때

# 시연 100개 수집 (약 15분, 약 490 MB) + 요약
uv run python scripts/collect_demos.py --n 100 --noise-deg 0.3            # -> outputs/data/demos.hdf5
uv run python scripts/data_stats.py                                        # -> report/data_stats.json, figures/layout_coverage.png

# (선택) LeRobot v3.0 형식으로 내보내기. LeRobot은 이 명령에서만 덧붙여 설치된다.
uv run --with "lerobot[dataset]==0.7.1" python scripts/export_lerobot.py   # -> outputs/data/lerobot_a0912_peg/
```

## 폴더 구조

```
assets/robot/          변환된 로봇 모델(MJCF, STL)과 라이선스·수정 내역(NOTICE.md)
src/a0912sim/          robot.py(상수) scene.py(장면·카메라) task.py(작업·성공 조건)
                       env.py(20 Hz 환경) ik.py(역기구학) expert.py(스크립트 전문가, DART 노이즈)
                       rollout.py(에피소드 루프, 실패 유형 분류, Wilson 구간) video.py(결과 영상)
scripts/               fetch_assets / build_robot / check_robot / check_task
                       run_expert / collect_demos / data_stats / export_lerobot
report/                점검 수치(JSON)와 그림
third_party/           내려받은 원본 (git 제외)
outputs/               데이터셋·체크포인트·영상 (git 제외, 다운로드 링크로 제공)
```

## 모델 점검 결과 (요약)

| 항목 | 결과 |
|---|---|
| 직접 변환한 A0912 vs 두산 공식 MJCF (무작위 500 자세) | 위치 오차 0.0 mm, 자세 오차 < 10⁻⁵° |
| 관절 한계 (J3 ±160°, 나머지 ±360°) | 150 Nm으로 밀어도 160.65°에서 정지 |
| 위치 서보 (+15° 계단) | 90% 도달 0.05~0.12 s, 오버슈트 ≤ 1.4° |
| 그리퍼 | 열림 85.2 mm (사양 85 mm), 닫힘 0.26 s |
| 자기충돌 | HOME 0건, 무작위 자세의 12.3%에서 감지 |
| 못 집어 들기 (5회) | 5/5 성공, 미끄러짐 ≤ 0.05 mm |
| IK (작업 영역 300점) | 100% 수렴, 99백분위 오차 0.04 mm |

그림: `report/figures/` (시각 메시 vs 충돌 형상, 카메라 화면, 그리퍼 개폐, 서보 응답)

## 시연 데이터 (요약)

| 항목 | 값 |
|---|---|
| 전문가 성공률 (무작위 배치 200개) | 200/200 (95% 구간 98.1~100%) |
| 수집한 시연 | 100개 (시드 0~99, 전문가 실패로 버린 시연 0개), 17,698 프레임, 평균 8.8 s |
| 관측 | 관절각 6 + 그리퍼 개도 1, 전방·손목 카메라 128×128, 각 값의 시뮬레이션 시각 |
| 행동 | 관절 목표각 6 + 그리퍼 명령 1 (20 Hz) |
| 시연 노이즈 (DART) | 실행 명령에만 σ = 0.3° AR(1) 노이즈, 라벨은 깨끗한 전문가 명령 |
| 평가 배치 | 시드 10000~10049 (학습과 겹치지 않음), 가장 가까운 학습 배치와 평균 21.7 mm 차이 |

기준 형식은 HDF5다(형식 설명은 `scripts/collect_demos.py` 맨 위). LeRobot 형식은 위의 내보내기 명령으로 만든다.
Windows에서 LeRobot 0.7.1의 영상 인코딩은 되지만 느리고 torchcodec 디코딩이 되지 않아, 학습 경로를 LeRobot에 묶지 않았다
(DECISIONS.md D16). 데이터셋과 체크포인트는 용량 때문에 저장소에 넣지 않고 다운로드 링크로 제공한다.

## 출처와 라이선스

| 구성요소 | 출처 | 라이선스 |
|---|---|---|
| Doosan A0912 URDF·메시 | [DoosanRobotics/doosan-robot2](https://github.com/DoosanRobotics/doosan-robot2) `dsr_description2`, 커밋 `8a17c43` (jazzy) | Apache-2.0 |
| Robotiq 2F-85 MJCF·메시 | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) `robotiq_2f85`, 커밋 `c78175e` | BSD-2-Clause (Copyright 2013 ROS-Industrial) |

두 저장소의 파일을 변환·수정해 `assets/robot/`에 포함했다. 라이선스 원문은 `assets/robot/LICENSES/`,
무엇을 바꿨는지는 `assets/robot/NOTICE.md`에 있다. 두산 저장소의 공식 MJCF는 변환 결과를 검증하는 데만 썼다.
