# A0912 + Robotiq 2F-85 peg-in-hole 모방학습 (MuJoCo)

두산 A0912 협동로봇과 Robotiq 2F-85 그리퍼를 MuJoCo에 직접 구성하고, 사각 못을 구멍에 꽂는 조립 작업을
전문가 시연 데이터로 모방학습(ACT)해 학습에 쓰지 않은 새 배치에서 성공률을 잰다.

- 시뮬레이터: MuJoCo 4.1 (CPU만 사용, NVIDIA GPU 불필요)
- 로봇: Doosan A0912 (doosan-robot2 URDF에서 직접 변환) + Robotiq 2F-85 (MuJoCo Menagerie)
- 작업: 25 mm 사각 못 → 28 mm 사각 구멍(틈새 3 mm), 깊이 ≥ 20 mm & 축 오차 ≤ 3 mm 1초 유지 시 성공
- 결과: 학습·선택에 쓰지 않은 새 배치 50개(시험 시드 40000~40049)에서 **41/50 성공 (82%, 95% 구간 69~90%)**, 최종 모델은 5차(다시 집기를 배운 ACT)
- 리포트: [report/REPORT.md](report/REPORT.md), 결과 영상: [report/videos/](report/videos/)
- 설계 선택과 이유: [DECISIONS.md](DECISIONS.md)

## 진행 상태

| 단계 | 내용 | 상태 |
|---|---|---|
| 1 | 로봇 모델 변환·결합·점검, 장면, 성공 조건 | 완료 |
| 2 | 스크립트 전문가, 시연 데이터 | 완료 |
| 3 | ACT 학습(5개 모델), 평가, 실패 분석, 강건성 시험 | 완료 |
| 4 | 리포트, 결과 영상, 체크포인트·데이터 정리, 새로 받은 저장소에서 재현 확인 | 완료 |

## 설치

Python 3.12와 [uv](https://docs.astral.sh/uv/)가 필요하다. Windows 11과 Linux에서 같은 명령으로 동작한다.

```bash
uv sync            # .venv 생성, 의존성 설치 (uv.lock 고정 버전)
```

CPU 스레드는 4개로 제한해 실행한다 (`OMP_NUM_THREADS=4`; 스크립트 안에서도 기본값으로 설정).

학습 스크립트는 `--device auto`로 NVIDIA GPU(cuda) → Intel GPU(xpu) → CPU 순서로 장치를 고른다.
`uv sync`로 만든 `.venv`는 CPU용 PyTorch다. 이 저장소의 결과는 노트북의 Intel Arc 140V 내장 GPU에서 학습했고,
그 환경은 아래처럼 따로 만들었다 (DECISIONS.md D21). NVIDIA GPU가 있으면 `.venv`에 CUDA용 PyTorch를 설치하면 된다.

```bash
# (선택) Intel GPU용 환경: torch 2.15.0+xpu, torchvision 0.29.2+xpu
uv venv -p 3.12 .venv-xpu
uv pip install --python .venv-xpu/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/xpu
uv pip install --python .venv-xpu/Scripts/python.exe -e .
```

## 빠른 확인 (내려받기 없이)

최종 모델의 체크포인트(`checkpoints/act_v5.pt`, 27 MB)가 저장소에 들어 있다. 설치 뒤 바로 시험 시드에서 몇 회 돌려 볼 수 있다.
CPU만으로 한 회에 30초~1분 걸리고, 처음 한 번은 ImageNet ResNet18 가중치(약 45 MB)를 torchvision이 내려받는다.

```bash
uv sync
uv run python scripts/eval_policy.py --ckpt checkpoints/act_v5.pt --tag quick --start-seed 40000 --n 3 --n-exec 40 --videos 1
#   -> outputs/eval/quick.json, outputs/videos/eval/quick/*.mp4 (성공·실패 영상)
```

리포트의 시험 시드 결과(41/50)는 `--n 50`으로 같은 명령을 돌린 것이다. 같은 시드라도 CPU 스레드 수나 장치(CPU, GPU)가 다르면
부동소수점 계산 순서가 달라져 일부 회의 결과가 바뀔 수 있다.

## 내려받기

용량이 큰 결과는 git에 넣지 않고 Google Drive에 올렸다. `scripts/package_release.py`로 만든 묶음이다.

| 파일 | 크기 | 내용 | 링크 |
|---|---|---|---|
| `checkpoints.zip` | 124 MB | 다섯 모델의 체크포인트와 학습 기록 (`outputs/`에 풀면 `outputs/checkpoints/`) | [내려받기](https://drive.google.com/file/d/1qPZh7t4FgQBWXe28ppIAMQK8MJBpfw6O/view?usp=sharing) |
| `demos_v5.hdf5` | 1.2 GB | 최종 모델의 시연 200개 (`outputs/data/`에 둔다) | [내려받기](https://drive.google.com/file/d/1tWr4xj8BfI8cEpKFn7RAhKb6CGyODoj3/view?usp=sharing) |
| `eval_records.zip` | 91 MB | 모든 평가의 결과·스텝별 기록과 평가 영상 (`outputs/`에 풀면 `outputs/eval/`, `outputs/videos/`) | [내려받기](https://drive.google.com/file/d/1tLEITAmi7tY7UobObI6S7XRShiVr11jH/view?usp=sharing) |
| `SHA256SUMS.txt` | 1 KB | 위 세 파일의 체크섬 | [내려받기](https://drive.google.com/file/d/1WjMgSAxYAqWJHIujfTyS0Bw3jFnFBQkm/view?usp=sharing) |

받은 파일은 아래 SHA256 값과 비교해 확인할 수 있다(PowerShell: `Get-FileHash <파일> -Algorithm SHA256`, Linux: `sha256sum <파일>`).

```
6f996623ba3217d901b40a5ac39c35e043fcb940645866935d18e28a1f1cb96c  checkpoints.zip
81e6c20769bcf5ce843c4a4d814be43a23b59191b2a6556ca10607ad1dc96a27  demos_v5.hdf5
da69f0a960ece72e5b05984b9836696d8dd1c7321e3ddfab3e4f3a8805d7aaa3  eval_records.zip
```

## 실행

```bash
# (선택) 원본 로봇 파일 내려받기 + 변환. 변환 결과는 assets/robot/에 이미 들어 있다.
uv run python scripts/fetch_assets.py     # doosan-robot2, mujoco_menagerie를 고정 커밋으로 third_party/에
uv run python scripts/build_robot.py      # .dae -> .stl, URDF -> MJCF, 그리퍼 결합 -> assets/robot/a0912_2f85.xml

# 모델 점검 (약 1분): 관절 한계, 서보 응답, 그리퍼 개폐, 충돌, 집어 들기, IK, 두산 MJCF와 FK 비교
# (두산 MJCF와의 FK 비교는 fetch_assets.py로 원본을 받은 뒤에만 다시 계산하고, 없으면 기록된 값을 그대로 둔다)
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

학습과 평가. 모델은 다섯 번 만들었다(1차 → 실패 분석 → 데이터 개선 → 인식 개선 → 카메라 위치 → 다시 집기, DECISIONS.md D24~D40).
아래 시간은 Intel Arc 140V 내장 GPU 기준이고, `uv run python` 대신 `.venv-xpu/Scripts/python.exe`로 실행했다.
학습이 GPU 메모리 오류 등으로 멈추면 같은 명령에 `--resume`을 붙여 마지막 저장 지점(500스텝마다)부터 잇는다.
평가도 멈춘 곳부터 다시 돈다(같은 `--tag`로 다시 실행).
줄 끝의 `\`는 bash의 줄 잇기다. Windows PowerShell에서는 한 줄로 붙여 쓰거나 `` ` ``(백틱)으로 바꾼다.

```bash
# (점검) 시연 2개 과적합 시험: 손실이 0 근처로 가고 그 두 배치에서 성공하는지
uv run python scripts/extract_features.py --episodes 0-1 --copies 1
uv run python scripts/train_act.py --feat-dir outputs/features/ep0-1_c1 --name overfit2 --steps 3000 --warmup 100 --sched const --no-aug --dropout 0
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/overfit2/final.pt --tag overfit2_trainseeds --start-seed 0 --n 2

# 1차 모델: 시연 100개, 고정 ResNet18 특징(원본 1 + 증강 3 사본, 약 5분, 4.6 GB)
uv run python scripts/extract_features.py --copies 4                                  # -> outputs/features/all_c4/
uv run python scripts/train_act.py --feat-dir outputs/features/all_c4 --name act_main --steps 15000 --batch 64 --ckpt-every 500
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_main/final.pt --tag main          # 50회, 약 20분

# 2차 데이터: 전문가가 일부러 어긋난 뒤 바로잡는 시연 200개 (약 30분, 1 GB)
uv run python scripts/collect_demos.py --n 200 --noise-deg 0.3 --grasp-offset-mm 8 --approach-offset-mm 15 \
    --transport-offset-mm 15 --out outputs/data/demos_v2.hdf5
uv run python scripts/data_stats.py --src outputs/data/demos_v2.hdf5 --tag v2
uv run python scripts/extract_features.py --src outputs/data/demos_v2.hdf5 --out outputs/features/v2_c4 --copies 4

# 2차 모델: 구조는 1차와 같고 데이터만 다르다
uv run python scripts/train_act.py --demos outputs/data/demos_v2.hdf5 --feat-dir outputs/features/v2_c4 \
    --name act_v2 --steps 20000 --batch 64 --ckpt-every 500
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v2/final.pt --tag main_v2

# 3차 모델: 2차 데이터 + 원본 영상에서 학습하는 공간 소프트맥스 키포인트(카메라당 16개)
uv run python scripts/cache_images.py --src outputs/data/demos_v2.hdf5 --out outputs/features/v2_img   # 3.5 GB
uv run python scripts/train_act.py --demos outputs/data/demos_v2.hdf5 --feat-dir outputs/features/v2_c4 \
    --img-dir outputs/features/v2_img --kp 16 --name act_v3 --steps 20000 --batch 64 --ckpt-every 500
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v3/final.pt --tag main_v3

# 4차 모델: 2차와 같은 시연 설정, 손목 카메라만 손끝 옆으로 (후보 위치 비교: compare_wrist_mounts.py)
uv run python scripts/compare_wrist_mounts.py           # -> report/eval/wrist_mount_candidates.json
uv run python scripts/collect_demos.py --n 200 --noise-deg 0.3 --grasp-offset-mm 8 --approach-offset-mm 15 \
    --transport-offset-mm 15 --wrist-mount side --out outputs/data/demos_v4.hdf5
uv run python scripts/extract_features.py --src outputs/data/demos_v4.hdf5 --out outputs/features/v4_c4 --copies 4
uv run python scripts/train_act.py --demos outputs/data/demos_v4.hdf5 --feat-dir outputs/features/v4_c4 \
    --name act_v4 --steps 20000 --batch 64 --ckpt-every 500
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v4/final.pt --tag main_v4   # 카메라 위치는 체크포인트에서 읽음

# 5차 모델 (최종): 2차와 같은 시연 설정 + 들었다 놓고 다시 집기 (약 80분, 1.2 GB)
uv run python scripts/check_regrasp.py --n 30           # 집기 방법별 손 안 치우침 -> report/eval/regrasp_check.json
uv run python scripts/collect_demos.py --n 200 --noise-deg 0.3 --grasp-offset-mm 8 --approach-offset-mm 15 \
    --transport-offset-mm 15 --regrasp --out outputs/data/demos_v5.hdf5
uv run python scripts/extract_features.py --src outputs/data/demos_v5.hdf5 --out outputs/features/v5_c4 --copies 4
uv run python scripts/train_act.py --demos outputs/data/demos_v5.hdf5 --feat-dir outputs/features/v5_c4 \
    --name act_v5 --steps 20000 --batch 64 --ckpt-every 500
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag main_v5
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag v5_exec40 --n-exec 40 --videos 1

# 실패 분석
uv run python scripts/run_expert.py --n 50 --start-seed 10000 --out outputs/eval/expert_seeds10000.json --traj
uv run python scripts/analyze_eval.py --tag main --expert outputs/eval/expert_seeds10000.json
                                     # 못이 구멍에 처음 닿는 순간의 위치·yaw 오차 -> report/figures/eval_main_attempt.png
uv run python scripts/figure_wrist_view.py              # 6 mm 어긋남이 카메라에 몇 px로 보이는지
uv run python scripts/inhand_analysis.py --tags main main_v2 v2_exec40 val_v5_exec40 v5_exec40 test2_v5   # TCP 위치 vs 손 안 치우침
uv run python scripts/misalignment_bins.py --tags main main_v2 main_v3 main_v4 main_v5 v2_exec40 v4_exec40 v5_exec40 \
    final_test test2_v2 test2_v5                         # 어긋남별 성공률
uv run python scripts/plot_training.py --runs act_main act_v2 act_v3 act_v4 act_v5     # -> report/figures/training_loss.png

# 실행 방식과 모델 선택은 검증 시드 20000~20049에서 (DECISIONS.md D30, D37)
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v2/final.pt --tag val_v2_exec10 --start-seed 20000
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v2/final.pt --tag val_v2_exec40 --start-seed 20000 --n-exec 40
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v3/final.pt --tag val_v3_exec40 --start-seed 20000 --n-exec 40
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v4/final.pt --tag val_v4_exec40 --start-seed 20000 --n-exec 40
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag val_v5_exec10 --start-seed 20000
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag val_v5_exec40 --start-seed 20000 --n-exec 40
uv run python scripts/robustness_table.py --base val_v2_exec40 --variants val_v2_exec10 val_v4_exec40 val_v5_exec40 val_v5_exec10 \
    --name validation_models_v5
# (시험해 보고 쓰지 않은 것) 멈출 때 재계획, 진단용 상수 보정
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag val_v5_ros --start-seed 20000 --n-exec 40 --replan-on-stop
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag val_v5_shift --start-seed 20000 --n-exec 40 --shift-mm 0 -4.5

# 최종 시험: 5차와 2차를 한 번도 쓰지 않은 시드 40000~40049에서 한 번씩 (40스텝 전체 실행)
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag test2_v5 --start-seed 40000 --n-exec 40 --videos 3
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v2/final.pt --tag test2_v2 --start-seed 40000 --n-exec 40
uv run python scripts/robustness_table.py --base test2_v2 --variants test2_v5 --name test2_v2_vs_v5
#   (이전 최종 후보였던 2차의 시험 시드 30000~ 결과: --tag final_test --start-seed 30000)

# 강건성 시험 (최종 설정, 평가 시드 10000~10049): 카메라 지연과 청크 실행 방식
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag v5e40_lat50 --n-exec 40 --latency-ms 50
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag v5e40_lat100 --n-exec 40 --latency-ms 100
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag v5e40_lat200 --n-exec 40 --latency-ms 200
uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_v5/final.pt --tag v5e40_lat400 --n-exec 40 --latency-ms 400
uv run python scripts/robustness_table.py --base v5_exec40 --variants v5e40_lat50 v5e40_lat100 v5e40_lat200 \
    v5e40_lat400 main_v5 --name robustness_final_v5                  # main_v5 = 같은 모델, 10스텝 실행 후 재계획
```

## 결과 (요약)

| 모델 | 바꾼 것 | 평가 시드 10000~ | 검증 시드 20000~ | 시험 시드 |
|---|---|---|---|---|
| 1차 | 시연 100개, 고정 ResNet18 토큰 | 14/50 (28%) * | | |
| 2차 | 어긋났다 바로잡는 시연 200개 | 37/50 (74%) | 40/50 (80%) | 30000~: 41/50, 40000~: 37/50 |
| 3차 | 2차 + 학습되는 공간 소프트맥스 키포인트 | 26/50 (52%) * | 35/50 (70%) | |
| 4차 | 2차 + 손목 카메라를 손끝 옆으로 이동 | 35/50 (70%) | 38/50 (76%) | |
| **5차 (최종)** | 2차 + 들었다 놓고 다시 집기(못을 손 안에서 기계적으로 가운데 맞춤) | 46/50 (92%) | 41/50 (82%) | **40000~: 41/50 (82%)** |

\* 표시는 사전 규칙(10스텝 실행 후 재계획) 결과만 있는 경우이고, 나머지는 최종 실행 방식(40스텝 전체 실행 후 재계획)이다.
실행 방식별 전체 표는 리포트 5절에 있다.

- 평가 시드는 처음부터 정한 평가용, 검증 시드는 1차 결과 이후의 선택(실행 방식, 모델)용, 시험 시드는 최종 확인에만 썼다.
- 성패는 못이 구멍에 처음 닿는 순간의 어긋남으로 거의 갈린다: 4 mm 미만 100%, 8 mm 이상 3% (547회).
- 실패는 다가가기 끝의 지나침 → 못을 손 안에서 치우쳐 잡음 → 구멍에서 y 방향으로 어긋남 → 테두리에 얹힌 채 그리퍼를 열어 쓰러짐이었다.
  2차는 이 상태를 시연에 넣어 정책이 치우침을 보정하게 했고, 5차는 다시 집기로 치우침 자체를 없앴다.
- 남은 실패의 주원인은 정책이 배치와 무관하게 구멍보다 y로 약 4.5 mm 옆을 겨누는 일정한 치우침이다(전문가 시연에는 없음).
  진단용으로 이 값만큼 옮기면 검증 시드 82% → 90%. 자세한 분석은 리포트 6절, DECISIONS.md D37~D40.
- 강건성 시험(최종 설정, 평가 시드 짝 비교): `report/eval/robustness_final_v5.md`

## 폴더 구조

```
assets/robot/          변환된 로봇 모델(MJCF, STL)과 라이선스·수정 내역(NOTICE.md)
src/a0912sim/          robot.py(상수) scene.py(장면·카메라) task.py(작업·성공 조건)
                       env.py(20 Hz 환경) ik.py(역기구학) expert.py(스크립트 전문가, DART 노이즈, 어긋남 변화)
                       rollout.py(에피소드 루프, 실패 유형 분류, Wilson 구간, 스텝 기록) video.py(결과 영상)
                       features.py(고정 ResNet18 특징, 증강) act.py(ACT, 키포인트 CNN) dataset.py(학습 샘플)
                       policy.py(청크 실행, 시간 앙상블, 카메라 지연 버퍼) device.py(cuda/xpu/cpu 선택)
scripts/               fetch_assets / build_robot / check_robot / check_task          (1단계: 모델·작업)
                       run_expert / collect_demos / data_stats / export_lerobot        (2단계: 전문가·데이터)
                       extract_features / cache_images / train_act / eval_policy       (3단계: 학습·평가)
                       analyze_eval / robustness_table / figure_wrist_view             (실패 분석·강건성)
report/                REPORT.md(결과 리포트), 점검·평가 수치(JSON), figures/(그림), videos/(대표 결과 영상)
third_party/           내려받은 원본 (git 제외)
outputs/               데이터셋·특징·체크포인트·전체 평가 기록과 영상 (git 제외, 다운로드 링크로 제공)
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
| 2차 시연 (최종 모델용) | 200개 (203번 시도, 실패 3개 버림), 35,612 프레임. 다가가기·이동 끝 5~15 mm 어긋남 후 바로잡기, 집기 위치 ±8 mm |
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
