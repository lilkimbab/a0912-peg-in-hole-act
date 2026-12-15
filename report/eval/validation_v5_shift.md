| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |
|---|---|---|---|---|---|---|
| val_v5_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 41/50 (82%) | 69~90% | (기준) |  | dropped 5, jammed 4 | 0 ms |
| val_v5_shift: camera latency 0 ms, execute 40 of 40 steps, then replan | 45/50 (90%) | 79~96% | 5 / 9 | 0.424 | grasp_fail 1, dropped 4 | 0 ms |
| val_v2_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 40/50 (80%) | 67~89% | 5 / 4 | 1.000 | dropped 10 | 0 ms |
