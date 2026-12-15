| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |
|---|---|---|---|---|---|---|
| val_v2_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 40/50 (80%) | 67~89% | (기준) |  | dropped 10 | 0 ms |
| val_v2_exec10: camera latency 0 ms, execute 10 of 40 steps, then replan | 24/50 (48%) | 35~61% | 20 / 4 | 0.002 | dropped 26 | 0 ms |
| val_v3_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 35/50 (70%) | 56~81% | 9 / 4 | 0.267 | dropped 15 | 0 ms |
| val_v4_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 38/50 (76%) | 63~86% | 7 / 5 | 0.774 | dropped 12 | 0 ms |
| val_v4_exec10: camera latency 0 ms, execute 10 of 40 steps, then replan | 20/50 (40%) | 28~54% | 21 / 1 | 0.000 | dropped 30 | 0 ms |
