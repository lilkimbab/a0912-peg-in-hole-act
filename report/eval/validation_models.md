| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |
|---|---|---|---|---|---|---|
| val_v2_exec10: camera latency 0 ms, execute 10 of 40 steps, then replan | 24/50 (48%) | 35~61% | (기준) |  | dropped 26 | 0 ms |
| val_v2_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 40/50 (80%) | 67~89% | 4 / 20 | 0.002 | dropped 10 | 0 ms |
| val_v3_exec10: camera latency 0 ms, execute 10 of 40 steps, then replan | 23/50 (46%) | 33~60% | 11 / 10 | 1.000 | dropped 27 | 0 ms |
| val_v3_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 35/50 (70%) | 56~81% | 4 / 15 | 0.019 | dropped 15 | 0 ms |
