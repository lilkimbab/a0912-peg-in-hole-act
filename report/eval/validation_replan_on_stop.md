| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |
|---|---|---|---|---|---|---|
| val_v2_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 40/50 (80%) | 67~89% | (기준) |  | dropped 10 | 0 ms |
| val_v2_ros: camera latency 0 ms, execute up to 40 steps, replan where the motion stops | 30/50 (60%) | 46~72% | 14 / 4 | 0.031 | dropped 20 | 0 ms |
| val_v5_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 41/50 (82%) | 69~90% | 4 / 5 | 1.000 | dropped 5, jammed 4 | 0 ms |
| val_v5_ros: camera latency 0 ms, execute up to 40 steps, replan where the motion stops | 37/50 (74%) | 60~84% | 9 / 6 | 0.607 | dropped 10, jammed 3 | 0 ms |
