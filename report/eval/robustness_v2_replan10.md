| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |
|---|---|---|---|---|---|---|
| main_v2: camera latency 0 ms, execute 10 of 40 steps, then replan | 27/50 (54%) | 40~67% | (기준) |  | dropped 23 | 0 ms |
| v2_lat50: camera latency 50 ms, execute 10 of 40 steps, then replan | 26/50 (52%) | 39~65% | 5 / 4 | 1.000 | dropped 24 | 50 ms |
| v2_lat100: camera latency 100 ms, execute 10 of 40 steps, then replan | 30/50 (60%) | 46~72% | 4 / 7 | 0.549 | dropped 20 | 99 ms |
| v2_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 37/50 (74%) | 60~84% | 4 / 14 | 0.031 | dropped 13 | 0 ms |
