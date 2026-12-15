| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |
|---|---|---|---|---|---|---|
| v2_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 37/50 (74%) | 60~84% | (기준) |  | dropped 13 | 0 ms |
| v2e40_lat50: camera latency 50 ms, execute 40 of 40 steps, then replan | 32/50 (64%) | 50~76% | 7 / 2 | 0.180 | dropped 17, jammed 1 | 50 ms |
| v2e40_lat100: camera latency 100 ms, execute 40 of 40 steps, then replan | 34/50 (68%) | 54~79% | 6 / 3 | 0.508 | dropped 15, jammed 1 | 99 ms |
| v2e40_lat200: camera latency 200 ms, execute 40 of 40 steps, then replan | 31/50 (62%) | 48~74% | 11 / 5 | 0.210 | dropped 19 | 198 ms |
| v2e40_lat400: camera latency 400 ms, execute 40 of 40 steps, then replan | 19/50 (38%) | 26~52% | 20 / 2 | 0.000 | dropped 30, jammed 1 | 394 ms |
| main_v2: camera latency 0 ms, execute 10 of 40 steps, then replan | 27/50 (54%) | 40~67% | 14 / 4 | 0.031 | dropped 23 | 0 ms |
