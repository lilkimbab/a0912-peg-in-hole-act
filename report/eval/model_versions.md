| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |
|---|---|---|---|---|---|---|
| main: camera latency 0 ms, execute 10 of 40 steps, then replan | 14/50 (28%) | 17~42% | (기준) |  | dropped 35, jammed 1 | 0 ms |
| main_v2: camera latency 0 ms, execute 10 of 40 steps, then replan | 27/50 (54%) | 40~67% | 3 / 16 | 0.004 | dropped 23 | 0 ms |
| main_v3: camera latency 0 ms, execute 10 of 40 steps, then replan | 26/50 (52%) | 39~65% | 6 / 18 | 0.023 | dropped 22, jammed 2 | 0 ms |
| main_v4: camera latency 0 ms, execute 10 of 40 steps, then replan | 21/50 (42%) | 29~56% | 10 / 17 | 0.248 | dropped 29 | 0 ms |
| v2_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 37/50 (74%) | 60~84% | 3 / 26 | 0.000 | dropped 13 | 0 ms |
| v4_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 35/50 (70%) | 56~81% | 5 / 26 | 0.000 | dropped 15 | 0 ms |
