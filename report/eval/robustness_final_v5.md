| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |
|---|---|---|---|---|---|---|
| v5_exec40: camera latency 0 ms, execute 40 of 40 steps, then replan | 46/50 (92%) | 81~97% | (기준) |  | dropped 2, jammed 2 | 0 ms |
| v5e40_lat50: camera latency 50 ms, execute 40 of 40 steps, then replan | 41/50 (82%) | 69~90% | 8 / 3 | 0.227 | dropped 8, jammed 1 | 50 ms |
| v5e40_lat100: camera latency 100 ms, execute 40 of 40 steps, then replan | 44/50 (88%) | 76~94% | 5 / 3 | 0.727 | dropped 5, jammed 1 | 99 ms |
| v5e40_lat200: camera latency 200 ms, execute 40 of 40 steps, then replan | 41/50 (82%) | 69~90% | 8 / 3 | 0.227 | dropped 5, jammed 3, timeout 1 | 198 ms |
| v5e40_lat400: camera latency 400 ms, execute 40 of 40 steps, then replan | 41/50 (82%) | 69~90% | 9 / 4 | 0.267 | dropped 8, jammed 1 | 393 ms |
| main_v5: camera latency 0 ms, execute 10 of 40 steps, then replan | 26/50 (52%) | 39~65% | 21 / 1 | 0.000 | dropped 10, jammed 14 | 0 ms |
