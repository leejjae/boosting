# ver1 4s — r4090 ALFWorld 결과

- 서버: r4090 (RTX 4090 × 2, `alf2`: Qwen3-8B bf16 :8004, :8006). 임베딩 Qwen3-Embedding-8B(CPU, :8010)
- 코드: `91930b4` (`progress.txt`의 모든 phase 줄)
- 실행: 2026-12-08 09:45 – 19:21 KST, `scripts/run_v1_4s.sh r4090 all`
- 데이터: `data/alfworld_room_demos.json`(K = 3, 그룹 = 방 종류), test = `data/alfworld_valid_unseen_134.json`, task마다 1회
- 참고: nofs `ens` 샤드 2개는 17:44에 :8004 → :8006으로 옮겨 다시 띄웠습니다(같은 인자, 끝난 task는 건너뜀).
  그래서 `progress.txt`에 그 샤드의 `FAILED`가 남아 있습니다. 그 뒤 `all`을 다시 실행해 `COMPLETE r4090`을 찍었습니다.

다른 서버 결과와 합치기 전의 중간 결과입니다.

## 성공률 (%, n = 134; 괄호 안은 방별 task 수)

| | all | bathroom (19) | bedroom (27) | kitchen (77) | living_room (11) |
|---|---|---|---|---|---|
| main context | 37.31 | 31.6 | 51.9 | 36.4 | 18.2 |
| main ens | 44.03 | 52.6 | 59.3 | 40.3 | 18.2 |
| main ens1 | 38.81 | 5.3 | 55.6 | 44.2 | 18.2 |
| main fewshot | 23.88 | 31.6 | 18.5 | 24.7 | 18.2 |
| nofs context | 18.66 | 10.5 | 48.1 | 13.0 | 0.0 |
| nofs ens | 17.16 | 5.3 | 48.1 | 11.7 | 0.0 |
| nofs ens1 | 28.36 | 36.8 | 66.7 | 15.6 | 9.1 |
| nofs fewshot | 8.21 | 0.0 | 25.9 | 5.2 | 0.0 |
| base ace | 58.96 | 31.6 | 55.6 | 71.4 | 27.3 |
| base awm | 59.70 | 47.4 | 48.1 | 71.4 | 27.3 |
| base jitrl | 21.64 | 21.1 | 22.2 | 22.1 | 18.2 |
| base react | 53.73 | 42.1 | 51.9 | 61.0 | 27.3 |
| base reasoningbank | 54.48 | 31.6 | 51.9 | 63.6 | 36.4 |

- ver1 main = few-shot D 포함, nofs = few-shot을 뺀 ablation. baseline은 모두 같은 D(`pool[:3]`)를 prompt에 넣었습니다.

## `summary` 원문

```
== runs/v1_4s/alf_K3
bathroom                         K=3 status=complete stage0 loss=10.835 top1=0.340 -> loss=10.425 top1=0.340 alphas=[0.177, 0.005, 0.127, 0.314, 0.216]
bedroom                          K=3 status=complete stage0 loss=12.897 top1=0.394 -> loss=12.826 top1=0.394 alphas=[1.0, 1.0, 0.526]
kitchen                          K=3 status=complete stage0 loss=7.573 top1=0.360 -> loss=6.755 top1=0.500 alphas=[1.0, 0.766]
living_room                      K=3 status=complete stage0 loss=12.350 top1=0.395 -> loss=11.443 top1=0.395 alphas=[0.596, 0.342]
context  all=37.31 (n=134) | bathroom=31.6(19) bedroom=51.9(27) kitchen=36.4(77) living_room=18.2(11)
ens      all=44.03 (n=134) | bathroom=52.6(19) bedroom=59.3(27) kitchen=40.3(77) living_room=18.2(11)
ens1     all=38.81 (n=134) | bathroom=5.3(19) bedroom=55.6(27) kitchen=44.2(77) living_room=18.2(11)
fewshot  all=23.88 (n=134) | bathroom=31.6(19) bedroom=18.5(27) kitchen=24.7(77) living_room=18.2(11)
== runs/v1_4s/alf_K3_nofs
bathroom                         K=3 status=complete stage0 loss=13.579 top1=0.300 -> loss=11.621 top1=0.300 alphas=[1.0, 0.416, 0.057]
bedroom                          K=3 status=complete stage0 loss=14.898 top1=0.333 -> loss=13.199 top1=0.364 alphas=[1.0, 0.484, 0.438]
kitchen                          K=3 status=complete stage0 loss=10.378 top1=0.300 -> loss=6.287 top1=0.480 alphas=[0.975, 0.888, 0.096, 0.338]
living_room                      K=3 status=complete stage0 loss=17.938 top1=0.316 -> loss=15.015 top1=0.342 alphas=[0.797, 0.013]
context  all=18.66 (n=134) | bathroom=10.5(19) bedroom=48.1(27) kitchen=13.0(77) living_room=0.0(11)
ens      all=17.16 (n=134) | bathroom=5.3(19) bedroom=48.1(27) kitchen=11.7(77) living_room=0.0(11)
ens1     all=28.36 (n=134) | bathroom=36.8(19) bedroom=66.7(27) kitchen=15.6(77) living_room=9.1(11)
fewshot  all=8.21 (n=134) | bathroom=0.0(19) bedroom=25.9(27) kitchen=5.2(77) living_room=0.0(11)
== runs/v1_4s/alf_base_K3 (baselines)
ace      all=58.96 (n=134) | bathroom=31.6(19) bedroom=55.6(27) kitchen=71.4(77) living_room=27.3(11)
awm      all=59.70 (n=134) | bathroom=47.4(19) bedroom=48.1(27) kitchen=71.4(77) living_room=27.3(11)
jitrl    all=21.64 (n=134) | bathroom=21.1(19) bedroom=22.2(27) kitchen=22.1(77) living_room=18.2(11)
react    all=53.73 (n=134) | bathroom=42.1(19) bedroom=51.9(27) kitchen=61.0(77) living_room=27.3(11)
reasoningbank all=54.48 (n=134) | bathroom=31.6(19) bedroom=51.9(27) kitchen=63.6(77) living_room=36.4(11)
```
