# ver1·JitRL ReAct 방식 재실험 (v1r 4s) — r4090 ALFWorld 결과

- 서버: r4090 (RTX 4090 × 2, `alf2`: Qwen3-8B bf16 :8004, :8006. KV cache는 서버마다 40,400 token)
- 코드: `97a334e` (`all` phase 줄)
  - 실행 중에 결과 문서를 커밋하고 rebase했습니다. 그래서 14:24 이후의 `status`/`summary` 줄에는 `14c3327`이 찍혀 있습니다.
  - 바뀐 것은 `docs/results/`의 문서 두 개뿐이고 코드는 같습니다.
- 실행: 2026-12-09 09:55:52 – 17:23:09 KST (약 7시간 27분), `scripts/run_v1r_4s.sh r4090 all` (`--policy think`)
  - arm마다 6개 프로세스(`ALF_SHARDS=6`, `task index % 6`)
  - 시작 전에 `smoke_offline`, `check`, `smoke`를 모두 통과했습니다.
  - vLLM은 이전 실험이 띄운 서버를 그대로 썼습니다. 같은 모델, 같은 revision, bf16입니다.
- 맡은 것: ALFWorld **E**(`ens`), **E1**(`ens1`), 각 134 task. C, F, J는 s5090이 돌렸습니다.
- 데이터: `data/alfworld_room_demos.json`(K = 3, 그룹 = 방 종류). test는 `data/alfworld_valid_unseen_134.json`이고, task마다 1회입니다.
- 부스팅: s5090이 돌린 `data/v1r_boost/alf_K3/<방>.json`을 썼습니다.
- `FAILED`는 없었고, 다시 돌린 job도 없습니다. `progress.txt`의 마지막 줄은 `COMPLETE r4090`입니다.

다른 서버 결과와 합치기 전의 결과입니다.

## 성공률 (%, n = 134; 괄호 안은 방별 task 수)

| | all | bathroom (19) | bedroom (27) | kitchen (77) | living_room (11) |
|---|---|---|---|---|---|
| ens | 52.24 | 47.4 | 37.0 | 62.3 | 27.3 |
| ens1 | 49.25 | 57.9 | 51.9 | 46.8 | 45.5 |

비교할 때 참고할 값입니다.

| 출처 | arm | 성공률 (%) |
|---|---|---|
| s5090, 같은 `--policy think`, 134 task | `fewshot` | 56.0 |
| s5090, 같은 `--policy think`, 134 task | `context` | 57.5 |
| s5090, 같은 `--policy think`, 134 task | JitRL | 57.5 |
| 이전 실험 `runs/v1_4s` | ver1 `ens` (생각 없이 점수) | 44.03 |
| 이전 실험 `runs/v1_4s` | ver1 `ens1` (생각 없이 점수) | 38.81 |
| 이전 실험 `runs/v1_4s` | ReAct | 53.73 |
| 이전 실험 `runs/v1_4s` | AWM | 59.70 |
| 이전 실험 `runs/v1_4s` | ACE | 58.96 |
| 이전 실험 `runs/v1_4s` | ReasoningBank | 54.48 |
| 이전 실험 `runs/v1_4s` | JitRL | 21.64 |

## 노트가 action을 바꾼 step 수 (`n_changed`)

| | step | changed | bathroom | bedroom | kitchen | living_room |
|---|---|---|---|---|---|---|
| ens | 2,805 | 1,122 (40.0%) | 41.5% | 55.2% | 37.7% | 18.4% |
| ens1 | 3,007 | 1,962 (65.2%) | 70.4% | 68.1% | 64.1% | 58.8% |

## 속도

12개 프로세스가 같이 돌 때 잰 값입니다. 끝날 무렵에는 프로세스가 줄어서 조건이 다릅니다.

| 방 (노트 수) | ens s/step | ens1 s/step |
|---|---|---|
| kitchen (5) | 61.8 | 58.8 |
| living_room (2) | 38.5 | 32.1 |
| bathroom (5) | 34.5 | 30.3 |
| bedroom (2) | 25.4 | 23.6 |

- runbook 예상은 3~5시간이었는데, 실제로는 7시간 27분 걸렸습니다.
  - kitchen이 runbook의 가정보다 두 배 넘게 느렸습니다. 가정은 s5090의 17.6~19.3 s/step을 1.3배 한 23~25 s/step이었습니다.
- 막바지 약 1시간은 GPU 하나만 썼습니다.
  - `alf_port`([scripts/run_v1r_4s.sh](../../scripts/run_v1r_4s.sh))는 포트를 `shard 번호 % 2`로 고릅니다.
  - 홀수 번호 프로세스가 먼저 끝나서, 남은 짝수 번호 프로세스 6개가 모두 :8004(GPU 0)에 몰렸습니다. 이때 :8006(GPU 1)은 놀았습니다.
  - 실행 중에는 손대지 않았습니다. 결과에는 영향이 없습니다.

## `summary` 원문

```
== data/v1r_boost/alf_K3 (boosting)
bathroom                         K=3 status=complete stage0 loss=29.807 top1=0.260 -> loss=19.981 top1=0.380 alphas=[0.487, 0.483, 0.155, 0.024, 0.026]
bedroom                          K=3 status=complete stage0 loss=28.531 top1=0.273 -> loss=25.295 top1=0.273 alphas=[0.553, 0.417]
kitchen                          K=3 status=complete stage0 loss=23.744 top1=0.380 -> loss=17.686 top1=0.460 alphas=[0.606, 0.204, 0.466, 0.035, 0.078]
living_room                      K=3 status=complete stage0 loss=20.019 top1=0.447 -> loss=18.097 top1=0.447 alphas=[0.478, 0.027]
== runs/v1r_4s/alf_K3/eval
ens      all=52.24 (n=134) | bathroom=47.4(19) bedroom=37.0(27) kitchen=62.3(77) living_room=27.3(11)
ens1     all=49.25 (n=134) | bathroom=57.9(19) bedroom=51.9(27) kitchen=46.8(77) living_room=45.5(11)
```
