# ver1·JitRL ReAct 방식 재실험 (v1r 4s) — r4090 ALFWorld 중간 결과

**진행 중입니다.** 2026-12-09 13:45 KST에 찍은 값입니다. 끝나면 이 파일을 134 task 결과로 바꿉니다.

- 서버: r4090 (RTX 4090 × 2, `alf2`: Qwen3-8B bf16 :8004, :8006. KV cache는 서버마다 40,400 token)
- 코드: `97a334e` (`progress.txt`의 모든 phase 줄)
- 실행: 2026-12-09 09:55 KST부터 `scripts/run_v1r_4s.sh r4090 all` (`--policy think`)
  - arm마다 6개 프로세스(`ALF_SHARDS=6`, `task index % 6`)
  - 시작 전에 `smoke_offline`, `check`, `smoke`를 모두 통과했습니다.
  - vLLM은 이전 실험이 띄운 서버를 그대로 썼습니다. 같은 모델, 같은 revision, bf16입니다.
- 맡은 것: ALFWorld **E**(`ens`), **E1**(`ens1`), 각 134 task. C, F, J는 s5090이 돌렸습니다.
- 데이터: `data/alfworld_room_demos.json`(K = 3, 그룹 = 방 종류). test는 `data/alfworld_valid_unseen_134.json`이고, task마다 1회입니다.
- 부스팅: s5090이 돌린 `data/v1r_boost/alf_K3/<방>.json`을 썼습니다.
- 13:45 KST까지 `FAILED`는 없습니다.

## 중간 성공률 (%, 괄호 안은 끝난 task 수)

| | all | bathroom | bedroom | kitchen | living_room |
|---|---|---|---|---|---|
| ens | 59.55 (89/134) | 69.2 (13/19) | 41.7 (24/27) | 67.4 (46/77) | 50.0 (6/11) |
| ens1 | 61.63 (86/134) | 84.6 (13/19) | 58.3 (24/27) | 53.5 (43/77) | 83.3 (6/11) |

- 방마다 끝난 task 수가 다르고, 쉬운 task와 어려운 task가 아직 고르게 끝나지 않았습니다. **이 값으로 결론을 내리지 않습니다.**
- 비교용으로 s5090의 ALFWorld 결과(134 task, 같은 `--policy think`)를 적습니다. `fewshot` 56.0%, `context` 57.5%, JitRL 57.5%입니다.
- 이전 실험(`runs/v1_4s`)의 결과도 적습니다. ver1 `ens`가 44.0%, JitRL이 21.6%, ReAct가 53.7%입니다.

## 노트가 action을 바꾼 step 수 (`n_changed`)

| | 끝난 task | step | changed |
|---|---|---|---|
| ens | 89 | 1,750 | 738 (42.2%) |
| ens1 | 86 | 1,757 | 1,116 (63.5%) |

## 속도 (12개 프로세스가 같이 돌 때)

| 방 (노트 수) | s/step |
|---|---|
| kitchen (5) | 약 58 |
| bathroom (5) | 약 37 |
| living_room (2) | 약 38 |
| bedroom (2) | 약 23~24 |

- 처리 속도는 arm마다 시간당 16~19 task입니다.
- kitchen은 runbook의 가정보다 두 배 넘게 느립니다. 가정은 s5090의 17.6~19.3 s/step을 1.3배 한 23~25 s/step이었습니다.
- 그래서 13:35 KST에 계산한 예상 종료 시각은 16:30~17:15 KST입니다. 시작부터 약 6.5~7.3시간이고, runbook 예상(3~5시간)보다 깁니다.

## `summary` 원문 (13:45 KST)

```
== data/v1r_boost/alf_K3 (boosting)
bathroom                         K=3 status=complete stage0 loss=29.807 top1=0.260 -> loss=19.981 top1=0.380 alphas=[0.487, 0.483, 0.155, 0.024, 0.026]
bedroom                          K=3 status=complete stage0 loss=28.531 top1=0.273 -> loss=25.295 top1=0.273 alphas=[0.553, 0.417]
kitchen                          K=3 status=complete stage0 loss=23.744 top1=0.380 -> loss=17.686 top1=0.460 alphas=[0.606, 0.204, 0.466, 0.035, 0.078]
living_room                      K=3 status=complete stage0 loss=20.019 top1=0.447 -> loss=18.097 top1=0.447 alphas=[0.478, 0.027]
== runs/v1r_4s/alf_K3/eval
ens      all=59.55 (n=89) | bathroom=69.2(13) bedroom=41.7(24) kitchen=67.4(46) living_room=50.0(6)
ens1     all=61.63 (n=86) | bathroom=84.6(13) bedroom=58.3(24) kitchen=53.5(43) living_room=83.3(6)
```
