# ALFWorld rollout-only 실험 (rl_room): 같은 rollout으로 RL boosting과 baseline 5개 — 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 스크립트는 `scripts/run_rl_room.sh`, 우리 방법은 `ver1/rl_room.py`, baseline은 `baselines/run.py --warm_rollouts`입니다.

## 0. 무엇을, 왜 하나

- **설정:** 방(room)마다 instruction 3개(`data/alfworld_room_demos.json`의 `pool[:3]`)를 8번씩 푼 rollout 24개만 학습 데이터로 씁니다. 모든 방법이 **같은 24개**를 씁니다(`data/alf_rollouts_pibar.json`, 성공 여부는 환경의 reward). 어떤 방법도 prompt에 expert demonstration을 넣지 않습니다.
- **rollout 정책 π̄:** step마다 thought를 T = 0.7로 8번 뽑고, 각 thought 뒤의 action 확률(정확한 값)을 평균한 분포. action은 이 분포에서 뽑았고 그 분포를 저장했습니다. 새 rollout은 하지 않습니다.
- **우리 방법:** `specification_boosting_rl.md`(clip ε = 0.2, B = 2, round당 feedback 1개, line search, K = 5). advantage는 instruction별 8개 평균을 뺍니다. weak learner h는 thought 꼬리값 때문에 smoothing(1/9)을 넣었습니다.
- **평가:** ALFWorld valid_unseen 134 task, task마다 1회, baseline과 같은 seed와 step 수(30).

| arm / baseline | 학습 | 평가 시 행동 |
|---|---|---|
| `rl` (우리) | 24개로 방마다 boosting | π_K에서 action 샘플 (feedback마다 thought 8개) |
| `pibar` (우리 기준) | 없음 | π̄에서 action 샘플 |
| `react` | 없음 | ReAct T = 0.7 |
| `awm` | 성공한 rollout에서 workflow 유도 | ReAct + workflow, test에서 online 계속 |
| `ace` | rollout + 결과로 Reflector/Curator | ReAct + playbook, test에서 online 계속 |
| `reasoningbank` | rollout + 결과로 memory 추출 | ReAct + 검색한 memory, test에서 online 계속 |
| `jitrl` | rollout replay, step 점수는 JitRL judge | `--policy think`, test에서 online 계속 |

## 1. 서버 배정

| 서버 | vLLM | 맡는 것 |
|---|---|---|
| `s5090` | `alf2`: 8B :8004 :8006 | `rl` (boosting 4방 → 평가) |
| `r4090` | `alf2`: 8B :8004 :8006 | `pibar`, `react` |
| `a3090` | `alf4`: 8B :8004 :8006 :8012 :8014 | `awm`, `ace` |
| `b3090` | `alf4` + embedding :8010(CPU) | `jitrl`, `reasoningbank` |

다른 서버의 일을 대신 하지 않습니다. 모든 서버는 ALFWorld(Qwen3-8B, bf16)만 씁니다.

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

1. `git pull` 뒤 `git log --oneline -1`을 보고합니다. `git status --short`에 고친 추적 파일이 없어야 합니다.
2. `nvidia-smi`와 `ps -eo pid,etime,args | grep -E "vllm|run_|boost|baselines" | grep -v grep`으로 돌고 있는 것을 봅니다.
   - **`scripts/run_*.sh`의 다른 작업이나 다른 폴더(`/workspace/boosting_exp` 등)의 실험이 GPU나 vLLM을 쓰고 있으면 시작하지 않고 사용자에게 묻습니다.**
3. `curl -s localhost:<port>/v1/models`로 :8000 :8002 :8004 :8006 :8012 :8014를 봅니다.
   - 표의 포트에 `qwen3-8b`가 떠 있으면 그대로 씁니다.
   - **32B(`qwen3-32b`)가 떠 있으면 8B를 올릴 GPU가 없습니다.** 그 서버를 쓰는 작업이 없는지 확인하고, **내려도 되는지 사용자에게 한 번 확인한 뒤** PID를 지정해 `kill -TERM <pid>`로 내립니다. `pkill -f`는 쓰지 않습니다.
4. `df -h /`를 보고합니다. 50 GB 미만이면 시작하지 않습니다.

## 3. 실행 순서

```bash
scripts/run_rl_room.sh <server> serve    # 8B vLLM(이미 떠 있으면 건너뜀), b3090은 embedding 서버도
scripts/run_rl_room.sh <server> check    # 마지막 줄: "check passed (<server>: ...)"
scripts/run_rl_room.sh <server> smoke    # 이 서버 job마다 bathroom 1 task (runs/rl_room_smoke), 마지막 줄 "smoke passed"
setsid nohup scripts/run_rl_room.sh <server> all > logs/rl_room_<server>.out 2>&1 &
```

- `check`가 찍는 `data data/alf_rollouts_pibar.json sha256 ...` 값을 보고합니다(서버끼리 같아야 합니다).
- `smoke`가 통과해야 `all`을 시작합니다. `all`은 서버에서 한 번만 실행합니다.
- **재시작:** 끝난 task, 끝난 boosting, warm start(`warm_start.json`)는 건너뜁니다. 멈췄으면 같은 `all`을 다시 실행합니다. 멈출 때는 PID를 지정해 `kill -TERM`.
- **실행 중에는 스크립트와 코드를 고치지 않습니다.** 틀려 보이면 보고만 합니다.
- **끝났는지는 `logs/rl_room/<server>/progress.txt`의 `COMPLETE` / `NOT COMPLETE`로 판단합니다.** `pgrep -f`로 기다리지 않습니다.

## 4. 지켜보기와 보고

```bash
scripts/run_rl_room.sh <server> status
tail -n 30 logs/rl_room/<server>/progress.txt
scripts/run_rl_room.sh <server> summary
```

- 보고는 한국어, 시각은 KST로 씁니다.
- 중간 결과로 결론을 내리지 않습니다(쉬운 task가 먼저 끝납니다).
- s5090은 boosting이 끝나면 `python ver1/rl_room.py report`의 방별 α와 feedback을 먼저 보고합니다.

## 5. 예상 시간 (어림)

| 서버 | 예상 |
|---|---|
| s5090 | boosting 1~2시간 + `rl` 평가 3~4시간 |
| r4090 | `pibar` 2~3시간과 `react` 1시간이 함께 |
| a3090, b3090 | 방법 2개 × 4방이 함께 3~4시간 |

## 6. 끝난 뒤

`COMPLETE`가 찍히면 다음을 합니다.

```bash
scripts/run_rl_room.sh <server> summary
scripts/run_rl_room.sh <server> export     # docs/results/rl_room_<server>.json
```

- **`export`가 쓴 파일을 사용자에게 알리고 커밋할지 묻습니다.** 이 파일만 커밋합니다(`runs/`는 커밋하지 않음). `main`에 바로 커밋합니다.
- 커밋 메시지: `rl_room: <server> ALFWorld results (<arms/baselines>, 134 tasks each; run at <hash>)`. Claude 관련 trailer를 넣지 않습니다. `git push`는 사용자가 합니다.
- vLLM은 내리지 않고 둡니다.
