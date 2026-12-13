# rl2 실험 (ALFWorld): instruction별 feedback으로 RL boosting, variation 4개, kitchen baseline 재실행 — 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 순서만 짧게 모은 것은 `guideline.md`입니다. 실행 스크립트는 `scripts/run_rl2.sh`, 우리 방법은 `ver1/rl2.py`, baseline은 `baselines/run.py --warm_rollouts`입니다.

## 0. 무엇을, 왜 하나

첫 실험(`GUIDE_rl_room.md`)에서 우리 방법은 58/134, feedback 없는 π̄는 61/134였습니다. feedback이 정책을 거의 바꾸지 못했습니다. 이번에는 feedback을 만드는 절차를 바꾸고, 설정을 하나씩 바꾼 variation 4개를 서버마다 하나씩 돌립니다.

- **학습 데이터:** 방마다 train instruction 3개 × π̄로 푼 8번 시도 = 24개(`data/alf_rollouts_pibar_v2.json`). **모든 방법이 같은 24개를 씁니다.** 새 rollout은 하지 않습니다.
  - instruction은 8번 중 성공이 1번 이상인 것만 골랐습니다. 첫 실험과 달라진 것은 kitchen뿐입니다(clean knife 1/8, cool bowl 6/8, hot cup 3/8).
- **평가:** ALFWorld valid_unseen 134 task, task마다 1회, baseline과 같은 seed와 step 수(30). 어떤 방법도 prompt에 expert demonstration을 넣지 않습니다.
- **모델:** Qwen3-8B, bf16 (actor와 teacher가 같음).

### 우리 방법의 절차 (방마다, 2 round)

정책 π̄는 step마다 thought를 T = 0.7로 8개 뽑아, 각 thought 뒤의 action 확률을 평균한 분포입니다.

1. instruction을 차례로 봅니다. 8번의 결과가 모두 같은 instruction은 건너뜁니다.
2. teacher에게 그 instruction의 8번 시도 전체를 성공/실패와 함께 보여 줍니다. step마다 gradient의 부호로 [MORE]/[LESS]를 붙이고, 시도들이 갈라지는 state에는 SPLIT 줄을 붙입니다.
3. teacher가 후보 feedback 3개를 씁니다(같은 prompt, seed만 다름).
4. 후보마다 weak learner h를 그 instruction의 모든 step에서 계산하고, gradient와의 cosine이 가장 큰 후보를 고릅니다. 셋 다 0 이하면 feedback이 없습니다.
5. 고른 h를 방의 나머지 step에서도 계산하고, 방 전체의 J에서 line search로 α를 정합니다. α = 0이면 버립니다.
6. F ← F + αh. 다음 instruction은 갱신된 F에서 시작합니다.

### variation (서버마다 하나)

| variant | `main`과 다른 점 | 확인하려는 것 |
|---|---|---|
| `main` | 없음 | 정한 설정 |
| `t4` | feedback 쪽 thought를 4개로 (평가 때는 기본 정책도 4개) | 비용을 절반으로 줄여도 되는가 |
| `c1` | 후보 1개, 선택 없음 | 후보 3개와 cosine 선택의 효과 |
| `own` | α를 그 instruction의 J로 정함 | α를 방 전체로 정하는 것의 효과 |

### 평가 arm

| arm | 정책 |
|---|---|
| `main`, `t4`, `c1`, `own` | 그 variant의 π_F에서 action을 뽑음 |
| `main_prompt` | `main`의 feedback을 한 prompt에 모두 넣고 thought 1개로 행동 |
| `main_r1` | `main`의 1 round feedback만 사용 |
| `pibar1`, `pibar4` | feedback 없음, thought 1개 / 4개 (`main_prompt`와 `t4`의 대조군) |

- **test 결과로 variant를 고르지 않습니다.** 전부 돌리고 전부 보고합니다.
- 첫 실험의 `pibar`(61/134)와 `react`(53/134)는 rollout을 쓰지 않으므로 그대로 씁니다.
- **baseline은 kitchen만 다시 돌립니다**(rollout이 바뀜). 나머지 세 방은 첫 실험 결과를 그대로 씁니다(rollout과 `baselines/` 코드가 같음).

## 1. 서버 배정

| 서버 | vLLM | 맡는 것 |
|---|---|---|
| `s5090` | `alf2`: 8B :8004 :8006 | `main` boosting 4방 → `main`, `main_prompt` 평가 (`all`). `main_r1`은 따로 `late` 단계 |
| `a3090` | `alf4`: 8B :8004 :8006 :8012 :8014 | `own` boosting 4방 → `own` 평가, baseline `awm`, `ace` (kitchen) |
| `b3090` | `alf4` + embedding :8010(CPU) | `c1` boosting 4방 → `c1` 평가, baseline `jitrl`, `reasoningbank` (kitchen) |
| `r4090` | `alf2`: 8B :8004 :8006 | `t4` boosting 4방 → `t4` 평가, `pibar1`, `pibar4` |

- 서버끼리 주고받는 것이 없습니다. 다른 서버의 일을 대신 하지 않습니다.
- s5090은 kitchen의 `main` boosting을 먼저 혼자 돌립니다(학습 시간을 재기 위해, `PORTS_OVERRIDE=8004 scripts/run_rl2.sh s5090 solo`: GPU 한 장). 그 뒤 `all`로 네 방을 함께 돌립니다.
- s5090의 `main_r1`은 `all`에 들어 있지 않습니다. `all`과 LoRA 평가가 끝난 뒤 `scripts/run_rl2.sh s5090 late`로 돌립니다.
- LoRA 비교(`lora_grpo`)는 s5090에서만 따로 합니다. 이 문서의 범위가 아닙니다.

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

1. `git pull` 뒤 `git log --oneline -1`을 보고합니다. `git status --short`에 고친 추적 파일이 없어야 합니다.
2. `nvidia-smi`와 `ps -eo pid,etime,args | grep -E "vllm|run_|boost|baselines|rl2" | grep -v grep`으로 돌고 있는 것을 봅니다.
   - **다른 `scripts/run_*.sh` 작업이나 다른 폴더(`/workspace/boosting_exp` 등)의 실험이 GPU나 vLLM을 쓰고 있으면 시작하지 않고 사용자에게 묻습니다.** 그 실험이 쓰는 vLLM에는 요청을 보내지 않습니다.
3. `curl -s localhost:<port>/v1/models`로 :8000 :8002 :8004 :8006 :8012 :8014를 봅니다.
   - 표의 포트에 `qwen3-8b`가 떠 있으면 그대로 씁니다.
   - **32B(`qwen3-32b`)가 떠 있으면 8B를 올릴 GPU가 없습니다.** 그 서버를 쓰는 작업이 없는지 확인하고, **내려도 되는지 사용자에게 한 번 확인한 뒤** PID를 지정해 `kill -TERM <pid>`로 내립니다. `pkill -f`는 쓰지 않습니다.
4. `df -h /`를 보고합니다. 50 GB 미만이면 시작하지 않습니다.

## 3. 실행 순서

```bash
scripts/run_rl2.sh <server> serve    # 8B vLLM(이미 떠 있으면 건너뜀), b3090은 embedding 서버도
scripts/run_rl2.sh <server> check    # 마지막 줄: "check passed (<server>: ...)"
scripts/run_rl2.sh <server> smoke    # bathroom boosting 1 round, 그다음 job마다 1 task. 마지막 줄 "smoke passed"
setsid nohup scripts/run_rl2.sh <server> all > logs/rl2_<server>.out 2>&1 &
```

- `check`는 `data/alf_rollouts_pibar_v2.json`의 sha256을 스크립트에 적힌 값과 비교합니다. 다르면 멈춥니다.
- **`smoke`가 통과해야 `all`을 시작합니다.** `all`은 서버에서 한 번만 실행합니다.
  - smoke의 boosting은 본 실행과 같은 캐시(`runs/rl2/`)를 채우므로 다시 계산하지 않습니다. s5090에서는 GPU 한 장으로 29분 걸렸습니다.
  - **smoke가 끝나면 보고합니다:** smoke가 찍은 표의 bathroom 줄(후보 3개의 cosine, α, 걸린 시간).
- **재시작:** 끝난 task, 끝난 boosting, warm start는 건너뜁니다. 멈췄으면 같은 `all`을 다시 실행합니다. 멈출 때는 PID를 지정해 `kill -TERM`.
- **실행 중에는 스크립트와 코드를 고치지 않습니다.** bash는 스크립트를 읽어 가며 실행합니다. 틀려 보이면 보고만 합니다.
- **끝났는지는 `logs/rl2/<server>/progress.txt`의 `COMPLETE` / `NOT COMPLETE`로 판단합니다.** `pgrep -f`로 기다리지 않습니다.

## 4. 지켜보기와 보고

```bash
scripts/run_rl2.sh <server> status     # variant의 방별 α, arm별 끝난 task 수
tail -n 30 logs/rl2/<server>/progress.txt
scripts/run_rl2.sh <server> summary    # feedback 문장까지
```

- 보고는 한국어, 시각은 KST로 씁니다. 로그의 시각은 서버 시계입니다.
- **시작하고 1시간 뒤에 한 번 보고합니다:** 끝난 boosting의 방별 걸린 시간, 그 속도로 다시 계산한 예상 종료 시각.
- **boosting이 네 방 모두 끝나면 평가를 기다리지 않고 보고합니다:** `summary`가 내는 방별 표.
  - instruction마다: 후보의 cosine, 고른 후보, 방 전체의 α와 그 instruction만의 α, J의 변화, `null p`
  - `null p`는 성공/실패 label을 시도들 사이에서 섞었을 때도 그만큼 J가 오르는 비율입니다. 클수록 우연과 구별되지 않습니다.
  - 채택된 feedback 문장
- 중간 결과로 결론을 내리지 않습니다(쉬운 task가 먼저 끝납니다).

## 5. 예상 시간 (어림)

계산량의 단위는 "prompt 하나에 대해 thought 8개 생성 + 확률 계산 8번"입니다. 첫 실험에서 s5090은 초당 1.0~1.3단위였고, 이번 smoke에서는 5090 한 장으로 초당 0.47단위였습니다. 다른 서버의 속도는 재지 않았습니다.

| 서버 | 모든 instruction이 두 round 모두 feedback을 얻는 경우 | 절반만 채택되는 경우 |
|---|---|---|
| `s5090` | 8.7시간 (+ `main_r1` 2.4시간) | 약 5.5시간 |
| `a3090` | 7.0시간 | 약 4.5시간 |
| `b3090` | 5.7시간 | 약 3.5시간 |
| `r4090` | 5.3시간 | 약 3.5시간 |

kitchen baseline은 task를 차례로 푸는 흐름이라 3~4시간입니다.

## 6. 끝난 뒤

`COMPLETE`가 찍히면 다음을 합니다.

```bash
scripts/run_rl2.sh <server> summary
scripts/run_rl2.sh <server> export     # docs/results/rl2_<server>.json
```

- **`export`가 쓴 파일을 사용자에게 알리고 커밋할지 묻습니다.** 이 파일만 커밋합니다(`runs/`는 커밋하지 않음). `main`에 바로 커밋합니다.
- 커밋 메시지: `rl2: <server> ALFWorld results (<variant, arms, baselines>; run at <hash>)`. Claude 관련 trailer를 넣지 않습니다. `git push`는 사용자가 합니다.
- vLLM은 내리지 않고 둡니다.
- `NOT COMPLETE`면 `progress.txt`의 `FAILED` 줄과 그 로그의 마지막 30줄을 보고합니다. 코드를 고치지 않습니다.

**남은 일을 다른 서버로 넘길 때(사용자가 정함):** 넘기는 서버에서 `runs/rl2/handover/<arm>_<room>_<i>of<n>` 파일을 만들면 그 shard를 시작하지 않습니다. 이미 시작한 shard는 넘기지 않습니다.

## 7. 보류한 것

WebArena-Lite는 이번에 하지 않습니다. 있는 rollout(71개 instruction × 8번)은 ReAct로 뽑았고 action 확률을 저장하지 않았으며, 전체 궤적이 네 서버의 `runs/rollouts/webarena/`에 나뉘어 있습니다. 그 폴더를 지우지 않습니다.
