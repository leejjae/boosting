# rl2 실행 지침 (a3090, b3090, r4090, s5090)

각 서버의 Claude Code가 이 문서 하나만 읽고 rl2 실험을 시작해 끝까지 돌리기 위한 지침입니다. 절차의 배경과 세부는 `GUIDE_rl2.md`에 있습니다. 두 문서가 다르면 이 문서를 따르고, 다른 점을 사용자에게 알립니다.

- 기준 커밋: `3234932` 이후의 `main`
- 실험: ALFWorld valid_unseen 134 task, Qwen3-8B bf16, 학습 데이터는 `data/alf_rollouts_pibar_v2.json`(방마다 instruction 3개 × 8번 시도)
- 서버마다 우리 방법의 variant 하나를 boosting부터 평가까지 맡습니다. 서버끼리 주고받는 것은 없습니다.

## 1. 서버별로 맡은 것

| 서버 | vLLM (8B) | variant | 평가 arm | 그 밖에 |
|---|---|---|---|---|
| `s5090` | :8004 :8006 | `main` | `main`, `main_prompt`, 나중에 `main_r1` | LoRA 학습·평가(`lora_grpo1`, `lora_grpo8`) |
| `a3090` | :8004 :8006 :8012 :8014 | `own` | `own` | baseline `awm`, `ace` (kitchen) |
| `b3090` | :8004 :8006 :8012 :8014, embedding :8010 | `c1` | `c1` | baseline `jitrl`, `reasoningbank` (kitchen) |
| `r4090` | :8004 :8006 | `t4` | `t4` | 대조군 `pibar1`, `pibar4` |

자기 서버의 일만 합니다. 다른 서버의 일을 대신 하지 않습니다.

## 2. 순서

아래를 위에서부터 하나씩 합니다. 한 단계가 실패하면 다음으로 가지 않고 보고합니다.

### 2.1 점검 (아무것도 바꾸지 않음)

```bash
git pull && git log --oneline -1 && git status --short
nvidia-smi
ps -eo pid,etime,args | grep -E "vllm|run_|boost|baselines|rl2" | grep -v grep
for p in 8000 8002 8004 8006 8012 8014; do curl -s -m 5 localhost:$p/v1/models | head -c 200; echo " :$p"; done
df -h /
```

- 추적 파일이 고쳐져 있으면 시작하지 않고 보고합니다.
- **다른 실험(`/workspace/boosting_exp` 등)이나 다른 `scripts/run_*.sh`가 GPU나 vLLM을 쓰고 있으면 시작하지 않고 사용자에게 묻습니다.** 그 실험이 쓰는 vLLM에는 요청을 보내지 않습니다.
- **32B(`qwen3-32b`) 서버가 떠 있으면** 8B를 올릴 GPU가 없습니다. 쓰는 작업이 없는지 확인하고, **내려도 되는지 사용자에게 한 번 확인한 뒤** PID를 지정해 `kill -TERM <pid>`로 내립니다.
- 디스크가 50 GB 미만이면 시작하지 않습니다.

### 2.2 서버 올리기, 점검, smoke

```bash
scripts/run_rl2.sh <server> serve
scripts/run_rl2.sh <server> check     # 마지막 줄 "check passed (<server>: ...)"
scripts/run_rl2.sh <server> smoke     # 마지막 줄 "smoke passed"
```

- smoke는 bathroom boosting 1 round, 그다음 맡은 job마다 1 task입니다. s5090에서는 GPU 한 장으로 29분 걸렸습니다. boosting 결과는 본 실행이 다시 계산하지 않습니다.
- smoke는 background로 실행하고 끝났다는 알림을 기다립니다. `sleep`을 이어 붙이거나 `pgrep -f`로 기다리지 않습니다.
- **smoke가 끝나면 보고합니다:** smoke가 찍은 표의 bathroom 줄(후보의 cosine, α, `null p`, 걸린 시간)과 arm별 1 task 결과.

### 2.3 본 실행

```bash
setsid nohup scripts/run_rl2.sh <server> all > logs/rl2_<server>.out 2>&1 &
```

- **smoke가 통과한 뒤에만, 서버에서 한 번만** 실행합니다.
- 끝났는지는 `logs/rl2/<server>/progress.txt`의 `COMPLETE <server> rl2` / `NOT COMPLETE <server> rl2`로 판단합니다.
- 멈췄으면 같은 명령을 다시 실행합니다. 끝난 task와 끝난 boosting은 건너뜁니다.

### 2.4 끝난 뒤

```bash
scripts/run_rl2.sh <server> summary
scripts/run_rl2.sh <server> export     # docs/results/rl2_<server>.json
```

- `export`가 쓴 파일을 사용자에게 알리고 커밋할지 묻습니다. 그 파일만 커밋합니다.
- 커밋 메시지: `rl2: <server> ALFWorld results (<variant, arms, baselines>; run at <hash>)`. Claude 관련 trailer를 넣지 않습니다. `git push`는 사용자가 합니다.
- vLLM은 내리지 않고 둡니다.
- `NOT COMPLETE`면 `progress.txt`의 `FAILED` 줄과 그 로그의 마지막 30줄을 보고합니다.

## 3. 보고

보고는 한국어로, 시각은 KST로 씁니다(로그의 시각은 서버 시계).

| 언제 | 무엇을 |
|---|---|
| smoke 직후 | bathroom 줄, 1 task 결과 |
| 본 실행 1시간 뒤 | 끝난 boosting의 방별 걸린 시간, 그 속도로 다시 계산한 예상 종료 시각 |
| boosting이 네 방 모두 끝났을 때 (평가를 기다리지 않음) | `summary`의 방별 표: instruction마다 후보의 cosine, 고른 후보, 방 전체의 α와 그 instruction만의 α, J의 변화, `null p`, 채택된 feedback 문장 |
| 끝났을 때 | arm별·방별 성공 수, baseline의 kitchen 성공 수, 전체 걸린 시간 |

- `null p`는 성공/실패 label을 시도들 사이에서 섞어도 그만큼 J가 오르는 비율입니다. 클수록 우연과 구별되지 않습니다.
- 중간 결과로 결론을 내리지 않습니다. 쉬운 task가 먼저 끝납니다.
- **test 결과로 variant를 고르지 않습니다.** 맡은 것을 전부 돌리고 전부 보고합니다.

상태를 볼 때:

```bash
scripts/run_rl2.sh <server> status
tail -n 30 logs/rl2/<server>/progress.txt
```

## 4. 하지 않는 것

- **실행 중에는 스크립트와 코드를 고치지 않습니다.** bash는 스크립트를 읽어 가며 실행합니다. 틀려 보이면 보고만 합니다.
- `pkill -f`를 쓰지 않습니다. 멈출 때는 PID를 지정해 `kill -TERM`.
- 결과가 나빠 보여도 설정(후보 수, round 수, thought 수, α 범위)을 바꾸지 않습니다. benchmark에 맞춘 수정을 넣지 않습니다.
- `runs/`와 `runs/rollouts/webarena/`를 지우지 않습니다. `runs/`는 커밋하지 않습니다.
- 사용자의 이름, 이메일, 프로젝트 이름을 외부 서비스로 보내지 않습니다.

## 5. s5090만 해당

s5090은 학습 시간을 LoRA와 비교하려고 순서가 다릅니다. GPU 0은 우리 방법, GPU 1은 LoRA가 먼저 씁니다.

| 순서 | 명령 | 내용 |
|---|---|---|
| 1 | `scripts/run_lora.sh serve0`, `scripts/run_lora.sh train` | GPU 0에 8B :8004, GPU 1에서 방마다 LoRA adapter 학습 |
| 2 | `PORTS_OVERRIDE=8004 scripts/run_rl2.sh s5090 smoke` | smoke |
| 3 | `PORTS_OVERRIDE=8004 scripts/run_rl2.sh s5090 solo` | kitchen `main` boosting을 GPU 한 장에서 혼자 돌려 시간을 잼 |
| 4 | `scripts/run_lora.sh serve1 smoke eval` | 학습이 끝난 뒤 GPU 1에 adapter를 올린 8B :8006, LoRA 평가 |
| 5 | `scripts/run_rl2.sh s5090 all` | 3이 끝난 뒤 네 방 boosting과 `main`, `main_prompt` 평가 |
| 6 | `scripts/run_rl2.sh s5090 late` | 5와 LoRA 평가가 끝난 뒤 `main_r1` |

s5090에서 잰 값 (2026-12-13):

| 항목 | 값 |
|---|---|
| bathroom `main` boosting 1 round (후보 3개 × 240칸) | 1,544초, GPU 한 장에서 초당 0.47칸 |
| 그 feedback의 cosine, α, `null p` | 0.011, 0.055, 0.25 |
| LoRA 학습 (GPU 한 장, 4 epoch) | kitchen 819초, living_room 421초, bedroom 572초 |

"칸"은 한 state에서 prompt 하나에 대해 thought 8개를 만들고 action 확률을 8번 계산하는 일입니다.
