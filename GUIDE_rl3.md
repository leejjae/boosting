# rl3 (ALFWorld): rollout을 3번 반복하는 RL boosting — 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 스크립트는 `scripts/run_rl3.sh`(a3090, b3090, r4090)와 `scripts/run_lora3.sh`(s5090)이고, 구현은 `ver1/rl3.py`, `baselines/run.py`(`--train_rollouts --train_rounds`), `ver1/lora_rl.py`(`--rollouts --init_adapter --tag`)입니다. 여기 없는 규칙(실패했을 때, 하지 않는 것)은 `GUIDE_rl2.md`를 그대로 따릅니다.

## 0. 무엇을 하나
- **actor:** rl2와 같습니다. 우리 방법은 thought 8개 평균(π̄), baseline은 ReAct actor(thought 1개, JitRL은 `--policy think`), LoRA는 thought 1개를 쓰고 thought와 action token을 학습합니다. prompt에 demonstration은 없습니다.
- **훈련 instruction:** `data/alf_rollouts_pibar_v2.json`의 12개(방마다 3개), 매번 같은 것, instruction마다 8번 시도.
- **rollout 3번:** 1번째는 rl2의 저장된 π̄ rollout(같은 파일)이고 모든 방법이 공유합니다. 2, 3번째는 각 방법이 자기 현재 정책으로 뽑습니다. 마지막에 한 번 더 뽑아 훈련 성공 수만 셉니다.
- **우리 방법:** round마다 그 round의 rollout에서 instruction당 문장 최대 1개(후보 3개, cosine 선택, 방 전체 J의 line search, **clip 0.5**). 정책은 $F = \log\bar\pi + \sum_k \alpha_k h_k$로 rl2와 같습니다.
- **LoRA:** round 1 adapter는 rl2의 `lora_grpo` adapter(같은 batch, 같은 설정)를 그대로 쓰고, round 2, 3은 자기 rollout으로 이어서 학습합니다(clip 0.2).
- **test:** valid_unseen 134 task 1회, seed는 rl2와 같습니다. 문장 없는 대조군은 rl2의 `pibar1`, `pibar4`, rl_room의 `pibar`(8)를 그대로 씁니다.

## 1. 이 서버가 맡는 것
| 서버 | vLLM | 맡는 것 |
|---|---|---|
| `a3090` | `alf4`: 8B :8004 :8006 :8012 :8014 | 우리 kitchen (학습 + arm `rl3`, `rl3_prompt`), JitRL 4방 |
| `b3090` | `alf4` + embedding :8010 | 우리 living_room, bedroom, ReasoningBank 4방 |
| `r4090` | `alf2`: 8B :8004 :8006 | 우리 bathroom, AWM·ACE 4방 |
| `s5090` | 8B 두 대를 내리고 LoRA 전용 | LoRA 4방(`scripts/run_lora3.sh all`), arm `lora_grpo1`, `lora_grpo8` |

## 2. 시작 전 점검 (아무것도 바꾸지 않음)
`GUIDE_rl2.md` 2절과 같습니다: `git pull` 뒤 `git log --oneline -1`, `git status --short`에 고친 파일 없음, 다른 `scripts/run_*.sh` 작업이 돌고 있으면 시작하지 않고 묻기, 다른 폴더의 실험이 쓰는 vLLM에는 요청을 보내지 않기, `df -h /` 보고.

## 3. 실행 순서 (a3090, b3090, r4090)
```bash
scripts/run_rl3.sh <server> serve
scripts/run_rl3.sh <server> check     # 마지막 줄이 "check passed (...)"
scripts/run_rl3.sh <server> smoke     # runs/rl3_smoke; 마지막 줄이 "smoke passed"
setsid nohup scripts/run_rl3.sh <server> all > logs/<server>_rl3.out 2>&1 &
```
- 진행: `logs/rl3/<server>/progress.txt`, `scripts/run_rl3.sh <server> status`.
- 끝나면 `scripts/run_rl3.sh <server> summary`와 `export`(`docs/results/rl3_<server>.json`)를 하고 결과를 보고합니다. 커밋은 사용자에게 물은 뒤에만 합니다.

## 4. s5090 (LoRA)
1. 이 서버의 8B 두 대를 **PID를 지정해** `kill -TERM <pid>`로 내립니다(`pkill -f` 금지). GPU 두 장이 비었는지 `nvidia-smi`로 확인합니다.
2. `setsid nohup scripts/run_lora3.sh all > logs/s5090_lora3.out 2>&1 &` — GPU 0은 kitchen → living_room, GPU 1은 bedroom → bathroom. round마다 학습 → 합치기 → 띄우기 → 다음 rollout(thought 1개), 마지막 round 뒤에 test. round 1은 `runs/rl2/lora/grpo/<room>`(adapter와 합친 모델)을 연결해 씁니다. 이 폴더가 없으면 멈추고 보고합니다.
3. 진행 `scripts/run_lora3.sh status`, 끝나면 `scripts/run_lora3.sh export`.

## 5. 보고
- round별 훈련 성공 수(우리, LoRA, baseline), test 134 표(방별·task type별, 대조군 `pibar`와 짝 비교), 학습 시간(GPU-시간, LLM 호출 수).
- 참고: thought 없는 actor는 s5090에서 대조군 9/134였고, 첫 rollout에서 성패가 섞인 instruction이 12개 중 2개뿐이어서 쓰지 않았습니다(`runs/rl3_thoughtfree`, 2026-12-14).
