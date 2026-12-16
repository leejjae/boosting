# boosting 저장소 진입 문서 (2026-12-16 기준)

이 저장소에서 일을 시작할 때 이 문서를 먼저 읽습니다. 사람과 각 서버의 Claude Code가 함께 씁니다.

- 지금 살아 있는 실험 줄기는 셋입니다.
  - **Setting 1 b2lr**: expert demonstration 3개로 하는 gradient boosting.
  - **LoRA SFT baseline**: b2lr와 같은 데이터로 학습한 LoRA.
  - **Setting 2 rl3**: rollout과 성공 여부만으로 하는 boosting RL.
- 끝난 실험(ver1 K=3, ver2, b2, b2fix, b2score, b2ts, b2tsh, b2cf, rl2, rl_room, rollouts)의 코드와 runbook은 지웠습니다.
  - 결과(`docs/results/`, `data/*_boost/`)는 남겨 두었습니다.
  - 지운 파일은 git 기록에 있습니다(`git show 3f3ccbf:<경로>`).
- 코드 docstring의 `spec_ver1 3.2` 같은 참조는 지운 `spec_ver1.md`, `spec_boosting2.md`의 절 번호입니다. 위 명령으로 볼 수 있습니다.

## 1. 방법: Setting 1 b2lr (`ver1/boost2.py`)

방(ALFWorld) 또는 사이트(WebArena)마다 따로 돕니다. 정책 π_θ는 ReAct 형태입니다. thought를 하나 쓰고, 그 뒤 action 확률을 정확히 읽습니다(`boost/think.py`).

**앙상블**
- 정책: log π = log π_θ(· | s, D) + Σ_j α_j h_j
- h_j = log π_θ(· | s, D, f_j) − log π_θ(· | s, D). f_j는 feedback 문장입니다.
- Σ α_j ≤ 1입니다.
- D는 그룹 풀의 앞 3개 demonstration이고, 모든 prompt에 들어갑니다.
- 학습 step의 loss는 expert action의 −log π입니다.
  - 학습 때의 분포는 T = 0.7로 뽑은 thought 8개의 평균입니다(add-one smoothing). 한 thought 뒤에는 확률이 한 action에 몰리기 때문입니다.
  - 평가하는 정책은 T = 0 thought 하나입니다.

**round k (최대 10)**
1. 아직 읽지 않은 step 중 loss가 가장 큰 step 2개를 고릅니다(B_k). 한 step은 채택 여부와 상관없이 한 번만 읽습니다.
2. writer가 B_k를 보고 후보 feedback 3개를 씁니다. 형식은 `Situation / Action / Evidence` 3줄입니다.
   - writer는 각 step의 상황, expert action, 그 action에 돌아온 반응, 모델이 틀리게 고른 action을 봅니다.
3. 후보마다 계수 두 개를 line search로 구합니다.
   - α_all: 모든 학습 step에서 구한 계수
   - α_unseen: U(B_k의 step이 하나도 없는 demonstration의 step)에서만 구한 계수
   - α = ν · min(α_all, α_unseen), ν = 0.9, 상한 1 − Σα
4. α > 0이고, L_U가 U의 step당 1e-3 이상 줄어든 후보만 채택 후보가 됩니다.
   - 채택 후보 중 학습 loss를 가장 많이 줄인 것을 채택합니다.
5. 다음 중 하나가 되면 멈춥니다.
   - 읽을 step이 없음
   - Σα가 1에 닿음(1e-3 이내)
   - 10 round

**WebArena의 action 후보 집합**
- stage 0에서 정한 집합을 run 내내 고정합니다.
- 집합은 π_θ의 action과 thought 뒤 sample 5개로 만들고, 각 feedback prompt의 action을 더합니다.

## 2. 현재 구성과 결과

### 2.1 b2lr 구성 (`scripts/run_b2lr.sh`, runbook `GUIDE_b2lr.md`)

| 구성 | writer가 보는 것 | `ver1/boost2.py` 인자 |
|---|---|---|
| `lr09` | 고른 step 2개(상황 4 step, 반응 600자) | `--writer_context steps` (기본) |
| `lr09_traj` | 그 step이 든 demonstration의 전체 궤적 + `>>> MARKED STEP` 표시(반응 200자) + 고른 step 2개 | `--writer_context trajectory` |

- 공통 인자는 `--n_demos 3 --B 2 --candidates 3 --thought_samples 8 --learning_rate 0.9 --min_gain 1e-3`이고, 모두 기본값입니다.
- 모델은 ALFWorld Qwen3-8B, WebArena Qwen3-32B-AWQ이고, 둘 다 bf16 vLLM입니다. 각 서버가 맡는 일은 `GUIDE_b2lr.md` 2절에 있습니다.

**결과 (task 1회, 성공률 %)**

| | ALFWorld (134) | WebArena-Lite (129) |
|---|---|---|
| fewshot (feedback 없음) | 56.0 | 26.4 |
| lr09 | **64.9** | 27.9 |
| lr09_traj | 56.7 | **34.1** |
| LoRA SFT | 88.8 | – |

비교한 baseline(같은 8B/32B, 같은 D):

| | ALFWorld | WebArena-Lite |
|---|---|---|
| ReAct | 53.7 | 27.9 |
| ACE | 59.0 | 27.9 |
| AWM | 59.7 | 27.1 |
| ReasoningBank | 54.5 | 24.0 |
| JitRL | 57.5 | 25.6 |

**학습 시간**
- b2lr ALFWorld: 두 구성을 함께 돌려 7.2시간
- b2lr WebArena: 서버별로 돌려 4.4시간
- LoRA SFT 학습: 37분(병합 1분)

### 2.2 LoRA SFT baseline (`scripts/run_lora_sft.sh`, `ver1/lora_sft.py`)

- ALFWorld만 합니다. 방마다 adapter 하나를 둡니다.
- 학습 데이터:
  - b2lr와 같은 demonstration 3개, 같은 prompt를 씁니다.
  - 각 step의 thought는 b2lr 캐시(`runs/b2lr/alf/boost/lr09/cache.sqlite`)에 있는 π_θ 자신의 sample 8개입니다.
  - 정답 action은 expert action입니다.
- adapter를 bf16 base에 병합해 vLLM으로 띄웁니다. 평가는 `ver1/evaluate.py --arm fewshot`으로 하며, 정책은 b2lr의 fewshot과 같습니다.
- 결과: `docs/results/lora_sft_alf_s5090.json` (119/134)

### 2.3 Setting 2 rl3 (`scripts/run_rl3.sh`, `scripts/run_lora3.sh`, runbook `GUIDE_rl3.md`)

- 방법의 정의는 `specification_boosting_rl.md`에, 진행 기록은 `history_setting2.md`에 있습니다.
- 실험 설정:
  - 같은 훈련 instruction 12개(`data/alf_rollouts_pibar_v2.json`)에서 rollout을 3번 반복합니다.
  - round마다 instruction당 feedback을 최대 1개 채택합니다(clip 0.5).
- 결과: π̄ 61 → 66. 같은 조건의 ReasoningBank 72, AWM 71, LoRA(`lora_grpo`) 60~62.
- 구현은 `ver1/rl3.py`입니다. 이 파일이 `ver1/rl2.py`와 `ver1/rl_room.py`를 import하므로 둘 다 남겨 두었습니다.

## 3. 실행 명령

**GPU 없이 하는 확인.** 코드를 고친 뒤에는 반드시 돌립니다.

```bash
for t in tests/test_*.py; do CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python $t || echo "FAIL $t"; done
CUDA_VISIBLE_DEVICES= /workspace/venvs/jitrl/bin/python tests/smoke_b2lr_offline.py alfworld /tmp/smoke_alf
CUDA_VISIBLE_DEVICES= /workspace/venvs/webarena/bin/python tests/smoke_b2lr_offline.py webarena /tmp/smoke_web
```

**b2lr** (`STAGE=alf|web`, 서버별 기본값은 스크립트 머리말에 있습니다)

```bash
scripts/run_b2lr.sh <server> smoke_offline   # 단위 테스트, 스크립트 문법, fake LLM으로 두 구성
scripts/run_b2lr.sh <server> serve           # vLLM이 없으면 띄움
scripts/run_b2lr.sh <server> check           # 마지막 줄이 "check passed (...)"
scripts/run_b2lr.sh <server> smoke           # boosting 1 round + fewshot task 1개
setsid nohup scripts/run_b2lr.sh <server> all > logs/<server>_b2lr.out 2>&1 &
scripts/run_b2lr.sh <server> status | summary | export
```

**LoRA SFT** (s5090, 8B 서버를 내린 뒤)

```bash
scripts/run_lora_sft.sh samples train merge eval export
scripts/run_lora_sft.sh serve    # 끝난 뒤 base 8B를 다시 :8004 :8006에
```

**rl3**: `GUIDE_rl3.md` 3절(a3090, b3090, r4090)과 4절(s5090)을 따릅니다.

**결과 보기**

```bash
python analysis/b2_report.py runs/b2lr                 # boosting, held-out, 성공률
python analysis/success.py runs/b2lr/alf/eval/lr09     # arm별, 그룹별 성공률
```

## 4. 서버 공통 규칙

서버는 `s5090`(RTX 5090 ×2), `a3090`, `b3090`, `r4090`입니다. 모든 runbook(`GUIDE_b2lr.md`, `GUIDE_rl3.md`)은 이 절을 따릅니다.

### 4.1 시작 전 점검 (아무것도 바꾸지 않음)

하나라도 어긋나면 멈추고 사용자에게 묻습니다.

```bash
git pull && git log --oneline -1 && git status --short
nvidia-smi
ps -eo pid,etime,args | grep -E "vllm|run_|boost|baselines|rl3|lora" | grep -v grep
for p in 8000 8002 8004 8006 8010 8012 8014; do curl -s -m 5 localhost:$p/v1/models | head -c 200; echo " :$p"; done
df -h /
```

- `git status --short`에 고친 추적 파일이 있으면 시작하지 않습니다.
- 다른 `scripts/run_*.sh` 작업이 돌고 있으면 시작하지 않고, 기다릴지 묻습니다.
- **다른 폴더(`/workspace/boosting_exp` 등)의 실험이 쓰는 vLLM에는 어떤 요청도 보내지 않습니다.** log-prob 채점은 특히 안 됩니다. 우리 서버 포트는 runbook 표에 있는 것뿐입니다.
- 필요한 모델이 이미 떠 있으면 그대로 씁니다.
- 다른 모델이 GPU를 차지하고 있으면, 쓰는 작업이 없는지 확인하고 사용자에게 한 번 확인받은 뒤 **PID를 지정해** `kill -TERM <pid>`로 내립니다. `pkill -f`는 쓰지 않습니다.
- 다음 환경이 있어야 합니다. 없으면 설치하지 말고 보고합니다.
  - `/workspace/venvs/{jitrl,webarena,vllm,lora}`
  - `third_party/jitrl`
  - 복원 연결 파일 `third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json`
- 디스크가 50 GB 미만이면 시작하지 않습니다.
  - WebArena 복원은 호스트에 backup container(5~12 GB)를 남길 수 있습니다. `ver1/rollouts.py restore`는 남기지 않습니다.
  - 그래도 복원 전후의 `df`를 봅니다.

### 4.2 실행 중

- `all`은 서버에서 한 번에 하나만 실행합니다. 멈췄으면 같은 명령을 다시 실행합니다. 끝난 것은 건너뜁니다.
- **실행 중에는 그 스크립트와 그것이 부르는 코드를 고치지 않습니다.** `git pull`과 브랜치 변경도 하지 않습니다.
- 끝났는지는 `logs/<실험>/<server>/progress.txt`의 `COMPLETE` 또는 `NOT COMPLETE`로 판단합니다. `pgrep -f`로 기다리지 않습니다.
- 사용자에게 보고하는 시각은 KST로 바꿉니다. 로그는 UTC입니다.

### 4.3 실패했을 때

- job 하나가 실패하면 그 job만 멈춥니다. `progress.txt`의 `FAILED` 줄이 가리키는 로그를 읽고 원인을 보고합니다.
- boosting이 실패하면 그 구성이나 사이트의 평가는 시작하지 않습니다.
- WebArena에서 Playwright가 죽거나 멈추면, 멈춘 프로세스를 PID로 내리고 같은 `all`을 다시 실행합니다.
- 복원이 "No space left on device"로 실패하면 멈추고 보고합니다.
- 코드를 고쳐야 할 것 같으면 고치지 않고 보고합니다. 네 서버가 같은 commit으로 돌아야 결과를 합칠 수 있습니다.
- 결과 파일(`runs/`)은 지우지 않습니다. 다시 돌려야 할 때도 지우기 전에 묻습니다.

### 4.4 하지 않는 것

- runbook 표에 없는 구성을 돌리지 않습니다. `--limit` 같은 축소 옵션은 `smoke` 밖에서 쓰지 않습니다.
- 다른 사용자의 container와 다른 실험의 프로세스와 결과를 건드리지 않습니다.
- 방법에 벤치마크 전용 규칙이나 actor 형태의 요령을 넣지 않습니다. 기여는 일반적인 boosting 절차여야 합니다.

### 4.5 끝난 뒤

- `summary`와 `export`를 하고 결과를 보고합니다.
- 커밋은 사용자가 시킬 때만 합니다.
  - 커밋 대상은 `export`가 쓴 `data/<tag>_boost/`와 `docs/results/<tag>_<server>.json`뿐입니다. `runs/`는 커밋하지 않습니다.
  - Co-Authored-By Claude trailer는 넣지 않습니다.
- `git push`는 사용자가 합니다.

## 5. 결과가 있는 곳

| 무엇 | 위치 |
|---|---|
| 실행 출력(커밋 안 함) | `runs/<실험>/`, 로그 `logs/<실험>/<server>/` |
| b2lr boosting 그룹 파일 | `data/b2lr_boost/{alf,web}/<구성>/<그룹>.json` |
| 서버별 요약(task별 성공, held-out) | `docs/results/b2lr_<server>.json`, `lora_sft_alf_s5090.json`, `rl3_<server>.json`, `rl3_lora_s5090.json` |
| 끝난 실험의 결과 | `docs/results/{b2,b2fix,b2score,b2ts,b2tsh,b2cf,rl2,rl_room,v1x,v1_4s,v1r_4s}_*`, `data/{b2,b2fix,b2score,b2ts,b2tsh,b2cf,v1r,v1x}_boost/` |
| 그림 | `docs/figures/` (b2lr round별 loss와 α: `docs/figures/b2lr_rounds/`) |
| 데이터 | `data/alfworld_room_demos.json`, `data/webarena_demos.json`(D와 held-out), `data/alfworld_valid_unseen_134.json`, `data/webarena_lite_129.json`(평가), `data/alf_rollouts_pibar*.json`(Setting 2) |

## 6. 코드 지도

| 경로 | 역할 |
|---|---|
| `boost/core.py` | 앙상블, loss, line search (LLM을 부르지 않는 계산) |
| `boost/think.py` | ReAct 형태 정책 `ThinkPolicy`(T = 0 thought 하나), `SampledThinkPolicy`(thought 8개 평균) |
| `boost/writer.py` | b2lr writer prompt(3줄 형식, 궤적 문맥), 후보 sampling |
| `boost/envs/{alfworld,webarena}.py` | 환경별 prompt, 상태, action 후보, 복원 |
| `boost/models.py`, `boost/llm.py`, `boost/store.py` | 정책 생성, vLLM client, 캐시와 원자적 저장 |
| `ver1/boost2.py` | b2lr boosting |
| `ver1/stage1.py` | held-out demonstration에서 expert action의 log-prob(fewshot vs ens) |
| `ver1/evaluate.py` | 평가 arm `fewshot`, `ens` |
| `ver1/v1common.py` | 공통 데이터와 학습 position 구성 |
| `ver1/lora_sft.py` | LoRA SFT baseline |
| `ver1/rl3.py` (+ `rl2.py`, `rl_room.py`), `ver1/lora_rl.py` | Setting 2와 그 LoRA 비교 |
| `ver1/rollouts.py` | WebArena 사이트 복원(`restore`) |
| `ver1/gen_demos_alfworld_room.py`, `ver1/import_demos_webarena.py` | demonstration 데이터를 만든 코드(출처로 둠) |
| `baselines/` | ReAct, ACE, AWM, ReasoningBank, JitRL (`docs/BASELINES.md`) |
| `analysis/b2_report.py`, `b2_export.py`, `success.py` | 보고, export, 성공률 표 |
| `scripts/serve_vllm.sh` | vLLM 프로필(`alf2`, `alf4`, `wa_pairs`, `wa_tp`, `wa2`) |

## 7. 문서 목록

| 문서 | 내용 | git |
|---|---|---|
| `guideline.md` | 이 문서: 진입점, 공통 규칙 | 추적 |
| `GUIDE_b2lr.md` | b2lr 서버별 runbook | 추적 |
| `GUIDE_rl3.md` | rl3 서버별 runbook | 추적 |
| `GUIDE_DEMOS.md` | D, held-out, 평가 세트를 정한 규칙 | 추적 |
| `docs/BASELINES.md` | baseline 구현과 실행 | 추적 |
| `boosting1_2.md` | boosting1에서 boosting2까지 바꾼 것과 이유(Setting 1) | 미추적 |
| `history_setting1.md`, `history_setting2.md` | Setting 1, 2의 실험 기록 | 미추적 |
| `specification_boosting_rl.md`, `problem_boosting_rl.md` | Setting 2의 방법 정의와 문제 정리 | 미추적 |
