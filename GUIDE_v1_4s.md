# ver1 K=3 + K-shot baselines 실행 가이드 (서버 4대)

ver1(K = 3)과 baseline 다섯 개(ReAct K-shot, AWM, JitRL, ACE online, ReasoningBank)를 네 서버에서 처음부터 돌리는 순서입니다.
모든 명령은 저장소 루트에서 실행하고, 실제 작업은 `scripts/run_v1_4s.sh <server> <phase>`가 합니다.
baseline 구현은 [docs/BASELINES.md](docs/BASELINES.md)에 정리했습니다.

## 0. 조건 (2026-12-07 결정)

- **모델:**
  - WebArena-Lite는 Qwen3-32B-AWQ(bf16)입니다.
  - ALFWorld는 **Qwen3-8B(bf16)**입니다. `qwen3-8b`라는 이름으로 :8004/:8006에 띄우고, revision을 `b968826d…`로 고정합니다.
  - 그래서 ALFWorld 결과는 예전 32B 결과와 다른 조건입니다.
- **시도 횟수:** test task마다 **1회**만 풉니다. ver1 arm과 baseline 모두 같습니다.
- **baseline:** prompt에 ver1 `fewshot`과 같은 D(K=3)를 넣습니다.
  - AWM, JitRL, ACE, ReasoningBank는 첫 test task 전에 **D로 메모리를 채우고**(warm start, spec 6.3 "모든 방법에 같은 demonstration"), 그 메모리가 group 안에서 task에서 다음 task로 이어집니다. ReAct는 D를 few-shot prompt로만 받습니다.
  - Reflexion·EvoTest는 trial 1회 조건에서 의미가 없어 기본 목록에서 뺐습니다(`BASELINES`로 다시 넣을 수 있음).
  - JitRL의 judge는 actor와 같은 모델입니다.
- **결과 폴더:** `runs/v1_4s/`, 로그는 `logs/v1_4s/<server>/`입니다. 예전 `runs/v1`, `run_v1_K3.sh`와 섞이지 않습니다.

## 1. 서버 분담 (2026-12-08)

| server | GPU / vLLM (`serve`) | 세트 | ver1 (boosting, stage 1, arm 8개) | baseline | ALFWorld (8B) |
|---|---|---|---|---|---|
| `s5090` | 5090 × 2, `wa2`: 32B :8000, :8002 | a b c | shopping, reddit | shopping: jitrl, ace, react / reddit: 5개 전부 | 없음 |
| `a3090` | 3090 × 4, `wa_pairs`: 32B tp2 :8000(GPU0,1), :8002(GPU2,3) | a b | shopping_admin | gitlab: 5개 전부 / shopping: awm | 없음 |
| `b3090` | 3090 × 4, `wa_pairs` | a b | gitlab | shopping_admin: 5개 전부 / shopping: reasoningbank | 없음 |
| `r4090` | 4090 × 2. 1단계 `alf2`: 8B :8004, :8006. 2단계 `wa_tp`: 32B tp2 :8000 | a b (2단계만) | (ALFWorld) 방 4개 전부 | (ALFWorld) 방 4개 전부. 2단계: 다른 서버가 넘긴 WebArena baseline | kitchen 77, bedroom 27, bathroom 19, living_room 11 |

- **group:** [GUIDE_DEMOS.md](GUIDE_DEMOS.md)를 따릅니다. ALFWorld는 방 종류 4개(`data/alfworld_room_demos.json`, D = `pool[:3]`, 검증 = `pool[3:13]`), WebArena는 site 4개(`data/webarena_demos.json`)입니다.
- **GUIDE_DEMOS.md와 다른 점(2026-12-07 결정):** ALFWorld 모델은 Qwen3-8B이고, 반복은 task당 1회(seed = `seed + index*101 + 1`, 가이드의 t = 1)입니다. 데이터 파일은 체크섬이 바뀌지 않도록 고치지 않았습니다.

### 왜 이렇게 나눴나

예전 실행 기록에서 잰 task당 시간(32B, 세트마다 32B 서버 하나)을 기준으로 삼았습니다.

| WebArena 방법 | shopping | shopping_admin | gitlab | reddit | ReAct 대비 |
|---|---|---|---|---|---|
| ReAct | 2.6분 | 3.1분 | 3.5분 | 2.6분 | 1 |
| AWM | 3.9분 | 4.5분 | 4.9분 | 4.5분 | 약 1.5 |
| JitRL (judge = actor 모델) | 13.3분 | 16.5분 | 15.0분 | 15.4분 | **약 5** |
| ver1 arm (ver2 `none`/`ens`로 잰 값) | | 2.5분 | | | 약 1 |

- **r4090이 ALFWorld를 전부 맡습니다.** r4090의 GPU 2장에는 8B 두 개 또는 32B tp2 하나만 올라가서, ALFWorld와 WebArena를 동시에 돌릴 수 없습니다. ALFWorld를 r4090에 몰면 3090 두 대는 GPU 4장을 모두 32B에 씁니다(세트마다 tp2 서버 하나). 위 시간은 모두 이 구성에서 잰 값입니다. 3090에서 8B와 32B를 같이 띄우면 세트 2개가 32B 서버 하나를 나눠 써서 더 느려집니다.
- **r4090은 ALFWorld가 끝난 뒤 WebArena를 돕습니다(2단계, 아래).** r4090에도 컨테이너 세트 a, b가 있습니다. ALFWorld는 4–7h, WebArena는 10–13h로 예상하므로 남는 시간이 생깁니다.
- **ver1은 site마다 한 서버에서 돕니다.** arm은 그 서버의 boosting 결과가 있어야 하기 때문입니다.
- **baseline은 site의 컨테이너만 있으면 되므로 다른 서버로 보냈습니다.** 그래서 3090 서버가 site 2–3개를 동시에 돌립니다(동시 episode 4–5개). site 하나만 맡으면 세트가 2개라 동시 episode가 2개뿐이고, 32B 서버의 batch 여유가 남습니다.
- **JitRL은 site마다 가장 긴 job입니다**(예전 구현 기준 ReAct의 약 5배). 그래서 job을 세트에 미리 나눠 두지 않습니다. site마다 빈 세트가 다음 job을 가져가고, JitRL을 가장 먼저 시작합니다. JitRL이 세트 하나를 오래 잡고 있는 동안 다른 세트가 나머지 job을 처리합니다.
- **가장 긴 shopping JitRL은 가장 빠른 s5090에 뒀습니다.**
- **서버별 일의 양**(ReAct 1 task를 1로 본 시간 합, JitRL 5배 가정)은 s5090 2,720분, a3090 2,120분, b3090 2,110분입니다. s5090은 GPU가 더 빠르고 세트가 3개라 조금 더 맡았습니다.
- **한계:** ACE와 ReasoningBank는 잰 값이 없어 각각 1.5배, 1.3배로 가정했습니다. 이번 JitRL 구현은 예전과 달라서 5배보다 가벼울 수 있습니다. 시작 후 30–60분 동안 잰 속도로 다시 계산합니다.
- **같은 site의 baseline과 ver1이 다른 GPU에서 돕니다.** seed가 같아도 GPU 종류가 다르면 샘플링 결과가 조금 달라질 수 있습니다. 치우침이 아니라 노이즈입니다.

### r4090의 2단계: 남은 WebArena baseline 넘겨받기 (선택)

r4090의 ALFWorld가 끝났을 때(`COMPLETE r4090`) WebArena 서버에 아직 시작하지 않은 가벼운 baseline이 남아 있으면 r4090이 가져갑니다. 넘길 수 있는 것은 site마다 맨 뒤에 도는 ReasoningBank와 ReAct입니다(스크립트의 `TAIL`).

```bash
# 1) WebArena 서버 3대에서 각각 (실행 중이어도 됩니다):
scripts/run_v1_4s.sh <server> give          # 마지막 줄: TAKE="site:baseline ..."  (이미 시작한 job은 넘기지 않음)
# 2) r4090에서: 8B vLLM 두 개를 PID로 내린 뒤, 세 서버의 TAKE 목록을 이어 붙여서
TAKE="gitlab:reasoningbank gitlab:react shopping_admin:react ..." scripts/run_v1_4s.sh r4090 serve check web
```

- **넘긴 job은 원래 서버에서 돌지 않습니다.** `logs/v1_4s/<server>/web_given`에 기록이 남고, 그 서버를 다시 시작해도 건너뜁니다. 그래서 **`give`가 출력한 목록은 반드시 r4090에서 돌려야 합니다.** 돌리지 않을 거면 `web_given` 안의 해당 폴더를 지웁니다.
- **r4090이 `TAKE`에 없는 job을 돌리면 안 됩니다.** 같은 job이 두 서버에서 돕니다.
- r4090의 ALFWorld가 늦게 끝나면 넘길 job이 남아 있지 않고 `TAKE=""`가 나옵니다. 그때는 2단계를 하지 않습니다.
- 2단계를 하지 않아도 모든 job은 원래 서버에서 끝까지 돕니다. 2단계는 끝나는 시간을 1–2h 줄이는 정도입니다. site마다 가장 긴 JitRL job(약 10h)이 전체 시간을 정하기 때문입니다.
- r4090 2단계에 필요한 것: `webarena` venv, 사이트 복원 연결, Qwen3-32B-AWQ(약 20G 내려받기), 세트 a, b의 site 컨테이너.

### 실행 방식

- **WebArena:**
  - site마다 job이 13개입니다(baseline 5개, main arm 4개, nofs arm 4개). 서버는 자기 몫의 job만 돌립니다(스크립트의 `WEB_SITES`, `WEB_BASE_JOBS`).
  - job을 시작하기 전에 그 세트의 site를 복원합니다.
  - baseline은 boosting과 동시에 바로 시작합니다. ver1 arm은 그 site의 boosting이 끝나면 차례가 됩니다.
- **ALFWorld (r4090):**
  - boosting(방 4개 × main/nofs)이 끝나면 ver1 평가(arm 8개 × shard 2개)가 돕니다.
  - baseline 스트림 20개(방법 5개 × 방 4개)는 boosting과 동시에 처음부터 돕니다.
- **예상 시간(대략, 측정 전):**
  - WebArena는 서버마다 **약 10–13h**입니다(JitRL이 5배일 때). JitRL이 2배 정도면 8–9h입니다. 예전 배치(3090에서 32B 서버 하나를 나눠 씀)는 17–22h였습니다.
  - ALFWorld는 8B 실측이 없습니다. 32B에서 step당 약 10초였던 것을 기준으로 r4090 한 대에서 4–7h로 봅니다.

## 2. 준비 (서버마다 한 번)

[GUIDE_v1_K3.md](GUIDE_v1_K3.md) 2–5절과 같습니다(사전 확인, clone, alfworld_data, venv, 사이트 복원 연결). 다른 점은 다음과 같습니다.

- **다른 실험과 겹치지 않게:**
  - 지금 이 저장소 폴더에서 다른 작업(ver1 K3, ver2)이 돌고 있으면 그 폴더에서 pull하지 말고 새 폴더에 clone합니다(GUIDE_v2 1절).
  - **다른 실험이 GPU나 같은 컨테이너 세트를 쓰는 동안에는 `serve`, `check`, `smoke`, `all`을 실행하지 않습니다.** `smoke_offline`은 GPU, vLLM, 사이트를 쓰지 않으므로 언제든 돌려도 됩니다.
- **r4090:** 1단계는 ALFWorld만 돌립니다. 필요한 것은 `jitrl`, `vllm` venv와 alfworld_data입니다. 2단계(1절)를 하려면 webarena venv와 사이트 복원 연결도 필요합니다.
- **s5090, a3090, b3090:** WebArena만 돌립니다. alfworld_data와 Qwen3-8B는 필요 없습니다.
- **필요한 컨테이너(세트마다):** s5090은 shopping, reddit. a3090은 shopping_admin, gitlab, shopping. b3090은 gitlab, shopping_admin, shopping. `check`가 site 주소를 모두 확인합니다.
- **모델:**
  - Qwen3-8B는 r4090에서 vLLM이 처음 뜰 때 내려받습니다(약 16G).
  - ReasoningBank용 Qwen3-Embedding-8B(약 15G)는 `serve` 때 CPU 임베딩 서버(:8010, vllm venv)가 내려받아 RAM에 올립니다(bf16, 약 16G). 서버마다 RAM이 20G 이상 남아 있는지 확인하세요.
  - 32B는 3090/5090 서버에만 있으면 됩니다.
- **시연:** `data/webarena_demos.json`과 `data/alfworld_room_demos.json`은 git에 들어 있습니다. 다시 만들지 않습니다(GUIDE_DEMOS.md 4절의 체크섬 확인).

## 3. 순서

```bash
scripts/run_v1_4s.sh a3090 smoke_offline   # GPU, vLLM, 사이트 없이: unit test, 스크립트 문법, 가짜 LLM으로 baseline 끝까지 (약 5분)
scripts/run_v1_4s.sh a3090 serve           # 이 서버의 vLLM (포트에 다른 vLLM이 떠 있으면 건너뛰므로, 먼저 PID로 내려야 함)
scripts/run_v1_4s.sh a3090 check           # served model 이름, bf16, KV ≥ 32,768, 데이터, venv, 사이트, 복원 연결. 마지막 줄 "check passed"
scripts/run_v1_4s.sh a3090 smoke           # 실제 vLLM. r4090: ALFWorld boost(T=1) + 1 task, baseline 5개 × 1 task. 나머지: WebArena react 1 task
nohup scripts/run_v1_4s.sh a3090 > logs/a3090_v1_4s.out 2>&1 &
```

- **s5090에서 `serve`:** `wa2` 모드로 32B를 GPU마다 하나씩 띄웁니다(기존 `split`과 같은 구성이고, 로그 파일 이름만 `vllm_wa*.log`).
- **8B의 KV 캐시가 32,768 token보다 작게 나오면:** `check`가 `SMALL`을 출력합니다. r4090에만 해당합니다. 8B 서버를 PID로 내린 뒤(`kill -TERM <pid>`) `ALF_TP=2 scripts/run_v1_4s.sh r4090 serve`로 다시 띄웁니다(GPU 2장에 8B 서버 하나, :8004).
  - 그 뒤 모든 phase에도 `ALF_TP=2`를 붙여야 합니다.
  - 단, 같은 group은 처음부터 끝까지 같은 구성으로 돌려야 합니다.
- **단계별 실행:** `alf_boost`, `alf_eval`, `alf_base`, `alf`, `web_demos`, `web_boost`, `web_eval`, `web`처럼 따로 돌릴 수 있습니다. 모든 단계는 끝난 파일을 건너뜁니다.
- **ablation 생략:** `ABLATION=0`을 붙이면 nofs arm을 뺍니다.
- **baseline만 골라 돌리기:** `BASELINES="react jitrl"`처럼 지정합니다.

## 4. 진행 확인

```bash
scripts/run_v1_4s.sh a3090 status          # boosting 상태, arm별·baseline별 끝난 task 수 / 목표 수
tail -f logs/v1_4s/a3090/progress.txt      # 시작, 끝, 실패, 복원 기록 (phase 줄에 git commit)
scripts/run_v1_4s.sh a3090 summary         # 성공률 표 (ver1 arm, baseline)
```

- **job이 실패한 경우:** 그 세트(WebArena) 또는 그 스트림(ALFWorld)만 멈추고, 나머지는 계속 돕니다.
  - 로그(`logs/v1_4s/<server>/…`)를 보고 고친 뒤 같은 명령을 다시 실행하면, 끝난 task는 건너뛰고 이어서 돕니다.
  - WebArena job은 다시 시작할 때 사이트를 복원합니다.
- **실행 중에는 `git pull`이나 코드 수정을 하지 마세요.** 끝난 뒤 네 서버의 `progress.txt`에 찍힌 commit이 같은지 확인하세요.

## 5. 끝난 뒤

`COMPLETE <server>`가 찍히면 결과를 s5090으로 모읍니다.

```bash
rsync -a -P runs/v1_4s/ <s5090>:/workspace/boosting/runs/v1_4s/
rsync -a -P logs/v1_4s/ <s5090>:/workspace/boosting/logs/v1_4s/
# s5090에서
for d in alf_K3/eval alf_K3_nofs/eval web_K3/eval web_K3_nofs/eval alf_base_K3 web_base_K3; do
  echo "== $d"; python analysis/summarize.py ver1 runs/v1_4s/$d; done
python analysis/summarize.py boost runs/v1_4s/alf_K3; python analysis/summarize.py boost runs/v1_4s/web_K3
```
