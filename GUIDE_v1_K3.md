# ver1 K=3 실행 가이드 (서버 3대)

이 문서는 ver1(K-shot expert demonstration → policy boosting)을 **K = 3**으로 세 서버에 나눠 돌리는 순서입니다.
서버마다 이 문서를 위에서부터 따라가면 됩니다. 모든 명령은 저장소 루트(`/workspace/boosting`)에서 실행합니다.
실제 작업은 `scripts/run_v1_K3.sh <server> <phase>`가 하고, 이 문서는 그 앞뒤 준비와 확인 방법을 적은 것입니다.

## 0. 무엇을 하는 실험인가

| arm | 내용 |
|---|---|
| `fewshot` (i) | π_θ(·\|s, D). demonstration 3개만 prompt에 넣음 |
| `context` (a) | 채택된 feedback을 모두 한 prompt에 넣음 |
| `ens1` (b) | ensemble, 모든 α = 1 |
| `ens` (c) | ensemble, boosting으로 찾은 α |

- 각 arm을 **본 실험**(`main`, prompt에 D 포함)과 **ablation 6.4**(`nofs`, `--no_fewshot`: boosting과 평가 모두 demonstration 없음)으로 돌립니다. 그래서 group마다 arm이 8개입니다.
- 벤치마크는 ALFWorld valid_unseen 134 task와 WebArena-Lite 129 task(map·wikipedia 제외)입니다.
- **group 단위로 서버를 나눕니다.** group은 ALFWorld의 task type, WebArena의 site입니다. 한 group의 모든 단계(시연 수집 → boost → stage1 → 8 arm 평가)는 그 group을 맡은 서버에서만 돕니다.
  - GPU 종류나 tensor-parallel 구성이 다르면 log-prob 값이 조금씩 달라져 argmax가 갈릴 수 있습니다.
  - group을 서버에 통째로 맡기면, 비교되는 arm끼리는 항상 같은 하드웨어에서 돕니다.
- **다른 서버의 결과와 섞어 arm을 비교하지 마세요.** 비교는 항상 group 안에서 arm끼리 합니다. 세 서버를 합친 전체 성공률은 모든 arm에 같은 비율로 하드웨어가 섞이므로 비교해도 됩니다.

## 1. 서버 분담

| server | GPU / vLLM | 컨테이너 세트 | WebArena (Lite task 수) | ALFWorld (task 수) |
|---|---|---|---|---|
| `s5090` | RTX 5090 × 2, `split` (GPU마다 서버 1개) | a b c | shopping (45) | pick_clean (31), look_at_obj (18) = 49 |
| `a3090` | RTX 3090 × 4, `pairs` (GPU 2장씩 tp2 서버 2개) | a b | shopping_admin (35) | pick_and_place_simple (24), pick_heat (23) = 47 |
| `b3090` | RTX 3090 × 4, `pairs` | a b | gitlab (30), reddit (19) | pick_cool (21), pick_two_obj (17) = 38 |

- **두 endpoint:** 모든 서버에서 vLLM endpoint가 두 개(`:8000`, `:8002`)입니다. 스크립트가 작업을 둘에 나눠 보냅니다.
- **WebArena 평가 round:** site마다 세트 수만큼 arm을 동시에 돌립니다(round). round마다 그 round에 쓸 세트를 먼저 복원합니다.
  - 8 arm을 돌리려면 s5090은 3 round, 3090은 4 round가 필요합니다.
  - 가장 큰 site(shopping)를 세트가 3개인 s5090이 맡아서, 세 서버가 비슷하게 끝나도록 맞췄습니다.

## 2. 사전 확인

```bash
nvidia-smi                 # GPU 수와 종류, 드라이버 580 이상(torch 2.11 / CUDA 13), 다른 프로세스가 GPU 메모리를 쓰고 있지 않을 것
df -h /dev/shm             # 16G 이상 (tp2로 GPU를 묶을 때 필요). 64M이면 컨테이너를 --ipc=host 또는 --shm-size=16g로 다시 만듦
python3.11 --version       # 3.11.x
df -h /workspace           # 여유 50G 이상 (모델 19G, alfworld_data 2.2G, venv, 결과)
```

WebArena 사이트(그 서버의 Docker 호스트에서 컨테이너 세트 a, b가 떠 있어야 함)는 6번의 `check`에서 확인합니다.

## 3. 코드와 데이터

```bash
git clone git@github.com:leejjae/boosting.git /workspace/boosting    # private repo: 이 서버의 SSH 키를 GitHub에 등록하거나 https + token
cd /workspace/boosting
```

- **alfworld_data (2.2G):** `/workspace/alfworld_data`에 둡니다. s5090에서 복사하거나 `alfworld-download`로 받습니다. 다른 경로면 `export ALFWORLD_DATA=<경로>`를 설정합니다.
- **모델:** `Qwen/Qwen3-32B-AWQ`, snapshot `0499c3ac83fdef8810b907a23894ba91e95eddd8`.
  - HF 캐시에 없으면 vLLM이 처음 뜰 때 내려받습니다(약 19G).
  - 캐시를 다른 곳에 두면 `export HF_HOME=<경로>`를 설정합니다.
- **demonstration:** `data/alfworld_demos.json`(ALFWorld)과 `data/webarena_demos.json`(WebArena 네 site)은 git에 들어 있습니다. **다시 생성하지 마세요.** 서버마다 다른 pool을 쓰면 결과를 합칠 수 없습니다.
  - WebArena pool은 s5090에서 한 번만 `scripts/collect_web_demos.sh`로 모았습니다. 시도마다 사이트를 복구한 뒤 모았으므로, 앞 시도가 남긴 상태 덕에 1 step 만에 통과하는 가짜 성공이 없습니다.
  - 다른 서버는 WebArena 시연을 모으지 않습니다. `web_demos` 단계는 이 파일이 있는지와 site마다 개수만 확인합니다.

## 4. 가상환경 (한 번만)

```bash
python3.11 -m venv /workspace/venvs/jitrl    && /workspace/venvs/jitrl/bin/pip install -r env/requirements_jitrl.lock
python3.11 -m venv /workspace/venvs/webarena && /workspace/venvs/webarena/bin/pip install -r env/requirements_webarena.lock
python3.11 -m venv /workspace/venvs/vllm     && /workspace/venvs/vllm/bin/pip install -r env/requirements_vllm.lock
/workspace/venvs/webarena/bin/playwright install --with-deps chromium     # WebArena 브라우저 (chromium-1117)
/workspace/venvs/webarena/bin/python -c "import nltk; nltk.download('punkt_tab')"   # evaluator의 word_tokenize
```

| venv | 용도 | 주요 버전 |
|---|---|---|
| `jitrl` | ALFWorld 쪽 전부 | alfworld 0.4.2, textworld 1.7.0, numpy 2.4.6 |
| `webarena` | WebArena 쪽 전부 | browsergym 0.14.3, playwright 1.44.0, numpy 1.26.4 |
| `vllm` | LLM 서버 | vllm 0.25.1, torch 2.11.0, transformers 5.14.1 |

lock 파일은 s5090의 venv를 그대로 적은 것입니다. 특정 패키지 설치가 실패하면 그 줄만 빼고 다시 설치하세요. 경로가 다르면 실행할 때 `PY=... PYW=...`로 넘깁니다.

## 5. 사이트 복구 연결 (서버마다 한 번)

WebArena 평가 round 전에 `site_restore.py`가 SSH로 그 서버의 Docker 호스트에 접속해 사이트 컨테이너를 새로 만듭니다.
접속 정보는 서버마다 다르므로 git에 없습니다.

```bash
cp third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.example.json \
   third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json
# ssh_target, ssh_port, identity_file: **이 서버의** Docker 호스트. host_addr: 컨테이너가 보이는 주소(보통 172.17.0.1)
# audit_dir: 호스트에서 복구 기록을 남길 폴더(호스트 사용자가 쓸 수 있는 경로)
```

- **다른 서버의 접속 정보를 복사해 오지 마세요.** 엉뚱한 서버의 사이트를 지우고 다시 만들게 됩니다.
- SSH는 `StrictHostKeyChecking=yes`로 접속합니다. 그래서 호스트 키가 `~/.ssh/known_hosts`에 먼저 들어 있어야 합니다. 처음 한 번 `ssh -p <port> <target>`으로 접속해 등록하세요.
- 사이트가 `172.17.0.1`이 아닌 주소에 있으면 실행할 때 `WA_HOST_ADDR=<주소>`를 붙입니다.
  - 포트 배정은 세트 a가 7770/7780/8023/9999, 세트 b는 a에 +10000, 세트 c는 a에 +20000입니다.

## 6. vLLM, 점검, smoke

장시간 실행이므로 `tmux` 안에서 작업하는 것을 권합니다(`tmux new -s v1`). 아래 `a3090`은 자기 서버 이름으로 바꿉니다.

```bash
scripts/run_v1_K3.sh a3090 serve     # vLLM 2개를 띄우고 :8000, :8002가 응답할 때까지 기다림 (이미 떠 있으면 건너뜀)
grep "GPU KV cache size" vllm_*.log  # 서버마다 32,768 토큰 이상이어야 함 (3090 tp2: 대략 80k)
grep -o "dtype=torch\.[a-z0-9]*" vllm_*.log | sort -u   # bfloat16 (fp16은 긴 WebArena 페이지에서 NaN → HTTP 400)
scripts/run_v1_K3.sh a3090 check     # 아무것도 바꾸지 않는 점검. 마지막 줄이 "check passed"여야 함
scripts/run_v1_K3.sh a3090 smoke     # 작은 end-to-end (runs/v1_smoke, 본 실행과 별도 폴더). 10–20분
```

| 증상 | 조치 |
|---|---|
| tp2 서버가 뜨다가 멈춤 / NCCL 오류 (3090은 NVLink가 없어 흔함) | `pkill -f vllm_serve_prompt_cache.py` 후 `NCCL_P2P_DISABLE=1 scripts/run_v1_K3.sh a3090 serve` |
| KV 캐시가 32,768보다 작다며 시작 실패 | `nvidia-smi`로 다른 프로세스 확인. 문맥 길이는 줄이지 않음(조건이 바뀜) |
| `check`에서 `DOWN <site> set <x>` | 그 세트의 컨테이너가 안 떠 있거나 `WA_HOST_ADDR`/포트가 다름 |
| `check`에서 `BROKEN restore connection` | `logs/v1_K3/<server>/check_restore.log` 확인. 대개 SSH 키, known_hosts, 접속 파일 문제 |

**smoke 통과 기준.** 마지막에 다음과 같은 줄이 나오면 됩니다.

```
ALFWorld boost: <task type> status=complete feedbacks=… loss 4.2 -> 3.0     (loss가 내려가거나 같으면 정상)
ALFWorld eval: task <n> success=… steps=… 5.0 s/step
WebArena demo: task <n> success=… steps=… 12.0 s/step                     (success는 False여도 됨. ERROR가 아니면 됨)
```

- **경로 확인:** unit test, LLM 채점(prefix cache), ALFWorld 환경, 브라우저, 숨은 evaluator가 모두 도는지 보는 단계입니다.
- **시간 추정:** `s/step`으로 본 실행 시간을 대략 가늠합니다. 한 task는 최대 30 step입니다.
- **ERROR가 나면:** `logs/v1_K3/<server>/smoke_*.log`를 보고 고친 뒤 smoke를 다시 돌립니다. 이미 끝난 부분은 건너뜁니다.

## 7. 본 실행

```bash
nohup scripts/run_v1_K3.sh a3090 > logs/a3090_all.out 2>&1 &
```

`all`은 아래 두 줄을 동시에 진행합니다. 모든 단계는 끝난 파일을 건너뛰므로, 같은 명령을 다시 실행하면 이어서 돕니다.

```
ALFWorld:  alf_boost (main + nofs, stage1)  →  alf_eval (8 arm × 2 shard)
WebArena:  web_demos (공유 pool 확인)  →  web_boost (main + nofs, stage1)  →  web_eval (round마다 복구 → arm)
```

- **WebArena 시연:** `data/webarena_demos.json`이 없으면(`git pull` 전) WebArena 줄만 boost 전에 멈추고 로그에 이유가 남습니다. pull 한 뒤 다시 실행하면 됩니다.
- **ablation 생략:** ablation을 빼고 본 실험만 하려면 `ABLATION=0`을 앞에 붙입니다. 나중에 `ABLATION=1`로 다시 돌리면 ablation만 이어서 돕니다.
- **단계별 실행:** 단계를 골라 돌릴 수도 있습니다.
  ```bash
  scripts/run_v1_K3.sh a3090 alf_boost alf_eval
  scripts/run_v1_K3.sh a3090 web_demos web_boost web_eval
  ```

## 8. 진행 확인과 중단 대처

```bash
scripts/run_v1_K3.sh a3090 status            # 단계별 완료 수 / 목표 수
tail -f logs/v1_K3/a3090/progress.txt        # 작업 시작·끝·실패 기록 (git commit도 찍힘)
ls logs/v1_K3/a3090/                         # 작업별 로그 (실패하면 progress.txt에 로그 파일 이름이 나옴)
```

**목표 수 (`status` 출력 기준, arm마다, main과 nofs 각각)**

| server | ALFWorld eval | WebArena eval |
|---|---|---|
| s5090 | 49 | shopping 45 |
| a3090 | 47 | shopping_admin 35 |
| b3090 | 38 | gitlab 30, reddit 19 |

**중단 대처**
- **작업 하나가 실패한 경우:** 그 줄(ALFWorld 또는 WebArena)만 멈추고 다른 줄은 계속 돕니다. 로그를 보고 원인을 고친 뒤 같은 명령을 다시 실행하면, 끝난 task는 건너뛰고 이어서 돕니다.
- **서버나 컨테이너가 재시작된 경우:** 다음을 다시 실행합니다.
  1. `serve`
  2. `check`
  3. 같은 `nohup` 명령
- **WebArena arm이 중간에 끊긴 경우:** 다시 시작하면 그 round의 세트를 다시 복구한 뒤 남은 task부터 돕니다. 그래서 그 arm의 뒷부분 task는 깨끗한 사이트에서 시작합니다(끊김이 없었다면 앞 task들이 바꾼 상태 위에서 돌았을 것). 끊긴 위치는 `progress.txt`에 남습니다.
- **실행 중에는 `git pull`이나 코드 수정을 하지 마세요.** 단계 사이에 코드가 바뀌면 같은 group 안에서 arm 조건이 달라집니다. `progress.txt`의 각 phase 줄에 git commit이 찍히니, 끝난 뒤 세 서버의 commit이 같은지 확인하세요.
- **2026-12-03 이전 commit으로 이미 돌리던 서버:** 예전 스크립트는 서버마다 시도 사이 복구 없이 시연을 모아, 가짜 성공이 섞였습니다. 또 WebArena 평가가 import 충돌(`ver1/common.py`)로 시작하자마자 죽습니다.
  1. WebArena 수집만 멈춥니다: `pkill -f "gen_demos_webarena.py collect"`. ALFWorld 줄은 그대로 둡니다.
  2. **ALFWorld 줄이 끝날 때까지 `git pull` 하지 않습니다**(돌고 있는 스크립트 파일이 바뀌면 bash가 꼬일 수 있음).
  3. 끝나면 예전 WebArena 결과를 치우고(`mkdir -p runs/_old && mv runs/v1/web_demos runs/v1/web_K3* runs/_old/ 2>/dev/null`), `git pull` 한 뒤
     `nohup scripts/run_v1_K3.sh <server> web_demos web_boost web_eval > logs/<server>_web.out 2>&1 &`
- **복구 백업:** 평가 round의 사이트 복구는 바꾼 옛 컨테이너를 백업으로 남깁니다(시연 수집과 ver2의 시도별 복구는 남기지 않음). Docker 호스트의 디스크(`docker ps -a --filter name=before_restore`, `df -h`)를 가끔 확인하세요.

## 9. 끝난 뒤

`progress.txt`에 `COMPLETE <server>`가 찍히면 결과를 s5090으로 모읍니다(파일 이름이 group·task별이라 겹치지 않습니다).

```bash
# 3090 서버에서
rsync -a -P runs/v1/ <s5090 주소>:/workspace/boosting/runs/v1/
rsync -a -P logs/v1_K3/ <s5090 주소>:/workspace/boosting/logs/v1_K3/
# s5090에서
python analysis/summarize.py ver1 runs/v1/alf_K3/eval;  python analysis/summarize.py ver1 runs/v1/alf_K3_nofs/eval
python analysis/summarize.py ver1 runs/v1/web_K3/eval;  python analysis/summarize.py ver1 runs/v1/web_K3_nofs/eval
python analysis/summarize.py boost runs/v1/alf_K3;      python analysis/summarize.py boost runs/v1/web_K3
```

- **stage1 보고서:** `runs/v1/*/stage1_<server>.json`으로 서버마다 따로 남습니다.
- **vLLM 종료:** 다 쓴 vLLM 서버는 `pkill -f vllm_serve_prompt_cache.py`로 내립니다.
