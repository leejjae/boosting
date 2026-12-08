# ver1 4서버 재실험 runbook (Claude Code용)

이 문서는 s5090, a3090, b3090, r4090에서 `git pull`한 뒤 Claude Code가 이 실험을 시작하고 지켜보는 순서입니다.
사람용 설명은 [GUIDE_v1_4s.md](GUIDE_v1_4s.md), 데이터 규칙은 [GUIDE_DEMOS.md](GUIDE_DEMOS.md), baseline 구현은
[docs/BASELINES.md](docs/BASELINES.md), 방법론은 [spec_ver1.md](spec_ver1.md)에 있습니다. 내용이 다르면 이 문서와
`scripts/run_v1_4s.sh`가 맞습니다.

**사용자에게 하는 설명과 진행 보고는 한국어로 합니다. 시간은 KST로 적고, 남은 시간(ETA)을 계산해서 붙입니다.**

## 0. 바꾸지 않는 결정 (2026-12-07 사용자 확정)

아래 결정은 이미 사용자가 정했습니다. 다시 묻거나 바꾸지 말고, 다르게 하자는 생각이 들면 이유를 적어 사용자에게 먼저 묻습니다.

| 항목 | 결정 |
|---|---|
| 방법 | spec_ver1, K = 3. ver1 arm 4개(`fewshot`, `context`, `ens1`, `ens`) + few-shot을 뺀 ablation arm 4개(`nofs`) |
| 시도 횟수 | test task마다 **1회**(seed = `plan seed + index*101 + 1`). GUIDE_DEMOS.md 규칙 4의 "5회"는 이 실험에는 적용하지 않습니다 |
| 모델 | WebArena-Lite: Qwen3-32B-AWQ, **bf16**으로 serve. ALFWorld: **Qwen3-8B**(bf16). GUIDE_DEMOS.md의 "32B"는 ALFWorld에는 적용하지 않습니다 |
| baseline | ReAct(K-shot), JitRL, AWM, ACE(online), ReasoningBank. Reflexion·EvoTest는 돌리지 않습니다(trial 1회라 의미 없음) |
| baseline의 D | 모두 같은 D(그룹마다 `pool[:3]`)를 prompt에 넣습니다. ReAct 말고는 첫 test task 전에 D로 메모리도 채웁니다(warm start) |
| judge | JitRL의 step judge, AWM·ReasoningBank의 성공 판정 등 모든 보조 역할은 actor와 같은 모델(8B 또는 32B)이 맡습니다. gpt-oss는 쓰지 않습니다 |
| 임베딩 | ReasoningBank의 Qwen3-Embedding-8B는 **CPU**에서 돌립니다(:8010) |
| 데이터 | `data/alfworld_room_demos.json`(그룹 = 방 종류), `data/webarena_demos.json`(그룹 = site). 다시 만들거나 고치지 않습니다 |

## 1. 이 서버가 맡는 것

먼저 서버 이름을 확인합니다(`hostname`, GPU 종류와 수 `nvidia-smi -L`). 모르면 사용자에게 묻습니다.

| server | GPU / vLLM 모드 | 세트 | ver1 (boosting, stage 1, arm 8개) | baseline | 필요한 것 |
|---|---|---|---|---|---|
| `s5090` | 5090 × 2, `wa2`: 32B :8000, :8002 | a b c | shopping, reddit | shopping: jitrl, ace, react / reddit: 5개 전부 | 세트마다 shopping, reddit 컨테이너 |
| `a3090` | 3090 × 4, `wa_pairs`: 32B tp2 :8000(GPU0,1), :8002(GPU2,3) | a b | shopping_admin | gitlab: 5개 전부 / shopping: awm | 세트마다 shopping_admin, gitlab, shopping 컨테이너 |
| `b3090` | 3090 × 4, `wa_pairs` | a b | gitlab | shopping_admin: 5개 전부 / shopping: reasoningbank | 세트마다 gitlab, shopping_admin, shopping 컨테이너 |
| `r4090` | 4090 × 2. 1단계 `alf2`: 8B :8004, :8006. 2단계 `wa_tp`: 32B tp2 :8000 | a b (2단계만) | ALFWorld 방 4개 전부 | ALFWorld 방 4개 전부. 2단계: 넘겨받은 WebArena baseline | alfworld_data, Qwen3-8B. 2단계: webarena venv, 복원 연결, 32B, site 컨테이너 |

- 이 분담은 `scripts/run_v1_4s.sh`의 `case "$SERVER"`에 들어 있습니다. 서버 인자만 맞게 주면 됩니다.
- **WebArena 서버 3대는 ALFWorld를 돌리지 않습니다. r4090은 ALFWorld가 끝난 뒤에만 WebArena를 돕습니다(3.1절).** r4090의 GPU 2장에는 8B 두 개 또는 32B tp2 하나만 올라갑니다.
- 분담의 근거(방법별 실측 시간, JitRL이 ReAct의 약 5배)는 [GUIDE_v1_4s.md](GUIDE_v1_4s.md) 1절에 있습니다. 서버 사이에 job을 옮기는 방법은 3.1절의 `give`/`TAKE` 하나뿐입니다. 한 서버가 크게 늦어도 다른 서버에서 같은 job을 임의로 돌리지 말고 사용자에게 보고합니다(같은 job이 두 번 돌면 결과가 겹칩니다).

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

다음을 모두 확인하고 결과를 사용자에게 짧게 보고합니다. 하나라도 어긋나면 멈추고 묻습니다.

1. **코드:**
   - `git pull` 뒤 `git log --oneline -1`을 사용자에게 보고합니다. 네 서버가 같은 commit이어야 합니다.
   - `grep -c "Layout (2026-12-08" scripts/run_v1_4s.sh`가 1이어야 합니다(이 문서의 분담이 들어 있는 스크립트).
   - `git status --short`. 고친 파일이 없어야 합니다.
2. **데이터 체크섬:** 아래 4줄이 같아야 합니다.
   ```bash
   sha256sum data/alfworld_room_demos.json data/webarena_demos.json data/alfworld_valid_unseen_134.json data/webarena_lite_129.json
   # 1a4036b60d92b56247834bac9852b4d5dff2ea9cfd5c250ec74bffd953215bba  data/alfworld_room_demos.json
   # bf78465e811dc2777726a04eb5470210f539a2245a74f3fe38af3f8752fd41e6  data/webarena_demos.json
   # 70053da7a50fee87449ca1f25b5d8c461f567bbee6c00fae1e34761201d3a0a5  data/alfworld_valid_unseen_134.json
   # 8e5aedb43c2dd83b6f2e8739cc3574e2d2308c008a16c49c7eb292d929128583  data/webarena_lite_129.json
   ```
3. **다른 실험이 돌고 있는지:**
   - `nvidia-smi`로 GPU 메모리와 사용률을 봅니다.
   - `ps -eo pid,etime,args | grep -E "vllm|python" | grep -v grep`으로 프로세스를 봅니다.
   - `/workspace/boosting_exp`처럼 다른 폴더의 실험이 GPU나 WebArena 컨테이너 세트를 쓰고 있으면 **사용자에게 묻기 전에는 GPU를 쓰는 phase(`serve`, `check`, `smoke`, `all`)를 실행하지 않습니다.**
4. **포트 :8000, :8002(32B), :8004, :8006(8B, r4090만), :8010(임베딩)에 이미 떠 있는 서버:**
   - `curl -s localhost:<port>/v1/models`로 확인합니다.
   - **`serve`는 포트에 이미 무언가 떠 있으면 새로 띄우지 않고 건너뜁니다.** 다른 실험이 띄운 vLLM(예: `/workspace/vllm_env`의 32B, `--max-model-len 16384`, dtype 미지정)이 남아 있으면 그 서버로 실험이 돌게 됩니다.
   - 이런 서버가 있으면 사용자에게 내려도 되는지 묻고, 허락받은 뒤 **PID를 지정해** `kill -TERM <pid>`로 내립니다. `ps`에서 `--port 8000` 같은 인자로 PID를 찾습니다.
   - `pkill -f <패턴>`은 쓰지 않습니다. 패턴이 자기 셸의 명령줄과도 맞아서 셸이 같이 죽은 적이 있습니다.
   - `nvidia-smi`의 PID가 `[Not Found]`이면 다른 컨테이너의 프로세스입니다. 이 경우 직접 내리지 말고 사용자에게 알립니다.
5. **자원:**
   - RAM이 20G 이상 남아 있어야 합니다(`free -g`). CPU 임베딩 서버가 약 16G를 씁니다.
   - 디스크도 확인합니다(`df -h /workspace`). Qwen3-8B 약 16G와 Qwen3-Embedding-8B 약 15G를 처음 실행할 때 내려받습니다.
6. **환경:**
   - `/workspace/venvs/{jitrl,vllm}`이 있어야 합니다. WebArena 서버(s5090, a3090, b3090)는 `/workspace/venvs/webarena`도 필요합니다.
   - r4090은 `ALFWORLD_DATA`(기본 `/workspace/alfworld_data`)가 필요합니다.
   - WebArena 서버는 1절 표의 site 컨테이너가 세트마다 떠 있어야 합니다. `check`가 주소를 하나씩 확인하고, 내려가 있으면 `DOWN`을 냅니다.
   - 없으면 [GUIDE_v1_K3.md](GUIDE_v1_K3.md) 2–5절대로 준비합니다.

## 3. 실행 순서

`<server>`는 1절의 이름입니다. 각 단계가 성공했을 때만 다음 단계로 갑니다.

```bash
scripts/run_v1_4s.sh <server> smoke_offline   # GPU·vLLM·사이트 없이 약 5분. "smoke_offline done"이 나와야 합니다
scripts/run_v1_4s.sh <server> serve           # vLLM(bf16) + CPU 임베딩 서버. 처음에는 모델을 내려받느라 오래 걸립니다
scripts/run_v1_4s.sh <server> check           # 마지막 줄이 "check passed"여야 합니다
scripts/run_v1_4s.sh <server> smoke           # 실제 vLLM으로 각 경로 1 task씩. 결과는 runs/v1_4s_smoke(본 실험과 분리)
tmux new -d -s v1_4s "scripts/run_v1_4s.sh <server> all 2>&1 | tee logs/<server>_v1_4s.out"
```

- **`smoke_offline`은 언제 돌려도 됩니다.** 다른 실험이 돌고 있어도 괜찮습니다. 나머지는 2절 3–4번을 통과한 뒤에만 실행합니다.
- **`check`가 `SMALL ... KV cache`를 내면(r4090):** 8B 서버 하나에 KV가 32,768 token보다 적게 잡힌 것입니다.
  - 8B 서버를 PID로 내린 뒤 `ALF_TP=2 scripts/run_v1_4s.sh r4090 serve`로 다시 띄웁니다(GPU 2장에 8B 하나, :8004).
  - **그 뒤 모든 명령에 `ALF_TP=2`를 붙입니다.** 이미 시작한 그룹을 다른 구성으로 이어 돌리지 않습니다.
- **vLLM 로그(`vllm_wa*.log`, `vllm_alf*.log`)에 `CUDA out of memory`가 있고 포트가 응답하지 않으면:** prompt logprob 요청이 logits를 너무 많이 잡은 것입니다. `serve_vllm.sh`는 `--max-num-batched-tokens 2048`, 24GB GPU는 `--gpu-memory-utilization 0.88`로 띄웁니다(2026-12-08, a3090에서 0.92로 죽은 뒤 고침). `ps`로 서버 인자에 이 두 값이 있는지 확인하고, 없으면 `git pull`이 안 된 것이니 사용자에게 보고합니다. 값이 있는데도 죽으면 `UTIL24=0.85`로 다시 띄우고 보고합니다. 죽은 서버를 쓰던 job은 `FAILED`가 되니, 서버를 다시 띄운 뒤 같은 명령을 다시 실행합니다.
- **`check`가 bf16이 아니라고 하면:** 멈추고 보고합니다. float16 AWQ는 긴 WebArena 페이지에서 inf/NaN logprob(HTTP 400)을 냅니다.
- **WebArena 사이트가 `DOWN`이면:** 컨테이너 상태를 보고하고 사용자 지시를 기다립니다.
  - `all`은 job마다 사이트를 복원합니다(`site_restore.py --execute`). 그래서 같은 세트를 다른 실험이 쓰고 있지 않은지 반드시 먼저 확인합니다.
- **`all`이 하는 일:**
  - `check`를 하고, 이 서버 몫의 ALFWorld(r4090) 또는 WebArena(나머지)를 돌립니다.
  - **ALFWorld:** boosting → stage 1 → arm 평가가 차례로 돌고, baseline 스트림 20개는 처음부터 함께 돕니다.
  - **WebArena:** site마다 빈 세트가 다음 job을 가져갑니다. JitRL baseline이 가장 먼저 시작하고, ver1 arm은 그 site의 boosting이 끝나면 차례가 됩니다.
  - **`web_eval`(또는 `web`, `all`)은 서버에서 한 번에 하나만 실행합니다.** 시작할 때 이전 실행의 job 점유 기록(`logs/v1_4s/<server>/web_claims`)을 지우기 때문에, 두 개를 동시에 돌리면 같은 job이 두 번 돕니다.
  - **재시작:** 모든 단계는 끝난 파일을 건너뜁니다. 그래서 같은 명령을 다시 실행하면 이어서 돕니다.

### 3.1 r4090의 2단계: WebArena baseline 넘겨받기 (선택)

서버끼리는 직접 연락할 수 없으므로 **사용자가 목록을 옮겨 줍니다.** 각 서버의 Claude Code는 자기 몫만 합니다.

- **r4090의 Claude Code:**
  1. `progress.txt`에 `COMPLETE r4090`이 찍히면 사용자에게 "ALFWorld가 끝났습니다. 다른 서버에서 `give`를 실행해 TAKE 목록을 주시면 2단계를 시작합니다"라고 보고합니다.
  2. 사용자가 TAKE 목록을 주면 8B vLLM 두 개를 PID로 내립니다(`kill -TERM <pid>`). 임베딩 서버(:8010)는 그대로 둡니다.
  3. `TAKE="<목록>" scripts/run_v1_4s.sh r4090 serve check web`을 tmux에서 실행합니다. 이후 `status`, `summary`에도 같은 `TAKE`를 붙입니다.
  4. `TAKE`에 없는 job은 돌리지 않습니다. 목록이 비어 있으면 2단계를 하지 않습니다.
- **WebArena 서버(s5090, a3090, b3090)의 Claude Code:**
  1. 사용자가 요청하면 `scripts/run_v1_4s.sh <server> give`를 실행합니다. 본 실험이 돌고 있어도 됩니다.
  2. 마지막 줄의 `TAKE="..."`를 그대로 사용자에게 전합니다. 이 목록의 job은 이제 이 서버에서 돌지 않습니다.
  3. 사용자가 요청하지 않았는데 `give`를 실행하지 않습니다. 넘긴 job을 r4090이 돌리지 않으면 그 결과가 빠집니다.

## 4. 지켜보기와 보고

```bash
scripts/run_v1_4s.sh <server> status        # 단계별 끝난 task 수 / 목표 수
tail -n 30 logs/v1_4s/<server>/progress.txt  # 시작·끝·실패·복원 기록(phase 줄에 git commit)
scripts/run_v1_4s.sh <server> summary       # 지금까지의 성공률 표
```

- **보고 형식:** 한국어로 씁니다.
  - 지금 시각(KST)
  - 단계별 진행 수(`status` 그대로)
  - 지난 보고 이후의 처리 속도(task/시간)
  - 그 속도로 계산한 남은 시간과 끝날 예상 시각(KST)
- **처음 30–60분에는 `s/step`과 task당 시간을 재서** 처음 예상(WebArena 서버당 약 10–13h, ALFWorld는 r4090에서 4–7h)을 다시 계산해 보고합니다. 특히 JitRL의 task당 시간이 ReAct의 몇 배인지 꼭 적습니다(배치의 가정은 약 5배).
- **결과 해석:** 성공률은 다른 서버 결과와 합쳐야 의미가 있습니다. 중간 결과로 결론을 내리지 않습니다.

## 5. 실패했을 때

- **job 하나가 실패하면 그 스트림만 멈춥니다.** ALFWorld는 (방법, 방) 스트림, WebArena는 그 세트입니다. 나머지는 계속 돕니다.
  - `progress.txt`의 `FAILED <name>` 줄이 가리키는 `logs/v1_4s/<server>/<name>.log`를 읽고 원인을 보고합니다.
- **환경 문제는 고친 뒤 같은 명령을 다시 실행합니다.** vLLM이 죽었거나, 사이트가 내려갔거나, 임베딩 서버가 꺼진 경우입니다.
  - 임베딩 서버만 다시 띄울 때는 `scripts/run_v1_4s.sh <server> embed`를 씁니다.
  - 다시 실행하면 끝난 task는 건너뜁니다.
- **코드를 고쳐야 할 것 같으면 실행 중인 서버에서 바로 고치지 않습니다.** 원인과 고칠 내용을 사용자에게 보고하고 지시를 받습니다.
  - 네 서버가 같은 commit으로 돌아야 결과를 합칠 수 있습니다.
  - 고친다면 커밋하고, 그 commit을 사용자에게 알립니다. push는 사용자가 합니다.
- **결과 파일은 지우지 않습니다.** `runs/v1_4s/`의 `task_*.json`, `warm_start.json`, boosting `<group>.json`이 대상입니다. 다시 돌려야 할 때도 지우기 전에 사용자에게 묻습니다.

## 6. 하지 않는 것

- 다른 실험(`/workspace/boosting_exp` 등)의 프로세스, 결과, 컨테이너 세트를 건드리지 않습니다. 필요하면 사용자에게 먼저 묻습니다.
- 실행 중에 `git pull`, 브랜치 변경, 코드 수정을 하지 않습니다.
- `smoke` 말고는 `--limit`이나 `ABLATION=0`처럼 실험 범위를 줄이는 옵션을 쓰지 않습니다. 사용자가 시킨 경우만 예외입니다.
- 0절의 결정(모델, trial 수, baseline 목록, D, warm start)을 바꾸지 않습니다.
- `git push`를 하지 않습니다. 커밋까지만 하고 사용자에게 알립니다.

## 7. 끝난 뒤

`progress.txt`에 `COMPLETE <server>`가 찍히면 다음을 보고합니다.

- `summary` 결과
- 실패했다가 다시 돌린 스트림
- `progress.txt`에 찍힌 git commit

결과는 사용자가 허락하면 s5090으로 모읍니다. 명령은 [GUIDE_v1_4s.md](GUIDE_v1_4s.md) 5절에 있습니다. 네 서버의 commit이 모두 같은지 확인한 뒤에 합칩니다.
