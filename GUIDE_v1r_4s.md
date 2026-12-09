# ver1·JitRL ReAct 방식 재실험 runbook (Claude Code용)

이 문서는 s5090, a3090, b3090, r4090에서 `git pull`한 뒤 Claude Code가 이 실험을 시작하고 지켜보는 순서입니다.
이전 실험(생각 없이 action에 점수를 매기는 방식)의 runbook은 [GUIDE_v1_4s_agent.md](GUIDE_v1_4s_agent.md), 데이터 규칙은
[GUIDE_DEMOS.md](GUIDE_DEMOS.md), 방법론은 [spec_ver1.md](spec_ver1.md)에 있습니다. 내용이 다르면 이 문서와
`scripts/run_v1r_4s.sh`가 맞습니다.

**사용자에게 하는 설명과 진행 보고는 한국어로 합니다. 시간은 KST로 적고, 남은 시간(ETA)을 계산해서 붙입니다.**

## 0. 무엇을, 왜 다시 돌리나

이전 실험에서 ver1과 JitRL만 성공률이 낮았습니다(ALFWorld: ver1 `ens` 44.0%, JitRL 21.6%, ReAct 53.7%).
확인 실험(Qwen3-8B, ALFWorld 40 task)에서 원인은 "생각을 쓰지 않고 바로 action에 점수를 매긴 것"으로 나왔습니다.
같은 모델이 생각을 한 번 쓰고 고르면 7/40이 20~23/40이 됩니다. ReAct, AWM, ACE, ReasoningBank는 처음부터 생각을 쓰는
ReAct actor로 돌았습니다. 그래서 **ver1과 JitRL만 ReAct 방식으로 바꿔 다시 돌립니다.** 나머지 4개 baseline은 다시 돌리지
않고 `runs/v1_4s`의 결과를 그대로 씁니다.

### ReAct 방식이 뜻하는 것 (`--policy think`, [boost/think.py](boost/think.py))

- prompt는 ReAct baseline의 actor prompt와 같습니다. 노트가 없으면 글자 하나까지 같습니다. 노트는 마지막 지시문 바로 앞에 넣습니다.
- 모델이 생각을 한 번 씁니다(T = 0). 그 생각 뒤에서 각 action의 확률을 정확히 읽습니다. 여러 번 뽑아 투표하지 않습니다.
- action 후보:
  - ALFWorld는 admissible command 전부입니다.
  - WebArena는 모델이 생각 뒤에 쓴 action, 같은 자리에서 5번 뽑은 action(T = 0.7), 그리고 노트를 넣은 prompt가 각자 쓴 action입니다.
- WebArena의 "최근 생각"(ReAct actor가 prompt에 넣는 앞 step의 생각 5개)은 노트 없는 모델의 생각으로 통일합니다.
- 부스팅 절차(d\*, A, 노트 후보 5개, held-out check, α 이분법, T = 5)는 spec_ver1 그대로입니다.
- spec_ver1 6.2의 stage 1 보고(검증용 demonstration에서 노트별 효과)는 **기본 실행에서 뺐습니다.**
  - ReAct 방식에서는 검증 step마다 노트 수만큼 생각을 다시 써야 해서, ALFWorld 평가 전체보다 일이 많습니다(611 step × (2 + 노트 수)).
  - 필요하면 사용자가 시킬 때 s5090에서 `alf_stage1`, `web_stage1` phase로 따로 돌립니다. 성공률 표에는 영향이 없습니다.
- JitRL은 `score(a) = log p(a) + w·Ã`의 p만 위 방식의 확률로 바뀝니다. 메모리, judge, warm start는 그대로입니다.

### 바꾸지 않는 결정

아래는 이전 실험에서 사용자가 정한 것입니다. 다시 묻거나 바꾸지 않습니다.

| 항목 | 결정 |
|---|---|
| 방법 | spec_ver1, K = 3, arm 4개(`fewshot`, `context`, `ens1`, `ens`). few-shot을 뺀 ablation(`nofs`)은 이번에는 돌리지 않습니다 |
| 시도 횟수 | test task마다 **1회**(seed = `plan seed + index*101 + 1`) |
| 모델 | WebArena-Lite: Qwen3-32B-AWQ, **bf16**. ALFWorld: **Qwen3-8B**(bf16) |
| D | 그룹마다 `pool[:3]`. JitRL은 첫 test task 전에 D로 메모리를 채웁니다(warm start) |
| judge | JitRL의 step judge는 actor와 같은 모델입니다 |
| 데이터 | `data/alfworld_room_demos.json`, `data/webarena_demos.json`. 다시 만들거나 고치지 않습니다 |
| 결과 폴더 | `runs/v1r_4s`, 로그 `logs/v1r_4s/<server>`. 이전 실험의 `runs/v1_4s`는 건드리지 않습니다 |

## 1. 이 서버가 맡는 것

먼저 서버 이름을 확인합니다(`hostname`, GPU 종류와 수 `nvidia-smi -L`). 모르면 사용자에게 묻습니다.

표의 약자: E = `ens`, E1 = `ens1`, C = `context`, F = `fewshot`, J = JitRL.

### 지금 돌릴 것 (2026-12-09 분담)

| server | GPU / vLLM 모드 | 이 서버의 job | vLLM 배치 | 예상 |
|---|---|---|---|---|
| `a3090` | 3090 × 4, `wa_pairs`: 32B tp2 :8000, :8002 | shopping_admin **E1** + gitlab **C**, **F** | E1은 :8000 혼자, C와 F는 :8002 | 약 3.5~4.5시간 |
| `b3090` | 3090 × 4, `wa_pairs` | gitlab **E1** + shopping_admin **C**, **F** | E1은 :8000 혼자, C와 F는 :8002 | 약 3.5~4.5시간 |
| `r4090` | 4090 × 2, `alf2`: 8B :8004, :8006 | ALFWorld **E**, **E1** (134 task × 2) | arm마다 6개 프로세스 | 약 3~5시간 |
| `s5090` | 5090 × 2, `wa2`: 32B :8000, :8002 | shopping_admin **E** + gitlab **E** | E 하나에 vLLM 한 대씩 | 약 4~4.5시간 (09:47 KST 시작) |

- 이 분담은 `scripts/run_v1r_4s.sh`의 `case "$SERVER:$STAGE"`에 들어 있습니다. 서버 인자만 맞게 주면 됩니다.
- job과 vLLM 포트의 짝도 스크립트(`JOB_PORT`)에 들어 있습니다. 따로 지정하지 않습니다.
- **한 서버가 늦어도 다른 서버에서 같은 job을 임의로 돌리지 않습니다.** 같은 job이 두 번 돌면 결과가 겹칩니다. 사용자에게 보고합니다.

### 이미 끝난 것 (s5090, 다시 돌리지 않습니다)

- **부스팅:** ALFWorld 방 4개와 WebArena site 4개. 결과는 `data/v1r_boost/{alf_K3,web_K3}/<그룹>.json`에 있고 git으로 받습니다.
  - 모든 서버의 arm이 이 폴더를 읽습니다. 그래서 한 그룹의 arm을 여러 서버가 나눠 돌릴 수 있습니다.
  - s5090 말고는 부스팅을 돌리지 않습니다. `check`가 이 파일이 있는지 확인합니다. 없으면 `git pull`을 먼저 합니다.
  - 채택된 노트 수: kitchen 5, bathroom 5, bedroom 2, living_room 2 / reddit 5, shopping 2, shopping_admin 2, gitlab 2.
- **ALFWorld:** C, F, J (각 134 task).
- **WebArena:** reddit과 shopping의 J, E, E1, C, F. shopping_admin과 gitlab의 J.
- s5090의 Claude Code는 `STAGE=alf`와 부스팅을 다시 실행하지 않습니다.

### 왜 이렇게 나눴나

- **끝나는 시각은 가장 긴 job 하나가 정합니다.** job 하나는 쪼갤 수 없기 때문입니다.
  - WebArena는 task가 사이트 상태를 바꾸므로, 한 arm의 task들은 컨테이너 세트 하나에서 차례로 돕니다. baseline도 그렇게 돌았습니다.
- **가장 긴 job은 shopping_admin과 gitlab의 E입니다.** 노트가 2개라 step마다 생각을 3번 쓰고, 두 site는 task가 깁니다(task당 18~22 step).
  - 다른 job과 같이 돌 때 s5090 기준으로 E 하나가 약 7시간입니다. 그래서 가장 빠른 s5090이 둘 다 맡고, E 하나가 vLLM 한 대를 혼자 씁니다.
- **그다음으로 긴 E1은 3090 서버가 하나씩 맡습니다.** E1이 vLLM 한 대(:8000)를 혼자 쓰고, 가벼운 C와 F가 다른 한 대(:8002)를 같이 씁니다.
- **두 3090 서버의 일의 양은 거의 같습니다**(s5090 기준 합계 10.6시간과 10.5시간).
- **r4090은 ALFWorld만 맡습니다.** GPU 2장에 8B 두 대나 32B 한 대(tp2) 중 하나만 올릴 수 있고, 지금 8B를 올릴 수 있는 서버는 r4090뿐입니다.
  - E와 E1은 노트 하나마다 생각을 한 번 더 쓰므로, 노트가 5개인 방에서 E는 F의 약 6배 일을 합니다.
  - r4090에는 WebArena 컨테이너 세트(a, b)가 있지만 이번에는 쓰지 않습니다. WebArena job은 모두 처음부터 다른 서버에서 돌고 있어서, ALFWorld가 먼저 끝나도 넘겨받을 job이 없습니다. 끝나면 사용자에게 보고합니다.

### 측정값 (s5090, 2026-12-09)

ALFWorld(8B)는 20개 프로세스가 같이 돌 때의 값입니다.

| 항목 | 값 |
|---|---|
| ALFWorld 부스팅 | kitchen 25분, bathroom 13분, bedroom 2.5분, living_room 4분 |
| F | 12.0 s/step, task당 약 3.5분 |
| C | 15.2 s/step, task당 약 5.5분 |
| E, E1 | 17.6~19.3 s/step, task당 약 6~7분 |
| J | 15~17.5 s/step, task당 약 3~4.5분 |

WebArena(32B 2대)는 8개 job이 같이 돌 때의 값입니다. 3090 서버에서는 같이 도는 job이 3개뿐이라 step은 이보다 빠를 수 있습니다.

| job | step/task | s/step | task당 | job 전체 |
|---|---|---|---|---|
| shopping F / C / E1 / E | 11~13 | 11.6 / 15.6 / 20.5 / 30.7 | 2.4 / 2.8 / 3.6 / 6.4분 | 1.8 / 2.1 / 2.7 / 4.8시간 |
| reddit F / C / E1 / E(노트 5개) | 18~20 | 14.2 / 14.9 / 18.4 / 32.4 | 4.8 / 4.9 / 5.5 / 9.9분 | 1.5 / 1.5 / 1.7 / 3.1시간 |
| shopping_admin J | 17.9 | 29.4 | 8.7분 | 5.0시간 |
| gitlab J | 22.0 | 29.2 | 10.7분 | 4.8시간 |

- 위 값으로 계산한 job 하나의 시간(s5090, 다른 job과 같이 돌 때): shopping_admin은 F 2.8, C 3.3, E1 4.2, E 6.7시간. gitlab은 F 2.9, C 3.5, E1 4.4, E 7.0시간.
- **3090 서버는 첫 1시간에 꼭 다시 잽니다.** 표의 예상은 3090 tp2가 5090보다 1.3배 느리다고 가정한 값입니다.

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

다음을 모두 확인하고 결과를 사용자에게 짧게 보고합니다. 하나라도 어긋나면 멈추고 묻습니다.

1. **코드:**
   - `git pull` 뒤 `git log --oneline -1`을 사용자에게 보고합니다. 네 서버가 같은 commit이어야 합니다.
   - `git status --short`. 고친 파일이 없어야 합니다.
   - `ls data/v1r_boost/alf_K3 data/v1r_boost/web_K3`. ALFWorld는 방 4개, WebArena는 site 4개의 `.json`이 있어야 합니다.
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
4. **포트에 이미 떠 있는 서버:** :8000, :8002(32B), :8004, :8006(8B, r4090)
   - `curl -s localhost:<port>/v1/models`로 확인합니다.
   - **`serve`는 포트에 이미 무언가 떠 있으면 새로 띄우지 않고 건너뜁니다.** 이전 실험이 띄운 서버가 같은 모델·bf16이면 그대로 써도 됩니다(`check`가 확인합니다).
   - 다른 실험의 서버가 떠 있으면 사용자에게 내려도 되는지 묻습니다. 허락받은 뒤 **PID를 지정해** `kill -TERM <pid>`로 내립니다.
   - `pkill -f <패턴>`은 쓰지 않습니다. 패턴이 자기 셸의 명령줄과도 맞아서 셸이 같이 죽은 적이 있습니다.
5. **디스크(WebArena 서버):** `df -h /`로 남은 공간을 보고합니다.
   - 사이트를 복원할 때마다 이전 컨테이너가 host에 백업(`<site>_<set>_before_restore_<id>`)으로 남아서 공간이 계속 줄어듭니다.
   - 3090 서버의 몫은 복원을 4번(`smoke` 1번, job마다 1번) 합니다. 한 번에 5~12 GB가 남습니다. **남은 공간이 100 GB보다 적으면 시작하지 말고 사용자에게 알립니다.**
   - 2026-12-09 s5090에서 host 디스크가 가득 차 복원이 실패했습니다(백업 161개, 935 GB).
   - 백업을 지울지는 사용자가 정합니다. 지우라고 하면 이름에 `_before_restore_`가 있고 멈춰 있는(exited) 컨테이너만 host에서 `docker rm`으로 지웁니다. `-f`는 쓰지 않습니다. 실행 중인 사이트 컨테이너와 다른 사람의 컨테이너는 건드리지 않습니다.
6. **환경:**
   - `/workspace/venvs/{jitrl,vllm}`이 있어야 합니다. WebArena 서버(s5090, a3090, b3090)는 `/workspace/venvs/webarena`도 필요합니다.
   - r4090은 `ALFWORLD_DATA`(기본 `/workspace/alfworld_data`)가 필요합니다.
   - WebArena 서버는 1절 표의 site 컨테이너가 세트마다 떠 있어야 합니다. `check`가 주소를 하나씩 확인하고, 내려가 있으면 `DOWN`을 냅니다.
   - 이번에는 임베딩 서버(:8010)가 필요 없습니다. 떠 있어도 그대로 둡니다.

## 3. 실행 순서

`<server>`는 1절의 이름입니다. 각 단계가 성공했을 때만 다음 단계로 갑니다.

```bash
scripts/run_v1r_4s.sh <server> smoke_offline   # GPU·vLLM·사이트 없이 약 3분. "smoke_offline done"이 나와야 합니다
scripts/run_v1r_4s.sh <server> serve           # vLLM(bf16). 이미 떠 있으면 건너뜁니다
scripts/run_v1r_4s.sh <server> check           # 마지막 줄이 "check passed"여야 합니다
scripts/run_v1r_4s.sh <server> smoke           # 실제 vLLM으로 1 task. 결과는 runs/v1r_4s_smoke(본 실험과 분리)
setsid nohup scripts/run_v1r_4s.sh <server> all > logs/<server>_v1r_4s.out 2>&1 &
```

- **`smoke_offline`은 언제 돌려도 됩니다.** 나머지는 2절 3–5번을 통과한 뒤에만 실행합니다.
- **`check`가 `MISSING data/v1r_boost/...`를 내면:** `git pull`이 안 됐거나 s5090의 부스팅이 아직 push되지 않은 것입니다. 사용자에게 알립니다. 직접 부스팅을 돌리지 않습니다.
- **`check`가 `SMALL ... KV cache`를 내면(r4090):** 8B 서버 하나에 KV가 32,768 token보다 적게 잡힌 것입니다.
  - 8B 서버를 PID로 내린 뒤 `ALF_TP=2 scripts/run_v1r_4s.sh r4090 serve`로 다시 띄웁니다(GPU 2장에 8B 하나, :8004).
  - **그 뒤 모든 명령에 `ALF_TP=2`를 붙입니다.**
- **`check`가 bf16이 아니라고 하면:** 멈추고 보고합니다. float16 AWQ는 긴 WebArena 페이지에서 inf/NaN logprob(HTTP 400)을 냅니다.
- **WebArena 사이트가 `DOWN`이면:** 컨테이너 상태를 보고하고 사용자 지시를 기다립니다.
  - `all`은 job마다 사이트를 복원합니다(`site_restore.py --execute`). 같은 세트를 다른 실험이 쓰고 있지 않은지 반드시 먼저 확인합니다.
- **`all`이 하는 일:**
  - `check`를 하고 이 서버 몫을 돌립니다.
  - **WebArena:** site마다 빈 세트가 다음 job을 가져갑니다. 순서는 스크립트의 `WEB_JOBS`에 적힌 대로입니다. 3090 서버는 job 3개가 처음부터 같이 돕니다.
  - `progress.txt`의 `start web <job> <site> set <세트> :<포트>` 줄에서 포트가 1절 표와 같은지 확인합니다(E1은 :8000, C와 F는 :8002).
  - **ALFWorld(r4090):** E와 E1을 각각 6개 프로세스로 나눠 돌립니다(`ALF_SHARDS`).
  - **`web_eval`(또는 `web`, `all`)은 서버에서 한 번에 하나만 실행합니다.** 시작할 때 이전 실행의 job 점유 기록(`logs/v1r_4s/<server>/web_claims`)을 지우기 때문에, 두 개를 동시에 돌리면 같은 job이 두 번 돕니다.
  - **재시작:** 모든 단계는 끝난 파일을 건너뜁니다. 같은 명령을 다시 실행하면 이어서 돕니다.
- **`tmux`가 없는 서버가 있습니다.** 위처럼 `setsid nohup`으로 띄우면 됩니다.

## 4. 지켜보기와 보고

```bash
scripts/run_v1r_4s.sh <server> status         # job별 끝난 task 수 / 목표 수
tail -n 30 logs/v1r_4s/<server>/progress.txt  # 시작·끝·실패·복원 기록(phase 줄에 git commit)
scripts/run_v1r_4s.sh <server> summary        # 지금까지의 성공률 표
```

- **보고 형식:** 한국어로 씁니다.
  - 지금 시각(KST)
  - job별 진행 수(`status` 그대로)
  - 지난 보고 이후의 처리 속도(task/시간)
  - 그 속도로 계산한 남은 시간과 끝날 예상 시각(KST)
- **처음 30–60분에는 task당 시간을 재서** 예상 시간을 다시 계산해 보고합니다. 예상은 6절에 있습니다.
- **결과 해석:** 성공률은 다른 서버 결과와 합쳐야 의미가 있습니다. 중간 결과로 결론을 내리지 않습니다.
- **같이 보고할 것:**
  - arm 결과 파일의 `n_changed`(ALFWorld) 또는 step의 `changed`(WebArena): 노트가 action을 바꾼 step 수입니다.
  - JitRL 결과 파일 step의 `changed`: 메모리가 action을 바꾼 step 수입니다. 5절의 주의점 때문에 꼭 적습니다.

## 5. 결과를 읽을 때 알아야 할 것

생각을 쓴 뒤의 action 확률은 거의 한 action에 몰립니다. 이 때문에 다음 일이 생깁니다. 고장이 아니므로 고치려 하지 말고, 숫자를 그대로 보고합니다.

- **부스팅의 시작 손실이 매우 큽니다(ALFWorld 20~30).** 생각이 expert와 다른 action으로 끝나면 expert action의 확률이 0에 가깝기 때문입니다.
- **계수 α가 0.4~0.6 근처에서 정해지는 일이 많습니다.** 한쪽으로 몰린 두 분포를 섞으면 α = 0.5 부근에서 선택이 뒤집히기 때문입니다.
- **노트가 expert와 맞는 step을 늘리지 않아도 채택될 수 있습니다.** 부스팅 기록의 후보마다 `greedy`(`fixed` = 노트로 expert와 맞게 된 step 수, `broke` = 반대)가 남습니다.
- **ALFWorld에서 모델이 할 수 없는 action을 쓰는 step이 약 8% 있습니다**(예: shelf 3 앞에서 `go to shelf 3`).
  - ReAct baseline은 그럴 때 글자가 가장 비슷한 admissible command를 실행합니다. ver1과 JitRL은 admissible command 안에서 확률을 다시 나눠 1등을 실행합니다.
  - 그래서 `fewshot`(노트 없음)도 ReAct baseline과 그 step에서 다른 action을 할 수 있습니다. spec_ver1 3.2(후보 집합 위의 분포)를 따른 것입니다.
- **JitRL은 메모리가 action을 거의 바꾸지 못합니다.** 1등 action의 확률이 0.99를 넘으면 `w·Ã`(최대 ±1.5)로는 순위가 뒤집히지 않습니다. s5090의 ALFWorld 134 task에서는 2,637 step 중 32번(1.2%) 바뀌었습니다. 이 방식의 JitRL은 사실상 T = 0의 ReAct입니다.
- **노트를 채택한 라운드에서 D 전체의 평균 손실이 오를 수 있습니다**(gitlab 2라운드 7.42 → 8.30, reddit 3라운드 18.91 → 19.10). 채택은 d\*를 뺀 demonstration에서만 판단하기 때문입니다.
- **참고용 s5090 ALFWorld 결과(134 task):** F 56.0%, C 57.5%, J 57.5%. 이전 방식에서는 ver1 `ens` 44.0%, JitRL 21.6%, ReAct 53.7%였습니다.

## 6. 예상 시간

1절 표의 예상을 씁니다(a3090, b3090 약 3.5~4.5시간, r4090 약 3~5시간, s5090 약 4~4.5시간). s5090의 측정값으로 계산한 값입니다. 3090 tp2는 5090보다 1.3배, 4090은 1.3배 느리다고 가정했습니다. 첫 1시간의 실측으로 다시 계산해 보고합니다.

- **3090 서버에서 가장 긴 job은 E1입니다**(shopping_admin 35 task, gitlab 30 task). E1의 task당 시간이 7분을 넘으면 예상보다 늦는 것입니다.
- **r4090에서 가장 긴 것은 E의 kitchen task입니다**(77개, 노트 5개).

## 7. 실패했을 때

- **job 하나가 실패하면 그 줄만 멈춥니다.** ALFWorld는 그 프로세스, WebArena는 그 세트입니다. 나머지는 계속 돕니다.
  - `progress.txt`의 `FAILED <name>` 줄이 가리키는 `logs/v1r_4s/<server>/<name>.log`를 읽고 원인을 보고합니다.
- **`FAILED restore ...`이고 로그에 `No space left on device`가 있으면:** host 디스크가 찬 것입니다. 다시 시도하지 말고 `df -h /`와 함께 사용자에게 알립니다.
- **job이 `Execution context was destroyed`(Playwright)로 죽으면:** 페이지가 넘어가는 순간에 생긴 브라우저 오류입니다. 코드 문제가 아닙니다. `all`이 끝난 뒤 같은 명령을 다시 실행하면 그 job만 이어서 돕니다(복원 뒤 남은 task).
- **환경 문제는 고친 뒤 같은 명령을 다시 실행합니다.** vLLM이 죽었거나 사이트가 내려간 경우입니다. 다시 실행하면 끝난 task는 건너뜁니다.
- **코드를 고쳐야 할 것 같으면 실행 중인 서버에서 바로 고치지 않습니다.** 원인과 고칠 내용을 사용자에게 보고하고 지시를 받습니다. 네 서버가 같은 commit으로 돌아야 결과를 합칠 수 있습니다.
- **결과 파일은 지우지 않습니다.** `runs/v1r_4s/`의 `task_*.json`, `warm_start.json`과 `data/v1r_boost/`의 `.json`이 대상입니다. 다시 돌려야 할 때도 지우기 전에 사용자에게 묻습니다.

## 8. 하지 않는 것

- 다른 실험(`/workspace/boosting_exp` 등)의 프로세스, 결과, 컨테이너 세트를 건드리지 않습니다. 필요하면 사용자에게 먼저 묻습니다.
- 이전 실험의 결과(`runs/v1_4s`)와 스크립트(`scripts/run_v1_4s.sh`)를 건드리지 않습니다.
- 실행 중에 `git pull`, 브랜치 변경, 코드 수정을 하지 않습니다.
- s5090 말고는 부스팅(`alf_boost`, `web_boost`)을 돌리지 않습니다. `data/v1r_boost/`의 파일을 고치지 않습니다.
- `smoke` 말고는 `--limit`처럼 실험 범위를 줄이는 옵션을 쓰지 않습니다. 사용자가 시킨 경우만 예외입니다.
- 0절의 결정을 바꾸지 않습니다.
- `git push`를 하지 않습니다. 커밋도 사용자가 시킬 때만 합니다.

## 9. 끝난 뒤

`progress.txt`에 `COMPLETE <server>`가 찍히면 다음을 보고합니다.

- `summary` 결과
- 실패했다가 다시 돌린 job
- `progress.txt`에 찍힌 git commit
- 4절의 "같이 보고할 것" 두 가지

s5090의 `progress.txt`에는 `91930b4, uncommitted changes`가 찍혀 있습니다. s5090은 이 실험의 코드를 커밋하기 전에 돌렸기 때문입니다. 그 코드가 그대로 커밋됐으므로 다른 서버의 commit과 같은 코드로 봅니다.

결과는 사용자가 허락하면 s5090으로 모읍니다. 폴더 이름이 arm·site·방으로 나뉘어 있어서 `runs/v1r_4s`를 그대로 합치면 됩니다(`rsync -a`). 네 서버의 commit이 모두 같은지 확인한 뒤에 합칩니다.

합친 뒤의 표는 다음으로 만듭니다. 비교 대상인 ReAct, AWM, ACE, ReasoningBank는 `runs/v1_4s`의 것입니다.

```bash
python analysis/summarize.py ver1 runs/v1r_4s/alf_K3/eval      # ALFWorld arm 4개
python analysis/summarize.py ver1 runs/v1r_4s/web_K3/eval      # WebArena arm 4개
python analysis/summarize.py ver1 runs/v1r_4s/alf_base_K3      # ALFWorld JitRL
python analysis/summarize.py ver1 runs/v1r_4s/web_base_K3      # WebArena JitRL
python analysis/summarize.py ver1 runs/v1_4s/alf_base_K3       # 이전 실험의 baseline (ALFWorld)
python analysis/summarize.py ver1 runs/v1_4s/web_base_K3       # 이전 실험의 baseline (WebArena)
```
