# boosting2 실험 (b2, ALFWorld와 WebArena-Lite) — 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 스크립트는 `scripts/run_b2.sh`이고, 방법은 `spec_boosting2.md`, 구현은 `ver1/boost2.py`입니다.

## 0. 무엇을, 왜 하나

`spec_boosting2.md`는 ver1을 고친 방법입니다. 달라진 것은 네 가지입니다.

- 모든 demonstration의 모든 step에서 gradient가 가장 큰 step B개를 LLM에 읽힙니다. demonstration 하나를 고르는 단계가 없습니다.
- round마다 feedback을 하나만 받습니다. 형식은 `Situation / Action / Evidence` 세 줄이고, LLM에 모형의 오답도 보여 줍니다.
- 계수는 LLM이 읽지 않은 demonstration에서 line search로 정합니다.
- 계수가 0이면 그 step을 후보에서 빼고 다음 round로 갑니다. 멈추지 않습니다.

재는 것은 spec 6장의 숫자입니다: 남는 loss(6.1), held-out demonstration에서의 비교(6.2), task 성공률(6.3), ablation(6.4).

**구성(config).** 그룹(ALFWorld는 방 4개, WebArena는 사이트)의 boosting 한 벌입니다.

| 이름 | 내용 | 옵션 |
|---|---|---|
| `main` | spec 기본값. round마다 같은 step에 대해 다른 형식(`rule`, `obs`)으로 쓴 feedback의 수치도 기록만 합니다 | `--probes rule,obs` |
| `nofs` | prompt에 demonstration을 넣지 않음 | `--no_fewshot`, 평가는 `--eval_demos none` |
| `nowrong` | LLM에 오답을 보여 주지 않음 | `--no_wrong_action` |
| `stepunit` | 채점 단위를 step으로 | `--score_unit step` |
| `B1` | round마다 step 하나 | `--B 1` |

**arm.** `ver1/evaluate.py`의 이름을 그대로 씁니다: `fewshot` = (i) few-shot만, `context` = (a) feedback을 전부 prompt에, `ens1` = (b) 계수 1, `ens` = (c) 이 방법.

고정된 것: ReAct 형태(`--policy think`), demonstration 3개(D = `pool[:3]`), B = 2, round 10번, task마다 1회, ALFWorld는 Qwen3-8B, WebArena는 Qwen3-32B-AWQ, 둘 다 bf16. 바꾸지 않습니다.

## 1. 이 서버가 맡는 것

서버마다 자기 그룹의 boosting을 직접 돌리고 그 결과로 held-out 비교와 arm을 돌립니다. 다른 서버의 결과를 기다리지 않습니다.

| 서버 | vLLM | 맡는 일 |
|---|---|---|
| `s5090` | 먼저 `alf2`(8B), 그다음 `wa2`(32B, set a b c) | ALFWorld `nofs`: boosting, held-out, `fewshot`과 `ens`. 그 뒤 WebArena shopping, reddit: boosting, held-out, arm 4개 |
| `a3090` | `wa_pairs`: 32B tp2 :8000, :8002 (set a b) | WebArena shopping_admin, gitlab: boosting, held-out, arm 4개 |
| `b3090` | `alf4`: 8B :8004, :8006, :8012, :8014 | ALFWorld `main`: boosting, held-out, arm 4개 |
| `r4090` | `alf2`: 8B :8004, :8006 | ALFWorld `nowrong`, `stepunit`, `B1`: 각각 boosting과 held-out |

- **ALFWorld 서버:** 먼저 이 서버의 boosting을 모두 돌립니다(방을 vLLM 서버에 나눠서). 그 뒤 vLLM 서버마다 worker 하나가 대기열에서 다음 job을 가져갑니다.
  - `heldout:<구성>`: 방마다 D에 없는 demonstration 10개의 step에서 (i)(a)(b)(c)를 비교합니다.
  - `eval:<구성>:<arm>`: 프로세스 6개로 134 task를 나눠 돕니다. b3090의 `ens`와 `ens1`은 task를 반씩(`@0`, `@1`) 나눠 서로 다른 vLLM 서버에서 돕니다.
- **WebArena 서버:** 사이트마다 boosting이 끝나면, 비어 있는 container set이 그 사이트의 다음 arm(`ens`, `ens1`, `context`, `fewshot` 순)을 가져가고 시작 전에 사이트를 복원합니다. held-out 비교는 arm 옆에서 돕니다.
- **다른 서버의 일을 대신 돌리지 않습니다.** 한 그룹의 arm은 같은 서버에서 비교해야 합니다.

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

다음을 확인하고 사용자에게 짧게 보고합니다. 하나라도 어긋나면 멈추고 묻습니다.

1. **코드:** `git pull` 뒤 `git log --oneline -1`을 보고합니다. `git status --short`에 고친 파일이 없어야 합니다.
2. **다른 실험이 돌고 있는지:** `nvidia-smi`와 `ps -eo pid,etime,args | grep -E "vllm|python" | grep -v grep`으로 봅니다.
   - 다른 폴더(`/workspace/boosting_exp` 등)의 실험이 GPU를 쓰고 있으면 **사용자에게 묻기 전에는 GPU를 쓰는 phase를 실행하지 않습니다.**
3. **포트에 떠 있는 서버:** `curl -s localhost:<port>/v1/models`로 :8000, :8002, :8004, :8006, :8012, :8014를 봅니다.
   - **a3090에는 지난 실험의 8B 서버 네 대(`alf4`)가 떠 있을 것입니다.** 이번에는 32B를 써야 하므로 내려야 합니다. 이 실험을 위해 내려도 되는지 사용자에게 한 번 확인한 뒤, **PID를 지정해** `kill -TERM <pid>`로 내립니다.
   - `pkill -f <패턴>`은 쓰지 않습니다. 패턴이 자기 셸의 명령줄과도 맞아서 셸이 같이 죽은 적이 있습니다.
   - b3090과 r4090은 지난 실험의 8B 서버가 그대로 떠 있으면 다시 띄우지 않고 씁니다.
4. **환경:** ALFWorld 서버는 `/workspace/venvs/{jitrl,vllm}`과 `ALFWORLD_DATA`(기본 `/workspace/alfworld_data`), WebArena 서버는 `/workspace/venvs/{webarena,vllm}`과 `third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json`이 있어야 합니다. 없으면 설치하지 말고 무엇이 없는지 보고합니다.
5. **디스크 (WebArena 서버):** `df -h /`를 봅니다. 복원할 때마다 Docker host에 5~12 GB짜리 backup container(`<site>_<set>_before_restore_<id>`)가 남습니다. 이 서버의 job 8개면 약 70 GB입니다. 여유가 100 GB 미만이면 시작하지 않고 보고합니다. backup을 지울지는 사용자가 정합니다.

## 3. 실행 순서

`<server>`는 1절의 이름입니다. 각 단계가 성공했을 때만 다음으로 갑니다.

```bash
scripts/run_b2.sh <server> smoke_offline   # GPU 없이 1~2분. "smoke_offline done"
scripts/run_b2.sh <server> serve           # 이 서버의 vLLM(bf16). 이미 떠 있으면 건너뜁니다
scripts/run_b2.sh <server> check           # 마지막 줄이 "check passed"
scripts/run_b2.sh <server> smoke           # 실제 vLLM으로 몇 분. "smoke ok"
setsid nohup scripts/run_b2.sh <server> all > logs/<server>_b2.out 2>&1 &
```

- **`serve`가 "port ... serves ..."로 멈추면:** 그 포트에 다른 모델이 떠 있는 것입니다. 2절 3번대로 내린 뒤 다시 실행합니다.
- **`check`가 확인하는 것:** 포트마다 맞는 모델이 떠 있는지, bf16인지, KV cache가 32,768 token 이상인지, 데이터 파일의 sha256, ALFWorld 게임이 열리는지(ALFWorld 서버), 사이트 URL·복원 연결·디스크(WebArena 서버)입니다.
- **`smoke`가 하는 것:** 그룹 하나의 단계 0(round 없이 loss만)과 `fewshot` task 하나입니다. WebArena 서버에서는 마지막 set의 첫 사이트를 한 번 복원합니다.
- **`all`은 서버에서 한 번에 하나만 실행합니다.** 시작할 때 이전 실행의 job 점유 기록(`logs/b2/<server>/*_claims`)을 지우기 때문입니다.
- **재시작:** 끝난 boosting, 끝난 task, 끝난 job은 건너뜁니다. 멈췄으면 같은 `all` 명령을 다시 실행합니다.
- **실행 중에는 `scripts/run_b2.sh`를 고치지 않습니다.** bash는 스크립트를 읽어 가며 실행합니다.
- s5090만 `STAGE=alf`(기본)와 `STAGE=web`을 차례로 실행합니다. 다른 서버는 `STAGE`를 주지 않습니다.

## 4. 지켜보기와 보고

```bash
scripts/run_b2.sh <server> status         # job별 진행 (boosting은 그룹별 round, 평가는 끝난 task 수)
tail -n 30 logs/b2/<server>/progress.txt  # 시작, 끝, 실패 기록
scripts/run_b2.sh <server> summary        # boosting, held-out, 성공률 표
```

- **보고는 한국어로, 시각은 KST로 씁니다.** 지금 시각, job별 진행, 지난 보고 이후의 속도, 그 속도로 계산한 예상 종료 시각을 적습니다. 로그의 시각은 서버 시계(UTC일 수 있음)입니다.
- **boosting과 held-out이 끝나면 그 숫자를 먼저 보고합니다.** `summary`의 첫 두 표입니다. task 실행은 그대로 계속 둡니다.
- **처음 1시간 안에 boosting 하나와 평가 task 몇 개의 시간을 재서 예상 종료 시각을 보고합니다.** 6절의 예상은 어림값입니다.
- **중간 결과로 결론을 내리지 않습니다.** 쉬운 task가 먼저 끝납니다.

## 5. 결과를 읽을 때 알아야 할 것

고장이 아니므로 고치려 하지 말고 숫자를 그대로 보고합니다.

- **채택된 feedback이 0개인 그룹이 있을 수 있습니다.** 그 그룹의 `ens`는 `fewshot`과 같아집니다. 이것도 결과입니다.
- **전체 평균 loss는 오를 수 있습니다.** 보장되는 것은 채점용 demonstration의 loss가 늘지 않는다는 것뿐입니다(spec 5장). s5090의 `nofs` bedroom에서 채택 뒤 전체 평균이 31.4에서 34.6으로 올랐습니다.
- **같은 step이 여러 round에 다시 뽑힐 수 있습니다.** 채택된 round의 step은 후보에서 빠지지 않기 때문입니다(spec 3.5).
- **loss가 20~30으로 큽니다.** ReAct 형태에서는 thought 뒤의 action 확률이 한쪽으로 몰립니다.
- **`check` 값이 양수일 때만 계수가 0보다 큽니다.** `summary`가 `GUARANTEE BROKEN`을 찍으면 그대로 보고합니다(코드 문제입니다).
- **같은 구성을 다시 돌려도 숫자가 조금 다를 수 있습니다.** vLLM의 계산 순서 차이입니다. 같은 방법도 134 task 중 ±4개쯤 흔들립니다.

## 6. 예상 시간

어림값입니다. 지난 실험(`v1r_4s`, `v1x`)의 실측에서 계산했습니다.

| 서버 | 예상 |
|---|---|
| `b3090` | boosting 20~40분, 그 뒤 job 7개. 전체 6~7시간 |
| `a3090` | 사이트별 boosting 20~40분, arm 8개. 전체 5~6시간 |
| `r4090` | boosting 세 벌 30~60분, held-out 세 개. 전체 4~5시간 |
| `s5090` | ALFWorld 약 2시간, WebArena 4~5시간 |

- 채택된 feedback이 많으면 `ens`와 `ens1`이 길어집니다(step마다 prompt가 feedback 수 + 1개).
- 서버 전체가 12시간을 넘길 것 같으면 그때의 `status`와 함께 사용자에게 알립니다.

## 7. 실패했을 때

- **job 하나가 실패하면 그 job만 멈추고 나머지는 계속 돕니다.** `progress.txt`의 `FAILED` 줄이 가리키는 로그를 읽고 원인을 보고합니다.
- **boosting이 실패하면 그 구성(사이트)의 job은 시작하지 않습니다.**
- **WebArena:** Playwright가 "Execution context was destroyed"로 죽거나 응답 없이 멈춘 적이 있습니다. 멈춘 프로세스는 PID로 내리고 같은 `all` 명령을 다시 실행합니다. 끝난 task는 건너뜁니다.
- **복원이 "No space left on device"로 실패하면** 2절 5번의 backup이 쌓인 것입니다. 멈추고 보고합니다.
- **환경 문제(vLLM이 죽음, 디스크)는 고친 뒤 같은 `all` 명령을 다시 실행합니다.**
- **코드를 고쳐야 할 것 같으면 고치지 않고 보고합니다.** 네 서버가 같은 commit으로 돌아야 결과를 합칠 수 있습니다.
- **결과 파일은 지우지 않습니다.** 다시 돌려야 할 때도 지우기 전에 사용자에게 묻습니다.

## 8. 하지 않는 것

- 다른 실험의 프로세스와 결과(`/workspace/boosting_exp`, `runs/v1*`, `data/v1*_boost`)를 건드리지 않습니다.
- 다른 사용자의 container를 건드리지 않습니다. host는 여러 사람이 씁니다.
- 1절 표에 없는 구성을 돌리지 않습니다. `--limit`처럼 범위를 줄이는 옵션도 `smoke` 밖에서는 쓰지 않습니다.
- 실행 중에 `git pull`, 브랜치 변경, 코드 수정을 하지 않습니다.
- `git push`를 하지 않습니다. 커밋도 사용자가 시킬 때만 합니다.

## 9. 끝난 뒤

`progress.txt`에 `COMPLETE <server>`가 찍히면 다음을 합니다.

```bash
scripts/run_b2.sh <server> summary
scripts/run_b2.sh <server> export    # data/b2_boost/<alf|web>/<구성>/ 와 docs/results/b2_<server>.json 을 씁니다
```

- **`export`가 쓴 파일을 사용자에게 알리고, 커밋할지 묻습니다.** 이 두 가지만 커밋 대상입니다. `runs/`는 커밋하지 않습니다.
  - `main`에 바로 커밋합니다. 서버마다 파일 이름이 달라 충돌하지 않습니다.
  - 커밋 메시지에 Claude 관련 trailer를 넣지 않습니다.
- **함께 보고할 것:** `summary` 결과, 실패했다가 다시 돌린 job, `progress.txt`에 찍힌 git commit, 시작과 끝 시각(KST).
- 일부만 끝난 상태에서 사용자가 중간 결과를 요청하면 `export`를 그대로 실행해도 됩니다. 끝나지 않은 arm은 `complete: false`로 표시됩니다.

네 서버의 파일이 모이면 s5090에서 spec 6.1~6.4의 표를 하나로 만듭니다. ver1과의 비교(6.2절의 (d))는 이미 있는 결과(`data/v1r_boost`, `v1r_4s`와 `v1x`의 `ens`)를 옮겨 적습니다. round 수가 달라 forward 예산은 같지 않습니다.
