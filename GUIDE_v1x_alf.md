# ver1 원인 확인 실험 (v1x, ALFWorld) — 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 스크립트는 `scripts/run_v1x_alf.sh`입니다.

## 0. 무엇을, 왜 하나

ReAct 방식 재실험(`v1r_4s`)에서 ver1의 `ens`가 노트 없는 `fewshot`을 넘지 못했습니다(ALFWorld 52.24% 대 55.97%). 원인 후보 네 가지를 켜고 끄며 전부 조합해(2 × 2 × 2 × 2 = 16가지) 어느 것이 원인인지 봅니다.

| 기호 | 요인 | 끔 | 켬 | 옵션 |
|---|---|---|---|---|
| A | 프롬프트의 few-shot | `fs` (넣음) | `nofs` (뺌) | `boost.py --no_fewshot`, `evaluate.py --eval_demos none` |
| B | 확률의 바닥 | `b0` | `b1` | `boost.py --smooth 0.05` |
| C | 채택 기준 | `c0` (loss 감소만) | `c1` (+ 고친 step > 망친 step) | `boost.py --adopt fix` |
| D | 계수의 합 | `d0` | `d1` (Σα ≤ 1) | `evaluate.py --alpha_sum_cap 1` |

- **config = `<A>_<B><C>`** (예: `nofs_b1c0`). 방 4개의 부스팅 한 벌입니다. 8가지입니다.
- **case = `<config>_<D>`** (예: `nofs_b1c0_d1`). 그 부스팅으로 `ens`를 134 task에 돌린 것입니다. 16가지입니다.
- **`fs_b0c0`은 이미 있습니다.** 부스팅은 `data/v1r_boost/alf_K3`이고, `fs_b0c0_d0`은 r4090이 끝낸 `runs/v1r_4s/alf_K3/eval/ens`입니다. 다시 돌리지 않습니다.
- **base 두 가지도 돌립니다.** 노트 없는 `fewshot` arm입니다.
  - `base_fs`: few-shot을 넣은 base입니다. **네 서버가 모두 돌립니다.** 같은 방법을 네 번 돌려 한 번 돌린 결과가 얼마나 흔들리는지, 서버끼리 같은 값이 나오는지 봅니다.
  - `base_nofs`: few-shot을 뺀 base입니다. a3090만 돌립니다.

고정된 것: ALFWorld만, Qwen3-8B bf16, `--policy think`, K = 3, D = `pool[:3]`, task마다 1회, ε = 0.05. 바꾸지 않습니다.

## 1. 이 서버가 맡는 것

서버마다 자기 config의 부스팅을 직접 돌리고, 그 부스팅의 `d0`과 `d1`을 모두 평가합니다. 다른 서버의 결과를 기다리지 않습니다.

| 서버 | vLLM (8B) | 부스팅하는 config | 평가 (`ens` 134 task씩) | base |
|---|---|---|---|---|
| `s5090` | `alf2`: :8004, :8006 | `fs_b1c0`, `fs_b0c1` | 4개 | `base_fs` |
| `a3090` | `alf4`: :8004, :8006, :8012, :8014 | `fs_b1c1`, `nofs_b0c0` | 4개 | `base_fs`, `base_nofs` |
| `b3090` | `alf4` | `nofs_b1c0`, `nofs_b0c1` | 4개 | `base_fs` |
| `r4090` | `alf2`: :8004, :8006 | `nofs_b1c1` | 3개 (`fs_b0c0_d1` 포함) | `base_fs` |

- **vLLM 서버 한 대가 job 하나를 맡습니다.** 서버마다 worker가 하나씩 있고, 대기열(`QUEUE`)에서 준비된 다음 job을 가져갑니다.
- **job은 세 종류입니다.** `boost:<config>`는 방 4개를 한꺼번에 돌립니다. `eval:<case>`와 `base:<이름>`은 프로세스 6개(s5090은 8개)로 134 task를 나눠 돕니다.
- **평가는 자기 config의 부스팅이 끝나야 시작합니다.** 그동안 worker는 base처럼 부스팅이 필요 없는 job을 먼저 가져갑니다.
- **3090 서버는 `alf4`가 처음입니다.** GPU 4장에 8B를 하나씩 띄웁니다. 포트 :8010은 임베딩 서버 자리라 건너뜁니다.

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

다음을 확인하고 사용자에게 짧게 보고합니다. 하나라도 어긋나면 멈추고 묻습니다.

1. **코드:** `git pull` 뒤 `git log --oneline -1`을 보고합니다. `git status --short`에 고친 파일이 없어야 합니다.
2. **다른 실험이 돌고 있는지:** `nvidia-smi`와 `ps -eo pid,etime,args | grep -E "vllm|python" | grep -v grep`으로 봅니다.
   - 다른 폴더(`/workspace/boosting_exp` 등)의 실험이 GPU를 쓰고 있으면 **사용자에게 묻기 전에는 GPU를 쓰는 phase를 실행하지 않습니다.**
3. **포트에 떠 있는 서버:** `curl -s localhost:<port>/v1/models`로 :8000, :8002, :8004, :8006, :8012, :8014를 봅니다.
   - **3090 서버에는 어제 실험의 32B 서버(:8000, :8002)가 떠 있을 것입니다.** GPU 4장을 모두 써야 하므로 내려야 합니다. 이 실험을 위해 내려도 되는지 사용자에게 한 번 확인한 뒤, **PID를 지정해** `kill -TERM <pid>`로 내립니다.
   - `pkill -f <패턴>`은 쓰지 않습니다. 패턴이 자기 셸의 명령줄과도 맞아서 셸이 같이 죽은 적이 있습니다.
   - r4090은 어제의 8B 서버 두 대가 그대로 떠 있으면 다시 띄우지 않고 씁니다.
4. **ALFWorld 환경:** `/workspace/venvs/{jitrl,vllm}`과 `ALFWORLD_DATA`(기본 `/workspace/alfworld_data`)가 있어야 합니다.
   - **3090 서버는 ALFWorld를 돌린 적이 없을 수 있습니다.** 없으면 설치하지 말고 무엇이 없는지 사용자에게 보고합니다. 그 서버의 몫을 다른 서버로 옮길지는 사용자가 정합니다.
   - Qwen3-8B 모델이 받아져 있지 않으면 `serve`가 받습니다(약 16 GB). `df -h /`로 공간을 먼저 봅니다.

## 3. 실행 순서

`<server>`는 1절의 이름입니다. 각 단계가 성공했을 때만 다음으로 갑니다.

```bash
scripts/run_v1x_alf.sh <server> smoke_offline   # GPU 없이 수 초. "unit tests and script syntax ok"
scripts/run_v1x_alf.sh <server> serve           # 8B 서버(bf16). 이미 떠 있으면 건너뜁니다
scripts/run_v1x_alf.sh <server> check           # 마지막 줄이 "check passed"
scripts/run_v1x_alf.sh <server> smoke           # 실제 vLLM으로 약 2분. "smoke ok"
setsid nohup scripts/run_v1x_alf.sh <server> all > logs/<server>_v1x.out 2>&1 &
```

- **`serve`가 "port ... serves ..."로 멈추면:** 그 포트에 다른 모델이 떠 있는 것입니다. 2절 3번대로 내린 뒤 다시 실행합니다.
- **`check`가 확인하는 것:** 포트마다 8B가 떠 있는지, bf16인지, KV cache가 32,768 token 이상인지, 데이터 파일과 `fs_b0c0` 부스팅의 sha256, ALFWorld 게임이 실제로 열리는지입니다.
- **`check`가 `SMALL ... KV cache`를 내면:** 멈추고 보고합니다. 24 GB GPU에서 8B 하나의 KV가 모자란 것입니다.
- **`all`은 서버에서 한 번에 하나만 실행합니다.** 시작할 때 이전 실행의 job 점유 기록(`logs/v1x/<server>/claims`)을 지우기 때문입니다.
- **재시작:** 끝난 부스팅, 끝난 task, 끝난 job은 건너뜁니다. 멈췄으면 같은 `all` 명령을 다시 실행합니다.
- **실행 중에는 `scripts/run_v1x_alf.sh`를 고치지 않습니다.** bash는 스크립트를 읽어 가며 실행합니다.

## 4. 지켜보기와 보고

```bash
scripts/run_v1x_alf.sh <server> status        # job별 진행 (부스팅은 방별 round, 평가는 끝난 task 수)
tail -n 30 logs/v1x/<server>/progress.txt     # 시작, 끝, 실패 기록
scripts/run_v1x_alf.sh <server> summary       # 부스팅 결과와 성공률
```

- **보고는 한국어로, 시각은 KST로 씁니다.** 지금 시각, job별 진행, 지난 보고 이후의 속도, 그 속도로 계산한 예상 종료 시각을 적습니다.
- **처음 1시간 안에 부스팅 하나와 평가 task 몇 개의 시간을 재서 예상 종료 시각을 보고합니다.** 6절의 예상은 어림값입니다.
- **중간 결과로 결론을 내리지 않습니다.** 쉬운 task가 먼저 끝납니다. `v1r_4s`에서 `ens`의 중간값 59.55%가 최종 52.24%가 됐습니다.

## 5. 결과를 읽을 때 알아야 할 것

고장이 아니므로 고치려 하지 말고 숫자를 그대로 보고합니다.

- **`c1` config는 teacher가 0개일 수 있습니다.** 통과하는 후보가 없으면 그 방의 `ens`는 `fewshot`과 같아집니다. 이것도 결과입니다.
- **`b1` config의 loss는 작습니다.** 확률에 바닥을 두어 step 하나의 loss가 약 6을 넘지 않습니다. `b0`의 loss(20~30)와 직접 비교하지 않습니다.
- **같은 config를 다시 부스팅해도 숫자가 조금 다를 수 있습니다.** s5090에서 bedroom의 시작 loss가 28.531(어제)과 28.424(오늘)로 달랐습니다. vLLM의 계산 순서 차이입니다.
- **`nofs` config는 부스팅과 평가 모두 프롬프트에 demonstration이 없습니다.** 둘을 섞으면 `evaluate.py`가 거부합니다.
- **`base_fs`는 서버마다 값이 조금 다를 것입니다.** 그 차이를 재려고 돌리는 것입니다.

## 6. 예상 시간

어림값입니다. s5090과 r4090의 `v1r_4s` 실측에서 계산했고, 3090 서버의 8B 속도는 재 본 적이 없습니다.

| 항목 | 예상 |
|---|---|
| 부스팅 (config 하나, 방 4개) | 30~45분 |
| `ens` 평가 하나 (134 task) | r4090 기준 약 3.5시간. `nofs`와 `c1`은 더 짧을 것 |
| `base` 하나 | 1시간 이내 |
| 서버 전체 | 7~11시간 |

- **가장 긴 것은 kitchen입니다**(77 task, teacher가 5개면 step마다 프롬프트 6개).
- 서버 전체가 12시간을 넘길 것 같으면 그때의 `status`와 함께 사용자에게 알립니다.

## 7. 실패했을 때

- **job 하나가 실패하면 그 job만 멈추고 나머지는 계속 돕니다.** `progress.txt`의 `FAILED <kind> <name>` 줄이 가리키는 `logs/v1x/<server>/<kind>_<name>_*.log`를 읽고 원인을 보고합니다.
- **부스팅이 실패하면 그 config의 평가 두 개는 시작하지 않습니다.**
- **환경 문제(vLLM이 죽음, 디스크)는 고친 뒤 같은 `all` 명령을 다시 실행합니다.**
- **코드를 고쳐야 할 것 같으면 고치지 않고 보고합니다.** 네 서버가 같은 commit으로 돌아야 결과를 합칠 수 있습니다.
- **결과 파일은 지우지 않습니다.** `runs/v1x/`의 `task_*.json`과 `boost/<config>/*.json`이 대상입니다. 다시 돌려야 할 때도 지우기 전에 사용자에게 묻습니다.

## 8. 하지 않는 것

- 다른 실험의 프로세스와 결과(`/workspace/boosting_exp`, `runs/v1_4s`, `runs/v1r_4s`, `data/v1r_boost`)를 건드리지 않습니다.
- 1절 표에 없는 config를 돌리지 않습니다. `--limit`처럼 범위를 줄이는 옵션도 `smoke` 밖에서는 쓰지 않습니다.
- 실행 중에 `git pull`, 브랜치 변경, 코드 수정을 하지 않습니다.
- `git push`를 하지 않습니다. 커밋도 사용자가 시킬 때만 합니다.

## 9. 끝난 뒤

`progress.txt`에 `COMPLETE <server>`가 찍히면 다음을 합니다.

```bash
scripts/run_v1x_alf.sh <server> summary
scripts/run_v1x_alf.sh <server> export    # data/v1x_boost/<config>/ 와 docs/results/v1x_<server>.json 을 씁니다
```

- **`export`가 쓴 파일을 사용자에게 알리고, 커밋할지 묻습니다.** 이 두 가지만 커밋 대상입니다. `runs/`는 커밋하지 않습니다.
  - `docs/results/v1x_<server>.json`에는 task별 성공 여부, step 수, 노트가 action을 바꾼 step 수, 실행한 action 목록이 들어 있습니다. 어제는 요약 문서만 올라와서 같은 task끼리 맞춰 볼 수 없었습니다.
  - `main`에 바로 커밋합니다. 서버마다 파일 이름이 달라 충돌하지 않습니다.
- **함께 보고할 것:** `summary` 결과, 실패했다가 다시 돌린 job, `progress.txt`에 찍힌 git commit, 시작과 끝 시각(KST).
- 일부만 끝난 상태에서 사용자가 중간 결과를 요청하면 `export`를 그대로 실행해도 됩니다. 끝나지 않은 case는 `complete: false`로 표시됩니다.

## 10. 추가 단계 (2026-12-10)

16가지를 읽는 데 필요한 것 두 가지를 더합니다. 코드가 추가됐으므로 **`all`이 끝난 뒤에 `git pull`을 하고** 실행합니다. `all`이 도는 중에는 `git pull`을 하지 않습니다.

**왜 필요한가.** s5090에서 같은 base를 두 번 돌렸더니 성공 수는 75개와 78개였는데, 성공 여부가 엇갈린 task가 19개였습니다. 한 번 돌린 성공률로는 2~4개 차이를 가릴 수 없습니다.

| 서버 | 할 일 | 명령 |
|---|---|---|
| `r4090` | few-shot을 뺀 base 1번, few-shot 넣은 base 2번 더, 그 뒤 held-out 확인 | `scripts/run_v1x_alf.sh r4090 extra` |
| `a3090`, `b3090` | `all`이 끝난 뒤 held-out 확인 | `scripts/run_v1x_alf.sh <server> heldout` |
| `s5090` | 기준 줄 두 개(`fs_b0c0_d0`, `fs_b0c0_d1`)와 held-out 확인 | 이미 돌고 있음 |

- **held-out 확인(`heldout`)이 재는 것:** 방마다 부스팅에 쓰지 않은 demonstration 10개의 step에서 전문가 action이 1위인 step 수입니다. 노트 없음, 노트를 한 프롬프트에 넣음, `ens1`, `ens`, Σα ≤ 1인 `ens` 다섯 가지를 같은 step에서 잽니다.
  - 환경을 돌리지 않으므로, 초반 한 step이 갈려 결과가 뒤집히는 일이 없습니다.
  - 이 서버가 부스팅한 config마다 한 번씩 돕니다. 결과는 `runs/v1x/heldout/<config>/stage1.json`입니다.
  - config 하나에 수십 분으로 봅니다(어림값). 처음 것의 시간을 재서 보고합니다.
- **`extra`는 `check`부터 다시 합니다.** `all`과 같은 방식으로 `setsid nohup`으로 띄웁니다. `all`과 동시에 돌리지 않습니다.
  ```bash
  setsid nohup scripts/run_v1x_alf.sh r4090 extra > logs/r4090_v1x_extra.out 2>&1 &
  ```
- **s5090에서는 `extra`를 실행하지 않습니다.** 기준 줄 두 개를 손으로 이미 띄웠기 때문에, `extra`를 실행하면 같은 job이 두 번 돕니다.
- **끝나면 9절의 `export`를 다시 실행합니다.** held-out 결과와 추가 job이 `docs/results/v1x_<server>.json`에 함께 들어갑니다. 이미 커밋한 파일이 있으면 덮어쓴 것을 다시 커밋할지 사용자에게 묻습니다.
- `status`와 `summary`는 추가 job과 held-out 결과도 보여 줍니다.

## 11. 기록에 대한 참고

s5090의 `progress.txt`에는 `9173ed4, uncommitted changes`가 찍혀 있습니다. 이 실험의 코드를 커밋하기 전에 시작했기 때문입니다. 그 코드가 그대로 커밋됐으므로 다른 서버의 commit과 같은 코드로 봅니다.

네 서버의 파일이 모이면 s5090에서 16가지를 한 표로 만듭니다.
