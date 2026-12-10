# Expert demo instruction rollout ×8 (WebArena, ALFWorld): 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 스크립트는 `scripts/run_rollouts.sh`, 구현은 `ver1/rollouts.py`, 집계는 `analysis/rollouts.py`입니다.

## 0. 무엇을, 왜 하나

expert demonstration이 있는 instruction마다 모델이 8번 풀게 하고, 8번 중 몇 번 성공하는지(0~8)의 분포를 봅니다. 평가 세트(WebArena-Lite 129개, ALFWorld valid_unseen 134개)는 나중 실험에 쓰려고 **건드리지 않습니다.**

| | WebArena | ALFWorld |
|---|---|---|
| instruction | `data/webarena_demos.json` 71개 (non-Lite, shopping 24, shopping_admin 19, gitlab 18, reddit 10) | `data/alfworld_room_demos.json` 52개 (train 게임, 방마다 13개) |
| rollout | 71 × 8 = 568 | 52 × 8 = 416 |
| 모델 | Qwen3-32B-AWQ, bf16 | Qwen3-8B, bf16 |
| agent | ReAct(`WebReAct`), demonstration 없음, T = 0.7, 최대 30 step | ReAct(`AlfReAct`), demonstration 없음, T = 0.7, 최대 30 step |

- 시도 k(1..8)의 seed는 `42 + j*101 + k`입니다. j는 WebArena task id이고, ALFWorld는 pool 안의 순번입니다.
- 성공 판정은 공식 evaluator(WebArena)와 게임(ALFWorld)이 합니다. agent에게는 보이지 않습니다.
- **WebArena에서 사이트 DB를 바꾸는 과제(`program_html`, 34개):** 시도마다 바로 앞에서 사이트를 복원하고, 8번을 차례로 돌립니다.
- **WebArena의 나머지 과제:** 복원을 한 번 한 뒤 8번을 같은 사이트에서 동시에 돌립니다. 같은 계정을 쓰므로 한 시도의 부수효과(장바구니 등)가 다른 시도에 보일 수 있습니다.
- 복원은 backup container를 남기지 않습니다(`drop_backup=True`).

## 1. 서버별로 맡는 것

어느 서버가 어느 instruction을 맡을지는 `ver1/rollouts.py`의 `assign()`이 정합니다. 결정적인 함수라서 서버끼리 겹치지 않습니다. 확인은 `python ver1/rollouts.py assign`으로 합니다.

| 서버 | b2가 끝난 뒤 | WebArena 몫 | ALFWorld 몫 |
|---|---|---|---|
| `s5090` | 32B(:8000 :8002, 이미 떠 있음)로 WebArena. set a b c | 25개(200) | - |
| `a3090` | 32B(:8000 :8002, 이미 떠 있음)로 WebArena. set a b | 21개(168) | - |
| `b3090` | 8B 네 대(이미 떠 있음)로 ALFWorld를 먼저 돌립니다. 그다음 8B를 내리고 32B `wa_pairs`(:8000 :8002)로 WebArena. set a b | 14개(112) | 35개(280) |
| `r4090` | 8B 두 대(이미 떠 있음)로 ALFWorld를 먼저 돌립니다. 그다음 8B를 내리고 32B `wa_tp`(:8000)로 WebArena. set a b | 11개(88) | 17개(136) |

## 2. 지금 할 일 (b2가 돌고 있는 동안)

1. **`git pull`.** 이번 commit은 새 파일만 추가합니다. 돌고 있는 `run_b2.sh`와 b2의 Python 코드는 바뀌지 않습니다.
   - `git status --short`에 고친 파일이 없어야 합니다.
   - pull 뒤 `git log --oneline -1`을 보고합니다.
2. **`scripts/run_rollouts.sh <server> precheck`.** GPU를 쓰지 않고 아무것도 바꾸지 않습니다.
   - 확인하는 것: 데이터 sha256, venv, 세트별 사이트 URL, 복원 연결(plan only), 디스크(50 GB 이상), ALFWorld 게임(b3090, r4090)
   - 마지막 줄이 `precheck passed`여야 합니다. 아니면 무엇이 틀렸는지 보고하고 멈춥니다.
3. **밤 동안 돌 대기 프로세스를 띄웁니다.**
   ```bash
   setsid nohup scripts/run_rollouts.sh <server> after_b2 > logs/<server>_rollouts.out 2>&1 &
   ```
   - 이 프로세스는 그 서버의 `run_b2.sh`가 끝날 때까지 2분마다 확인하며 기다립니다. b2가 COMPLETE로 끝났든 아니든 그다음 단계로 넘어갑니다.
   - 서버마다 하나만 띄웁니다. 실행 중에는 `scripts/run_rollouts.sh`를 고치지 않습니다. bash는 스크립트를 읽어 가며 실행합니다.

`after_b2`가 하는 일(순서대로, 단계가 실패하면 기록하고 멈춥니다):

- **b3090, r4090:**
  1. 8B 확인(없으면 띄움)
  2. ALFWorld 시도 1개(smoke)
  3. ALFWorld 전체(8B 포트마다 worker 6개)
  4. 8B 내리기: 이 repo의 `vllm_serve_prompt_cache.py ... qwen3-8b --port <ALFWorld 포트>`인 PID만 `kill -TERM`하고, 3분 뒤에도 남아 있으면 `-KILL`합니다.
  5. GPU가 비었는지 확인. 다른 프로세스가 GPU를 쓰고 있으면 32B를 띄우지 않고 멈춥니다.
- **모든 서버, 그다음 단계:**
  1. 32B를 띄움(이미 떠 있으면 건너뜀)
  2. check: bf16, KV 32,768 이상
  3. WebArena 시도 1개(smoke)
  4. WebArena 전체

## 3. 지켜보기와 보고

```bash
scripts/run_rollouts.sh <server> status      # 그룹별 끝난 시도 수, 성공 수, 결과 없이 실패한 수
tail -n 30 logs/rollouts/<server>/progress.txt
```

- **보고는 한국어로, 시각은 KST로 씁니다.** 로그의 시각은 서버 시계(UTC)입니다.
- **처음 1시간의 속도로 예상 종료 시각을 다시 계산해 보고합니다.**
  - 어림값: ALFWorld는 약 1시간, WebArena는 서버마다 1.5~3시간입니다.
  - s5090 smoke에서는 gitlab 복원이 93초, 시도 하나가 102초(9 step)였습니다.
- **중간 결과로 결론을 내리지 않습니다.**

## 4. 실패했을 때

- **시도 하나가 실패하거나 40분을 넘기는 경우:** 그 시도만 kill하고 한 번 다시 돕니다. 두 번 실패하면 `runs/rollouts/.../<name>_r<k>.error.json`을 남기고 다음으로 갑니다.
- **복원이 실패하는 경우:** 그 instance(set × 사이트)만 멈추고, 과제는 같은 서버의 다른 set이 가져갑니다.
- **멈췄을 때:** 원인(vLLM이 죽음, 사이트 DOWN 등)을 고친 뒤 같은 단계를 다시 실행하면 이어서 돕니다. 끝난 시도는 건너뜁니다.
  - `scripts/run_rollouts.sh <server> web`(또는 `alf`)
  - 대기 프로세스가 아직 살아 있으면 PID를 확인한 뒤 `kill -TERM <pid>`로 내리고 실행합니다. `pkill -f`는 쓰지 않습니다.
- **코드를 고쳐야 할 것 같으면 고치지 않고 보고합니다.**
- **결과 파일(`runs/rollouts/`)은 지우지 않습니다.**

## 5. 끝난 뒤 (아침)

`progress.txt`에 `COMPLETE rollouts <server>`가 찍히면 다음을 합니다.

```bash
scripts/run_rollouts.sh <server> status
scripts/run_rollouts.sh <server> export    # data/rollouts/{webarena,alfworld}_demo/<group>/<name>.json.gz
```

- `export`는 8번이 다 끝난 instruction만 씁니다. 페이지(접근성 트리)를 뺀 압축형이고, 과제당 수십 KB입니다.
  - 전체 궤적은 각 서버의 `runs/rollouts/`에 남습니다. 커밋하지 않습니다.
- **`data/rollouts/`만 커밋할지 사용자에게 묻습니다.** 서버마다 파일이 겹치지 않아 `main`에 바로 커밋해도 충돌이 없습니다. 커밋 메시지에 Claude trailer를 넣지 않습니다. push는 사용자가 합니다.
- 네 서버의 파일이 모이면 s5090에서 `git pull`을 하고 `scripts/run_rollouts.sh s5090 report`를 실행합니다. report가 내는 것:
  - instruction별 성공 수 히스토그램(그룹별, read/state별, ALFWorld는 task type별)
  - pass@1, 2, 4, 8
  - 8번 모두 실패한 instruction과 모두 성공한 instruction
  - expert step 수와 성공한 시도의 step 수 비교
  - 결과는 `docs/results/rollouts_report.json`에도 씁니다.

**다시 나누기:** 한 서버가 일찍 끝났고 다른 서버의 몫이 남았다면 다음 순서로 합니다.
1. 남은 서버를 멈추고 그 서버에서 `export`, 커밋, push를 합니다.
2. 일찍 끝난 서버에서 `git pull`을 합니다.
3. `OWNERS="<남은 서버>" scripts/run_rollouts.sh <이 서버> web`을 실행합니다. ALFWorld면 `alf`입니다.
4. 끝나면 `OWNERS="<남은 서버>" scripts/run_rollouts.sh <이 서버> export`를 실행합니다.

export된 instruction은 건너뛰므로 같은 시도를 두 번 돌리지 않습니다. 두 서버가 같은 몫을 동시에 돌리지 않게 합니다.

## 6. 하지 않는 것

- b2의 프로세스와 결과(`runs/b2`, `logs/b2`)를 건드리지 않습니다. b2가 끝나기 전에는 GPU를 쓰는 단계를 손으로 실행하지 않습니다.
- WebArena-Lite 과제나 ALFWorld valid_unseen으로 rollout을 돌리지 않습니다.
- 다른 사용자의 container와 프로세스를 건드리지 않습니다.
- 실행 중에 `git pull`, 브랜치 변경, 코드 수정을 하지 않습니다(2절의 첫 pull은 예외). `git push`를 하지 않습니다.
