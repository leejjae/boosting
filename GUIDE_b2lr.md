# learning rate + min 규칙 boosting 실험 (b2lr, ALFWorld와 WebArena-Lite): 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다.

- 실행 스크립트: `scripts/run_b2lr.sh`
- 구현: `ver1/boost2.py` (`fix1ts`에 옵션 추가)
- 이 문서에 없는 규칙(실패했을 때, 하지 않는 것)은 `GUIDE_b2.md` 7절과 8절을 그대로 따릅니다.

## 0. 언제 시작하나

**이 서버의 cross-fitting 실험(`scripts/run_b2cf.sh`)이 끝난 뒤에 시작합니다.**
1. `logs/b2cf/<server>/progress.txt`에 `COMPLETE <server> …`가 찍혔는지 봅니다. 아직 돌고 있으면 기다립니다.
2. 끝났으면 `GUIDE_b2cf.md` 7절대로 `summary`와 `export`를 하고 결과를 보고합니다. 커밋할지는 사용자에게 묻습니다.
3. 그다음 `git pull` 하고 이 문서를 따릅니다.

## 1. 무엇을, 왜 하나

출발점은 `fix1ts`입니다(ALFWorld 75 → 81). `fix1ts`에서 바꾸지 않는 것은 다음과 같습니다.
- round마다 loss가 가장 큰 step 2개를 writer에게 보여 줍니다.
- 후보 feedback을 3개 씁니다.
- boosting 중의 모든 분포는 thought 8개(T = 0.7)의 평균입니다.
- 평가는 thought 하나(T = 0)로 합니다.

바꾸는 것은 세 가지입니다.

**1. learning rate 0.9**
- line search가 찾은 α에 0.9를 곱합니다. 이전 이름은 shrinkage였고, 앞으로는 learning rate로 부릅니다.
- 목적: round 1이 α 예산(합 1)을 다 쓰지 않게 합니다.
- 0.9는 결과를 보기 전에 boosting 시간 기준으로 정한 값입니다. α가 매번 남은 예산 전부를 원하면 약 3 round에 끝납니다.

**2. α를 두 번 맞추고 작은 쪽을 씁니다 (min 규칙)**
- T: 학습 step 전부
- U: writer가 읽은 step이 하나도 없는 demonstration의 step
- α^all: T에서 line search로 찾은 값
- α^unseen: U에서 line search로 찾은 값
- 채택하는 α = 0.9 × min(α^all, α^unseen)
- 왜 이렇게 하나:
  - loss는 α에 대해 볼록(convex)이므로, 이 α에서 **학습 loss(T)와 읽지 않은 demonstration의 loss(U)가 둘 다 줄어듭니다.**
  - writer가 본 trajectory 때문에 α^all이 커져도, α^unseen이 위를 막습니다.
- 채택 조건: α > 0이고, U에서 step당 loss 감소가 0.001 이상이어야 합니다. 그보다 작으면 α^unseen이 수치 잡음으로 정해진 경우입니다(`cf3` bedroom에서 본 일).
- 조건을 통과한 후보 중 학습 loss를 가장 많이 줄인 것을 채택합니다.
- 종료: U가 비면 멈춥니다. α 합이 1에 닿거나 10 round가 되어도 멈춥니다.

**3. WebArena는 class set을 고정합니다 (`--freeze_classes`)**
- `fix1ts`에서는 feedback을 채택할 때마다 step의 후보 action이 늘었습니다. 그래서 round 사이의 loss를 같은 기준으로 비교할 수 없었습니다.
- 이번에는 stage 0의 후보 집합을 끝까지 씁니다.

구성은 두 개이고, **한 번의 `all`로 둘 다 돌립니다.**

| 구성 | writer 입력 | 나머지 |
|---|---|---|
| `lr09` | 고른 step 2개 (`fix1ts`와 같음) | learning rate 0.9, min 규칙, class set 고정 |
| `lr09_traj` | 고른 step 2개 + 각 step이 속한 **trajectory 전체**(그 step 앞의 history와 뒤의 future). 고른 step은 trajectory 안에 표시 | 같음 |

- 두 구성은 writer 입력만 다릅니다. 둘을 비교하면 writer 입력(history와 future)의 효과를 봅니다.
- `fix1ts`와 `lr09`를 비교하면 learning rate와 min 규칙의 효과를 봅니다.
- 평가하는 policy는 그대로라서 baseline은 다시 돌리지 않습니다. **`fewshot` arm은 같은 서버의 b2ts 결과를 그대로 씁니다**(`b2cf`와 같습니다).

| 항목 | 값 |
|---|---|
| boosting 옵션 (공통) | `ver1/boost2.py --n_demos 3 --B 2 --score_unit step --alpha_sum_cap 1 --no_repick --candidates 3 --sampled_policy --thought_samples 8 --learning_rate 0.9 --alpha_rule min --min_gain 1e-3 --freeze_classes` |
| `lr09` | 위 옵션 + `--writer_context steps` |
| `lr09_traj` | 위 옵션 + `--writer_context trajectory` |
| 평가 arm | 구성마다 `ens`. `fewshot`은 b2ts 결과를 복사 |
| 평가 세트 | ALFWorld valid_unseen 134 task, WebArena-Lite 129 task, task마다 1회 |

**고정된 것:** ReAct 형태, prompt에 demonstration 3개(D = `pool[:3]`), 최대 10 round, seed 0. 모델은 ALFWorld Qwen3-8B, WebArena Qwen3-32B-AWQ, 둘 다 bf16.

## 2. 이 서버가 맡는 것

`b2cf`와 같습니다.

| 서버 | vLLM | 맡는 것 | 다시 쓰는 `fewshot` |
|---|---|---|---|
| `s5090` | `alf2`: 8B :8004, :8006 | ALFWorld 전부 | `runs/b2ts/alf/eval/fix1ts/fewshot` (134) |
| `a3090` | `wa_pairs`: 32B :8000, :8002, set a b | WebArena **shopping** 45 | `runs/b2ts/web/eval/fix1ts/fewshot/shopping` |
| `b3090` | `wa_pairs`: 32B :8000, :8002, set a b | WebArena **shopping_admin** 35, **reddit** 19 | `…/fewshot/shopping_admin`, `…/fewshot/reddit` |
| `r4090` | `wa_tp`: 32B :8000, set a b | WebArena **gitlab** 30 | `…/fewshot/gitlab` |

다른 서버의 사이트는 대신 돌리지 않습니다.

## 3. 시작 전 점검

`GUIDE_b2cf.md` 2절과 같습니다. 코드, 돌고 있는 작업, 포트, 환경, 디스크를 봅니다. 하나라도 어긋나면 멈추고 사용자에게 묻습니다.
- **`scripts/run_b2cf.sh`가 아직 돌고 있으면 시작하지 않습니다.**
- 같은 vLLM 서버를 계속 씁니다. 다시 띄울 필요가 없습니다.

## 4. 실행 순서

```bash
scripts/run_b2lr.sh <server> smoke_offline  # GPU 없이: 단위 테스트, 스크립트 문법, fake LLM으로 두 구성의 전체 경로
scripts/run_b2lr.sh <server> check          # 마지막 줄이 "check passed (<stage> lr09 lr09_traj)"
scripts/run_b2lr.sh <server> smoke          # lr09_traj로 첫 그룹 boosting 1 round + (web) 복원 1회 + fewshot task 1개
setsid nohup scripts/run_b2lr.sh <server> all > logs/<server>_b2lr.out 2>&1 &
```

**`smoke`가 통과해야 `all`을 시작합니다.** `smoke`가 찍는 다음 줄들을 그대로 보고합니다.
- `smoke boosting round 1 of <group> took N min`: round 하나의 시간입니다.
- `round 1: read … unread U = … writer prompt … chars, mean loss A -> B`: 읽은 demonstration, U, writer prompt 길이, 학습 loss의 변화입니다. **B가 A보다 크면 안 됩니다.**
- `candidate j: alpha_all …, alpha_unseen … -> alpha …; training-loss reduction …, on U per step …; eligible …, chosen …`: 후보 3개의 결과입니다.
- `feedback: '…'`: 후보가 쓴 feedback입니다.
- `restored <site> set <set> (disk free on /: A GB -> B GB)`: A에서 B로 5 GB 넘게 줄었으면 `all`을 시작하지 말고 보고합니다.

**실행 중 규칙** (`GUIDE_b2cf.md`와 같습니다)
- `all`은 서버에서 한 번에 하나만 실행합니다.
- 멈췄으면 같은 `all` 명령을 다시 실행합니다. 끝난 것은 건너뜁니다.
- 멈출 때는 PID를 지정해 `kill -TERM`으로 내립니다.
- 실행 중에는 `scripts/run_b2lr.sh`와 `ver1/boost2.py`를 고치지 않습니다. 코드가 틀렸다고 보이면 보고합니다.
- 끝났는지는 `progress.txt`의 `COMPLETE` 또는 `NOT COMPLETE`로 판단합니다. `pgrep -f`로 기다리지 않습니다.

## 5. 지켜보기와 보고

```bash
scripts/run_b2lr.sh <server> status          # 구성마다: round 수, α, α 합, 학습 loss 처음 -> 지금. 평가는 끝난 task 수
tail -n 30 logs/b2lr/<server>/progress.txt
scripts/run_b2lr.sh <server> summary
```

- 보고는 한국어로, 시각은 KST로 씁니다.
- 표기는 뜻이 드러나게 씁니다. 예: "bedroom, `lr09`: 3 round, α 0.45 → 0.30 → 0.20, 학습 loss 3.34 → 2.90". 숫자만 괄호에 넣지 않습니다.
- **boosting이 끝나면 먼저 보고합니다.** 구성마다, 그룹마다 다음을 적습니다. `logs/b2lr/<server>/boost_<구성>_<group>.log`에 있습니다.
  - round별로: 채택한 α, α^all, α^unseen, 학습 loss 전후, U의 loss 전후
  - 멈춘 이유
  - `T = 0 policy` 줄
  - boosting 시간
- **학습 loss가 한 번이라도 오르면 고장입니다.** 코드가 assert로 막고 있으니, 그런 줄이나 `AssertionError`가 보이면 바로 보고합니다.
- 중간 결과로 결론을 내리지 않습니다. 쉬운 task가 먼저 끝납니다.

## 6. 결과를 읽을 때 알아야 할 것

아래는 고장이 아닙니다.
- **α가 0.9 × α^all이나 0.9 × α^unseen으로 정해집니다.** 어느 쪽이 작았는지가 보고할 내용입니다. α^unseen이 자주 작으면 읽은 trajectory에서 α가 부풀려지고 있다는 뜻입니다.
- **채택할 후보가 없어 round 1에 끝날 수 있습니다.** 그러면 `ens`는 `fewshot`과 같은 policy입니다.
- **U는 demonstration 1~2개입니다.** 고른 step 2개가 서로 다른 demonstration에 있으면 1개입니다. WebArena는 step이 적어서 α^unseen이 흔들립니다.
- **WebArena의 class set은 고정입니다.** feedback이 후보 밖의 action을 가리키면 그 효과는 loss에 잡히지 않습니다.

## 7. 예상 시간

어림값입니다. `fix1ts`의 실측은 다음과 같았습니다.
- ALFWorld: round당 0.2~0.44시간
- WebArena: 사이트당 0.1~0.9시간 (1~2 round)

이번에는 learning rate 때문에 round가 2~3배 늘고, 구성이 두 개입니다.

| 서버 | boosting (두 구성) | 평가 (`ens` 두 개, held-out 두 개) | 전체 |
|---|---|---|---|
| s5090 ALFWorld | 2~4시간 | 약 4시간 (구성마다 134 task) | 6~8시간 |
| a3090 shopping | 1~3시간 | 약 2.5시간 | 3.5~5.5시간 |
| b3090 shopping_admin, reddit | 2~5시간 | 약 3.5시간 | 5.5~8.5시간 |
| r4090 gitlab | 2~5시간 | 약 3시간 | 5~8시간 |

- **boosting만 6시간을 넘기면** 그때의 `status`와 함께 사용자에게 알립니다. boosting 시간은 이 실험의 성패 조건입니다.

## 8. 끝난 뒤

`progress.txt`에 `COMPLETE <server> <stage> lr09 lr09_traj`가 찍히면 다음을 합니다.

```bash
scripts/run_b2lr.sh <server> summary
scripts/run_b2lr.sh <server> export    # data/b2lr_boost/<env>/<구성>/ 와 docs/results/b2lr_<server>.json
```

- **커밋할지 사용자에게 묻습니다.** 커밋 대상은 `export`가 쓴 두 가지뿐이고, `runs/`는 커밋하지 않습니다.
- 커밋 메시지 형식: `b2lr: <server> <ALFWorld|WebArena> results (lr09 and lr09_traj: learning rate 0.9, min rule; <group> boosting, held-out, ens N tasks each, fewshot reused from b2ts; run at <hash>)`
- Claude trailer는 넣지 않습니다. `git push`는 사용자가 합니다.
- vLLM 서버는 내리지 않고 둡니다.
- **비교 기준:** 각 서버의 `fewshot`, `fix1ts`(ALFWorld 75 → 81, WebArena 34 → 36), `b2cf`(`cf3g`, `cf1g`)
