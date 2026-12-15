# Cross-fitting boosting 실험 (b2cf, ALFWorld와 WebArena-Lite): 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다.

- 실행 스크립트: `scripts/run_b2cf.sh`
- 구현: `ver1/boost_cf.py`
- 이 문서에 없는 규칙(실패했을 때, 하지 않는 것)은 `GUIDE_b2.md` 7절과 8절을 그대로 따릅니다.

## 0. 무엇을, 왜 하나

지난 실험(`fix1ts`)에서는 round 1에서 계수 α가 거의 다 소진됐습니다. 원인은 두 가지였습니다.

- **같은 trajectory로 새는 평가:** feedback을 쓰게 한 step과 같은 trajectory의 다른 step에서 α를 매겼습니다. 그래서 그 task에만 맞는 feedback도 loss를 줄였습니다.
  - 예: shopping round 1에서 같은 trajectory의 감소는 +3.01이었고, 다른 trajectory에서는 오히려 loss가 0.42 늘었습니다.
- **writer 입력:** writer가 step 2개만 보고 feedback을 썼습니다.

이번 실험은 두 가지를 바꿉니다.

1. **cross-fitting.** demonstration이 D1, D2, D3이면 round마다 후보를 3개 씁니다.
   - 후보 j는 D_j를 뺀 두 demonstration만 보고 씁니다.
   - 후보 j의 α와 loss 감소는 D_j의 step에서만 계산합니다.
   - 따라서 feedback은 자기가 읽지 않은 demonstration에서만 평가받습니다.
2. **writer 입력.** 읽는 두 demonstration을 trajectory 전체로 보여줍니다.
   - task 목표와 모든 expert action(과거와 미래 모두)을 보여줍니다.
   - ALFWorld는 각 action이 받은 관측도, WebArena는 페이지 경로·제목과 action이 가리키는 요소(역할과 이름)도 보여줍니다.
   - 각 action 옆에는 모델이 그 action에 준 확률을, 다른 action을 더 높게 봤다면 그 action과 확률을 함께 표시합니다.
   - writer는 짧은 자유 서술 note 하나를 씁니다. Situation/Action/Evidence 형식은 쓰지 않습니다.

계수와 채택 규칙은 다음과 같습니다.

- **α의 범위:** round k의 α는 [0, b_k] 안에서 고릅니다. b_k = min(1/3, 1 − 지금까지 α의 합)입니다.
  - 1/3(clip)은 결과를 보기 전에 정한 값입니다. "적어도 feedback 3개가 policy를 나눠 갖는다"는 설계 의도입니다.
- **채택:** α > 0이고 **step당 loss 감소가 0.001 nats 이상**(`--min_gain 1e-3`)인 후보 가운데 step당 loss 감소가 가장 큰 것을 채택합니다. 채택한 α는 다시 맞추지 않습니다.
  - 0.001 이상을 요구하는 이유: 처음 실행(`cf3`, s5090)에서 bedroom round 2의 후보는 자기가 평가받는 demonstration의 5 step 어디에서도 8개 thought의 action을 하나도 바꾸지 못했습니다. 그래서 h에는 10⁻⁶ 크기의 수치 잡음만 남았고, line search는 잡음의 부호를 따라 상한(1/3)까지 갔습니다. 감소량은 step당 1.7 × 10⁻⁷이었는데 채택됐습니다.
  - thought 하나만 expert action으로 바뀌어도 감소량은 step당 10⁻³ 이상입니다. 0.001은 잡음과 실제 변화 사이에 있는 값입니다.
- **종료:** 다음 중 하나가 되면 멈춥니다.
  - 채택할 수 있는 후보가 하나도 없는 round
  - α의 합이 1에 닿음
  - 10 round

| 단계 | thought | `fix1ts`와 비교 |
|---|---|---|
| boosting (loss, h, α, 채택) | step마다 8번 sampling한 평균 (`fix1ts`와 같음) | writer 입력, 평가 step, clip, 종료 규칙이 **바뀜** |
| 평가(`ens`, `fewshot`), held-out 비교 | temperature 0으로 1번 | 같음 |

평가하는 policy는 그대로입니다. 그래서 baseline은 다시 돌리지 않고, **`fewshot` arm은 같은 서버의 b2ts 결과를 그대로 씁니다.** `fewshot`이 쓰는 코드는 b2ts 실행 뒤 바뀌지 않았습니다(948bad1 이후 `boost/think.py`, `ver1/evaluate.py`, env 모듈의 policy prompt 변경 없음).

구성은 두 개이고, **한 번의 `all`로 둘 다 돌립니다.**

| 구성 | `ver1/boost_cf.py` 옵션 | 뜻 |
|---|---|---|
| `cf3g` | `--clip 1/3 --alpha_sum_cap 1 --min_gain 1e-3 --sampled_policy --thought_samples 8` | 본 실험: cross-fitting + clip 1/3 |
| `cf1g` | `--clip 1` (나머지 같음) | 비교 실험: cross-fitting만. α를 막는 것은 합 제한(Σα ≤ 1)뿐 |

- `cf1g`는 clip이 무엇을 했는지 보려고 돌립니다. **두 결과 중 좋은 쪽을 고르지 않습니다.** 본 실험은 `cf3g`입니다.
- `cf3`(s5090의 첫 실행, `--min_gain` 없음)는 남겨 두되 결론에 쓰지 않습니다.

| 항목 | 값 |
|---|---|
| 평가 arm | 구성마다 `ens`(boosting 결과). `fewshot`은 b2ts 결과를 구성마다 복사(`FEWSHOT=reuse`) |
| 평가 세트 | ALFWorld valid_unseen 134 task, WebArena-Lite 129 task, task마다 1회 |

**고정된 것(바꾸지 않습니다):**
- ReAct 형태, prompt에 demonstration 3개(D = `pool[:3]`), 최대 10 round, seed 0
- 모델: ALFWorld는 Qwen3-8B, WebArena는 Qwen3-32B-AWQ, 둘 다 bf16

## 1. 이 서버가 맡는 것

서버마다 b2ts 실험 때와 같은 사이트를 맡습니다. 그래야 그 서버에 이미 있는 b2ts `fewshot` 결과를 다시 쓸 수 있습니다.

| 서버 | vLLM | 맡는 것 | 다시 쓰는 `fewshot` |
|---|---|---|---|
| `s5090` | `alf2`: 8B :8004, :8006 | ALFWorld 전부(`STAGE=alf`, 기본값) | `runs/b2ts/alf/eval/fix1ts/fewshot` (134) |
| `a3090` | `wa_pairs`: 32B :8000, :8002, set a b | WebArena **shopping** 45 task | `runs/b2ts/web/eval/fix1ts/fewshot/shopping` |
| `b3090` | `wa_pairs`: 32B :8000, :8002, set a b | WebArena **shopping_admin** 35 task와 **reddit** 19 task | `…/fewshot/shopping_admin`, `…/fewshot/reddit` |
| `r4090` | `wa_tp`: 32B :8000, set a b | WebArena **gitlab** 30 task | `…/fewshot/gitlab` |

a3090, b3090, r4090은 WebArena만 합니다(`STAGE` 기본값이 `web`). 서버마다 하는 일은 같습니다.

1. **boosting:** 맡은 사이트를 구성마다 boosting합니다. (사이트, 구성) 조합을 vLLM에 나눠 동시에 돌립니다. 사이트 container는 쓰지 않습니다.
2. **`fewshot` 복사:** b2ts `fewshot` 결과를 `runs/b2cf/…/fewshot/`으로 복사합니다(`REUSED_FROM` 파일이 남습니다).
   - 복사할 결과가 없거나 task 수가 모자라면 이 서버에서 `fewshot`을 돌립니다. 이때는 시간이 그만큼 늘어나니 보고합니다.
3. **`ens` 평가:** 구성의 boosting이 끝나면 비어 있는 container set이 그 구성의 `ens`를 맡습니다. 두 구성의 `ens`는 set a와 b에서 동시에 돕니다. 시작하기 전에 그 set의 사이트를 복원합니다.
4. **held-out 비교:** D에 없는 demonstration 10개의 step에서 feedback 없음과 각 구성을 비교합니다. `ens`와 같이 돕니다.

**s5090만:** `all` 전에 `scripts/run_b2cf.sh s5090 from_cf3`를 한 번 실행합니다.
- `cf3`의 방 가운데 새 채택 규칙으로 다시 계산해도 모든 round의 선택이 같은 방(kitchen, living_room, bathroom)의 boosting 결과와 `ens` task 결과를 `cf3g`로 가져옵니다. 같은 LLM 출력에 같은 규칙을 적용한 결과이므로 다시 돌린 것과 같습니다.
- 선택이 바뀌는 방(bedroom)은 `all`이 다시 돌립니다.
- `cf3`의 cache를 `cf3g`, `cf1g`에 복사해 기본 forward를 다시 하지 않습니다.

다른 서버의 사이트는 대신 돌리지 않습니다.

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

하나라도 어긋나면 멈추고 사용자에게 묻습니다.

1. **코드:** `git pull` 뒤 `git log --oneline -1`을 보고합니다. `git status --short`에 고친 파일이 없어야 합니다. 추적되지 않은 결과 파일은 괜찮습니다.
2. **이 서버에서 돌고 있는 것:** 다음 두 명령으로 봅니다.
   ```bash
   nvidia-smi
   ps -eo pid,etime,args | grep -E "vllm|run_b2|run_rl|run_lora|python" | grep -v grep
   ```
   - **`scripts/run_*.sh`의 다른 작업이 돌고 있으면 시작하지 않습니다.** 무엇이 돌고 있는지 보고하고, 기다릴지 사용자에게 묻습니다.
   - **다른 폴더(`/workspace/boosting_exp` 등)의 실험이 vLLM 서버나 GPU를 쓰고 있으면** 그 서버에 요청을 보내지 않습니다. 사용자에게 묻기 전에는 GPU를 쓰는 phase를 실행하지 않습니다.
3. **포트에 떠 있는 서버:** `curl -s localhost:<port>/v1/models`로 :8000, :8002, :8004, :8006, :8012, :8014를 봅니다.
   - 필요한 모델이 표의 포트에 이미 떠 있으면 다시 띄우지 않고 씁니다.
   - **다른 모델이 떠 있어 GPU 메모리가 모자라면:** 그 서버를 쓰는 작업이 없는지 확인합니다. 내려도 되는지 사용자에게 한 번 확인한 뒤, **PID를 지정해** `kill -TERM <pid>`로 내립니다. `pkill -f`는 쓰지 않습니다.
4. **환경:** 다음이 있어야 합니다. 없으면 설치하지 말고 보고합니다.
   - `/workspace/venvs/{jitrl,webarena,vllm}`
   - `third_party/jitrl`
   - 복원 연결 파일(`third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json`)
5. **디스크:** `df -h /`를 보고합니다. 50 GB 미만이면 시작하지 않습니다.

## 3. 실행 순서

```bash
scripts/run_b2cf.sh <server> smoke_offline  # GPU 없이: 단위 테스트, 스크립트 문법, fake LLM으로 전체 경로
scripts/run_b2cf.sh <server> serve          # 이 서버의 vLLM(bf16). 이미 떠 있으면 건너뜁니다
scripts/run_b2cf.sh <server> check          # "config cf3g: …", "config cf1g: …" 뒤 마지막 줄이 "check passed (<stage> cf3g cf1g)"
scripts/run_b2cf.sh <server> smoke          # cf1g로 첫 그룹의 boosting 1 round(후보 3개) + (web) 복원 1회 + fewshot task 1개
setsid nohup scripts/run_b2cf.sh <server> all > logs/<server>_b2cf.out 2>&1 &
```

**`check`가 확인하는 것**
- 포트마다 맞는 모델이 떠 있는지, bf16인지, KV cache(32,768 token 이상)
- 데이터 파일의 sha256, webarena venv, set별 사이트 URL, 복원 연결(plan만), 디스크, 단위 테스트
- **다시 쓸 `fewshot`:** `ok   fewshot <site> to reuse: … (N tasks)`가 나와야 합니다.
  - `note fewshot … is run here`가 나오면 b2ts 결과가 없다는 뜻입니다. 그대로 진행해도 되지만 시간이 늘어나니 보고합니다.
- 사이트가 `DOWN`이면 직접 띄우지 말고 보고합니다.

**`smoke`가 통과해야 `all`을 시작합니다.** `smoke`가 찍는 다음 줄들을 보고합니다.
- `smoke boosting round 1 of <group> took N min`: round 하나의 시간입니다. 6절의 예상 시간을 이 값으로 다시 계산해 보고합니다.
- `candidate j (read A, B; scored on C, n steps): alpha …, loss reduction per step …, writer prompt … chars, chosen …`: 후보 3개의 결과입니다.
  - read에 scored on의 demonstration이 들어 있으면 안 됩니다.
  - `chosen`이 셋 다 `False`이면 채택할 수 있는 후보가 없었다는 뜻입니다(α = 0이거나 감소량이 0.001 미만). 고장이 아닙니다.
  - smoke는 clip이 없는 `cf1g`로 돌립니다. round 1에서 α가 1/3보다 큰지, 1까지 가는지를 그대로 보고합니다.
- `note: '…'`: 후보가 쓴 note입니다. 그대로 옮깁니다.
- `restored <site> set <set> (disk free on /: A GB -> B GB)`: 이 실험의 복원은 교체된 container를 남기지 않습니다. A에서 B로 5 GB 넘게 줄었으면 `all`을 시작하지 말고 보고합니다.

**실행 중 규칙**
- **`all`은 서버에서 한 번에 하나만 실행합니다.** 두 구성은 그 하나의 `all` 안에서 함께 돕니다. 시작할 때 이전 실행의 job 점유 기록(`logs/b2cf/<server>/claims`, `web_claims`)을 지웁니다.
- **재시작:** 끝난 boosting, 끝난 task, 끝난 arm은 건너뜁니다. 멈췄으면 같은 `all` 명령을 다시 실행합니다. 멈출 때는 PID를 지정해 `kill -TERM`으로 내립니다.
- **실행 중에는 `scripts/run_b2cf.sh`와 `ver1/boost_cf.py`를 고치지 않습니다.** 코드가 틀렸다고 보이면 고치지 말고 보고합니다.
- **끝났는지 기다리는 명령에 `pgrep -f "<스크립트 이름>"`을 쓰지 않습니다.** 그 명령 자신이 걸려서 끝나지 않습니다. `progress.txt`에 `COMPLETE` 또는 `NOT COMPLETE`가 찍혔는지로 판단합니다.

## 4. 지켜보기와 보고

```bash
scripts/run_b2cf.sh <server> status          # 구성마다: boosting은 round, 계수 합, clip·cap에 걸린 수. 평가는 끝난 task 수
tail -n 30 logs/b2cf/<server>/progress.txt   # 시작, 끝, 복원, fewshot 복사, 실패 기록
scripts/run_b2cf.sh <server> summary         # boosting, held-out, 성공률 표
```

- **보고는 한국어로, 시각은 KST로 씁니다.** 로그의 시각은 서버 시계(UTC일 수 있음)입니다.
- **boosting이 끝나면 먼저 보고합니다.** 구성마다 `logs/b2cf/<server>/boost_<cf3g|cf1g>_<group>.log`의 마지막 두 줄에 다음이 있습니다.
  - 채택된 feedback 수, 계수와 그 합
  - **상한에 걸린 수**(`bounds {'clip': …, 'cap': …, 'interior': …}`). `cf1g`에서 `clip`은 α = 1을 뜻합니다.
  - 감소량이 0.001 미만이라 채택되지 않은 후보 수(로그의 `BELOW min_gain`)
  - 멈춘 이유
  - 학습 loss와 첫 선택의 전후: 평균한 분포의 값과 `T = 0 policy` 줄의 값 둘 다
  - boosting에 걸린 시간
- **held-out 비교가 끝나면 그 숫자를 보고합니다.** `(i)`가 feedback 없음, `(c)`가 이 구성입니다.
- **중간 결과로 결론을 내리지 않습니다.** 쉬운 task가 먼저 끝납니다.

## 5. 결과를 읽을 때 알아야 할 것

아래는 고장이 아닙니다. 고치려 하지 말고 숫자를 그대로 보고합니다.

- **`cf3g`에서 채택된 α가 대부분 1/3(clip)이면 그 자체가 보고할 결과입니다.** 그 경우 계수를 정한 것은 line search가 아니라 clip이라는 뜻입니다. 사용자가 경고 신호로 보기로 한 값이니 비율을 꼭 적습니다(ALFWorld `cf3`: 13개 중 10개).
- **`cf1g`는 round 1에서 α = 1을 받고 끝날 수 있습니다.** 그러면 cross-fitting만으로는 α가 소진되는 것을 막지 못한다는 뜻입니다. 고장이 아니니 그대로 보고합니다.
- **round 1에서 끝날 수 있습니다.** 채택할 수 있는 후보가 없으면 그 round에서 멈춥니다(`no eligible candidate`). 그러면 `ens`는 `fewshot`과 같은 policy입니다. 그대로 평가하고 보고합니다.
- **α는 demonstration 하나로 정합니다.** WebArena는 그 step이 5개 안팎이라 값이 흔들립니다.
- **loss 크기:** 평균한 분포에서 step당 loss는 2~6 수준입니다. 지난 thought 하나짜리 실험과 비교할 값은 `T = 0 policy` 줄입니다.
- **평균한 분포에서 loss가 줄어도 `T = 0 policy`의 loss나 첫 선택은 나빠질 수 있습니다.** 계수는 평균한 분포에서 정하고, 평가는 thought 하나로 하기 때문입니다.
- **WebArena는 class set이 커집니다.** sampling한 thought가 고른 action이 모두 들어가기 때문입니다(결과 파일의 `class_sets`). 그래서 전체 평균 loss가 오히려 오를 수 있습니다.
- **같은 구성을 다시 돌려도 숫자가 조금 다를 수 있습니다.**

## 6. 예상 시간

어림값입니다. 근거는 다음과 같습니다.
- **지난 실측:** ALFWorld `fix1ts` boosting은 방 하나에 0.2~0.44시간/round였습니다(s5090). WebArena `fix1tsh` shopping_admin은 0.45시간/round(s5090)였고, 3090에서는 약 0.8시간/round였습니다.
- **round당 계산:** 후보마다 demonstration 하나에서만 평가하므로 지난 실험의 약 55%입니다.
- **round 수:** clip 때문에 α를 다 쓰려면 적어도 3 round가 걸리고, 최대 10 round입니다.

- **실측(`cf3`, s5090 ALFWorld):** 방마다 3~4 round에 24~56분이었습니다.
- 구성이 두 개라 boosting과 `ens`가 같은 vLLM에서 두 배로 돕니다.

| 서버 | boosting (두 구성) | 평가(`ens` 두 개, held-out 두 개) | 전체 |
|---|---|---|---|
| s5090 ALFWorld | 약 1~1.5시간 (`cf3g` bedroom, `cf1g` 방 4개) | `cf1g` 134 task + `cf3g` bedroom task, 약 2시간 | 3~3.5시간 |
| a3090 shopping (10 step) | 1~3시간 (포트당 구성 하나) | 두 구성 동시 약 2.5시간 | 3.5~5.5시간 |
| b3090 shopping_admin, reddit (15, 19 step) | 3~7시간 (조합 4개, 포트 2개) | 네 job 동시 약 3.5시간 | 6~10시간 |
| r4090 gitlab (17 step, 포트 1개) | 2~6시간 (포트 하나에 두 구성) | 두 구성 동시 약 3시간 | 5~9시간 |

- **`smoke`의 round 1 시간 × 예상 round 수가 위 boosting 범위를 크게 넘으면** `all` 전에 사용자에게 알립니다.
- **boosting만 6시간을 넘기면** 그때의 `status`와 함께 사용자에게 알립니다. boosting 시간은 이 실험의 성패 조건입니다.

## 7. 끝난 뒤

`progress.txt`에 `COMPLETE <server> <stage> cf3g cf1g`가 찍히면 다음을 합니다.

```bash
scripts/run_b2cf.sh <server> summary
scripts/run_b2cf.sh <server> export    # data/b2cf_boost/<env>/<구성>/ 와 docs/results/b2cf_<server>.json 을 씁니다
```

**커밋**
- **`export`가 쓴 파일을 사용자에게 알리고, 커밋할지 묻습니다.** 이 두 가지만 커밋 대상입니다. `runs/`는 커밋하지 않습니다.
- `main`에 바로 커밋합니다. 서버마다 파일 이름이 달라 충돌하지 않습니다.
- 커밋 메시지 형식: `b2cf: <server> <ALFWorld|WebArena> results (cf3g and cf1g, cross-fitted boosting with and without the clip: <group> boosting, held-out, ens N tasks each, fewshot reused from b2ts; run at <hash>)`
- 커밋 메시지에 Claude 관련 trailer를 넣지 않습니다. `git push`는 사용자가 합니다.

**함께 보고할 것**
- `summary` 결과
- 구성마다 채택된 feedback 수, 상한에 걸린 비율, `T = 0 policy` 줄
- boosting 시간
- `fewshot`을 복사했는지, 이 서버에서 돌렸는지
- 실패했다가 다시 돌린 job
- `progress.txt`에 찍힌 git commit
- 복원 줄의 디스크 변화
- 시작과 끝 시각(KST)

**vLLM 서버는 내리지 않고 둡니다.** 내릴지는 사용자가 정합니다.

네 서버의 파일이 모이면 s5090에서 표를 하나로 만듭니다. 비교 기준은 다음과 같습니다.
- 각 서버의 `fewshot`(b2ts와 같은 결과)
- `fix1ts`: ALFWorld 75 → 81, WebArena 34 → 36
