# thought를 sampling해서 boosting하는 실험 (b2ts, ALFWorld와 WebArena-Lite) — 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 스크립트는 `scripts/run_b2ts.sh`이고, 구현은 `ver1/boost2.py`(`--sampled_policy`)와 `boost/think.py`(`SampledThinkPolicy`)입니다. 여기 없는 규칙(실패했을 때, 하지 않는 것)은 `GUIDE_b2.md` 7절과 8절을 그대로 따릅니다.

## 0. 무엇을, 왜 하나

boosting2는 ReAct 형태(`--policy think`)입니다. step마다 thought를 temperature 0으로 한 번 쓰고 그 뒤의 action 확률을 계산합니다. 이 형태에서는 확률이 action 하나에 몰려서(첫 선택 확률이 0.99를 넘는 step이 93%), 행동을 바꾸지 못하는 feedback도 꼬리 값만 움직여 loss를 줄였습니다. 지난 수정판(`fix12`)은 이를 거르려고 "첫 선택 순이득" 채택 기준을 따로 넣었습니다.

이번 실험은 그 기준을 빼고, **boosting 계산에 쓰는 확률을 thought 8개의 평균으로 바꿉니다.**

- step마다 thought를 temperature 0.7로 8번 뽑고, 각 thought 뒤의 action 확률을 평균합니다. 모든 action에 고르게 퍼진 가상의 thought 하나를 더해 9개로 평균합니다(8개로는 1/8보다 작은 확률을 구분할 수 없기 때문입니다).
- step별 loss, feedback의 효과 h, 계수 α의 line search를 모두 이 평균한 확률로 계산합니다.
- 채택은 boosting 원래 규칙입니다. round마다 후보 3개를 쓰고, line search가 α > 0을 준 후보 중 loss를 가장 많이 줄인 것을 채택합니다. 순이득(edge) 기준은 쓰지 않습니다.

| 단계 | thought | 지난 수정판(`fix12`)과의 차이 |
|---|---|---|
| boosting (loss, h, α, 채택) | step마다 8번 sampling한 평균 | **바뀜** |
| 평가(`ens`, `fewshot`), held-out 비교 | temperature 0으로 1번 | 같음 |

평가하는 정책이 그대로이므로 baseline은 다시 돌리지 않습니다.

| 항목 | 값 |
|---|---|
| 구성 | `fix1ts` 하나: `--score_unit step --alpha_sum_cap 1 --no_repick --candidates 3 --sampled_policy --thought_samples 8` |
| 평가 arm | `ens`(boosting 결과), `fewshot`(feedback 없는 policy) |
| 평가 세트 | ALFWorld valid_unseen 134 task, WebArena-Lite 129 task, task마다 1회 |

고정된 것: ReAct 형태, prompt에 demonstration 3개(D = `pool[:3]`), B = 2, round 10번, seed 0, ALFWorld는 Qwen3-8B, WebArena는 Qwen3-32B-AWQ, 둘 다 bf16. 바꾸지 않습니다.

## 1. 이 서버가 맡는 것

| 서버 | vLLM | 맡는 것 |
|---|---|---|
| `s5090` | `alf2`: 8B :8004, :8006 | ALFWorld 전부(`STAGE=alf`, 이미 실행 중) |
| `a3090` | `wa_pairs`: 32B :8000, :8002, set a b | WebArena **shopping** 45 task |
| `b3090` | `wa_pairs`: 32B :8000, :8002, set a b | WebArena **shopping_admin** 35 task와 **reddit** 19 task |
| `r4090` | `wa_tp`: 32B :8000, set a b | WebArena **gitlab** 30 task |

지난 실험(`GUIDE_b2score.md`)과 사이트 배정이 다릅니다. b3090은 두 사이트를 같이 돌리고, r4090은 gitlab을 맡습니다.

a3090, b3090, r4090은 WebArena만 합니다(`STAGE` 기본값이 `web`). 서버마다 하는 일은 같습니다.

1. 맡은 사이트의 boosting. 사이트 container를 쓰지 않습니다.
2. boosting이 끝나면 container set마다 arm 하나를 맡습니다. arm을 시작하기 전에 그 set의 사이트를 복원합니다.
3. held-out 비교: D에 없는 demonstration 10개의 step에서 feedback 없음 / 이 구성. arm과 같이 돕니다.

다른 서버의 사이트를 대신 돌리지 않습니다.

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

하나라도 어긋나면 멈추고 사용자에게 묻습니다.

1. **코드:** `git pull` 뒤 `git log --oneline -1`을 보고합니다. `git status --short`에 고친 파일이 없어야 합니다(추적되지 않은 결과 파일은 괜찮습니다).
2. **이 서버에서 돌고 있는 것:** `nvidia-smi`와 `ps -eo pid,etime,args | grep -E "vllm|run_b2|run_rollouts|run_skill|launch_skill|python" | grep -v grep`으로 봅니다.
   - **`scripts/run_*.sh`의 다른 작업이 돌고 있으면 시작하지 않습니다.** 무엇이 돌고 있는지 보고하고, 기다릴지 사용자에게 묻습니다.
   - **다른 폴더(`/workspace/boosting_exp` 등)의 실험이 vLLM 서버나 GPU를 쓰고 있으면** 그 서버에 요청을 보내지 않고, 사용자에게 묻기 전에는 GPU를 쓰는 phase를 실행하지 않습니다.
3. **포트에 떠 있는 서버:** `curl -s localhost:<port>/v1/models`로 :8000, :8002, :8004, :8006, :8012, :8014를 봅니다.
   - 32B 서버가 표의 포트에 그대로 떠 있으면 다시 띄우지 않고 씁니다(지난 실험 뒤 내리지 않았다면 떠 있습니다).
   - **8B 서버가 떠 있으면 32B를 올릴 GPU 메모리가 모자랍니다.** 그 서버를 쓰는 작업이 없는지 확인하고, 내려도 되는지 사용자에게 한 번 확인한 뒤 **PID를 지정해** `kill -TERM <pid>`로 내립니다. `pkill -f`는 쓰지 않습니다.
4. **환경:** `/workspace/venvs/{jitrl,webarena,vllm}`, `third_party/jitrl`, 복원 연결 파일(`third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json`)이 있어야 합니다. 없으면 설치하지 말고 보고합니다.
5. **디스크:** `df -h /`를 보고합니다. 50 GB 미만이면 시작하지 않습니다.

## 3. 실행 순서

```bash
scripts/run_b2ts.sh <server> serve    # 이 서버의 32B vLLM(bf16). 이미 떠 있으면 건너뜁니다
scripts/run_b2ts.sh <server> check    # 마지막 줄이 "check passed (web fix1ts: <옵션>)"
scripts/run_b2ts.sh <server> smoke    # 첫 사이트의 boosting 1 round(thought sampling 포함) + 복원 1회 + fewshot task 1개 (runs/b2ts_smoke)
setsid nohup scripts/run_b2ts.sh <server> all > logs/<server>_b2ts.out 2>&1 &
```

- **`check`가 확인하는 것:** 포트마다 `qwen3-32b`가 떠 있는지, bf16인지, KV cache(32,768 token 이상), 데이터 파일의 sha256, webarena venv, set별 사이트 URL, 복원 연결(plan만), 디스크, 단위 테스트.
  - b3090은 shopping_admin과 reddit 둘 다, r4090은 gitlab이 set a와 b에서 응답해야 합니다. `DOWN`이 나오면 사이트를 직접 띄우지 말고 보고합니다.
- **`smoke`가 통과해야 `all`을 시작합니다.** `smoke`가 찍는 다음 줄들을 보고합니다.
  - `boosting on the mean over 8 sampled thoughts (T = 0.7, smoothing 0.111)`: thought sampling이 돌았다는 표시입니다.
  - `candidate N: alpha …, loss reduction …, chosen …`: 후보 3개의 결과입니다. `chosen`이 셋 다 `False`이면 셋 모두 α = 0이었다는 뜻이고, 고장이 아닙니다.
  - `T = 0 policy on the training steps: loss A -> B, first choice C -> D`: 평가에 쓰일 정책(thought 하나)으로 학습 step을 다시 잰 값입니다.
  - `restored <site> set <set> (disk free on /: A GB -> B GB)`: 이 실험의 복원은 교체된 container를 남기지 않습니다. A에서 B로 5 GB 넘게 줄었으면 `all`을 시작하지 말고 보고합니다.
- **`all`은 서버에서 한 번에 하나만 실행합니다.** 시작할 때 이전 실행의 job 점유 기록(`logs/b2ts/<server>/web_claims`)을 지웁니다.
- **재시작:** 끝난 boosting, 끝난 task, 끝난 arm은 건너뜁니다. 멈췄으면 같은 `all` 명령을 다시 실행합니다. 멈출 때는 PID를 지정해 `kill -TERM`으로 내립니다.
- **실행 중에는 `scripts/run_b2ts.sh`를 고치지 않습니다.** 코드가 틀렸다고 보이면 고치지 말고 보고합니다.
- **끝났는지 기다리는 명령에 `pgrep -f "<스크립트 이름>"`을 쓰지 않습니다.** 그 명령 자신이 걸려서 끝나지 않습니다. `progress.txt`에 `COMPLETE` 또는 `NOT COMPLETE`가 찍혔는지로 판단합니다.

## 4. 지켜보기와 보고

```bash
scripts/run_b2ts.sh <server> status          # boosting은 round와 계수 합, 평가는 끝난 task 수
tail -n 30 logs/b2ts/<server>/progress.txt   # 시작, 끝, 복원, 실패 기록
scripts/run_b2ts.sh <server> summary         # boosting, held-out, 성공률 표
```

- **보고는 한국어로, 시각은 KST로 씁니다.** 로그의 시각은 서버 시계(UTC일 수 있음)입니다.
- **boosting이 끝나면 먼저 보고합니다.** 채택된 feedback 수, 계수와 그 합, 학습 loss와 첫 선택의 전후(평균한 분포의 값과 `T = 0 policy` 줄의 값 둘 다)입니다(`logs/b2ts/<server>/boost_fix1ts_<site>.log`의 마지막 두 줄).
- **held-out 비교가 끝나면 그 숫자를 보고합니다.** `(i)`가 feedback 없음, `(c)`가 이 구성입니다.
- **중간 결과로 결론을 내리지 않습니다.** 쉬운 task가 먼저 끝납니다.

## 5. 결과를 읽을 때 알아야 할 것

고장이 아니므로 고치려 하지 말고 숫자를 그대로 보고합니다.

- **loss의 크기가 지난 실험과 다릅니다.** 평균한 분포에서는 step당 loss가 2~6 수준입니다(thought 하나일 때는 20 안팎). 꼬리 값이 빠졌기 때문이고, 두 값을 직접 비교하지 않습니다. 지난 실험과 비교할 값은 `T = 0 policy` 줄입니다.
- **평균한 분포에서 loss가 줄어도 `T = 0 policy`의 loss나 첫 선택은 안 좋아질 수 있습니다.** 계수는 평균한 분포에서 정하고 평가는 thought 하나로 하기 때문입니다. 이 차이가 이번 실험이 보려는 것 중 하나이니 두 값을 그대로 보고합니다.
- **로그의 `edge=+2 (+6 -4)`는 기록일 뿐입니다.** 평균한 분포에서 그 feedback 하나만 넣었을 때 첫 선택이 전문가 action으로 바뀐 step이 6개, 벗어난 step이 4개라는 뜻이고, 채택에는 쓰지 않습니다.
- **boosting이 10 round 전에 끝날 수 있습니다.** 계수 합이 1에 닿으면 `coefficient sum at the cap`으로 끝납니다.
- **boosting이 지난 실험보다 오래 걸립니다.** 후보마다 step × 8번의 thought 생성과 채점이 붙습니다.
- **WebArena는 class set이 커집니다.** sampling한 thought가 고른 action이 모두 들어가기 때문입니다(결과 파일의 `class_sets`).
- **b3090은 두 사이트의 arm 4개가 vLLM 두 대를 나눠 씁니다.** task당 시간이 사이트 하나일 때보다 깁니다.
- **같은 구성을 다시 돌려도 숫자가 조금 다를 수 있습니다.**

## 6. 예상 시간

어림값입니다. ReAct 형태 실측(WebArena task당 `fewshot` 3~4분, `ens` 5~8분)과 s5090의 smoke(8B, 38 step, 후보 3개의 1 round가 7분)에서 잡았습니다.

| 단계 | 예상 |
|---|---|
| `smoke` | 20~40분 (boosting 1 round와 복원 포함) |
| boosting | 사이트당 0.5~2시간 |
| arm 둘 (두 set에서 동시에) | a3090 shopping 4~5시간, b3090 두 사이트 4~5시간, r4090 gitlab 3~4시간 |

서버 전체가 8시간을 넘길 것 같으면 그때의 `status`와 함께 사용자에게 알립니다.

## 7. 끝난 뒤

`progress.txt`에 `COMPLETE <server> web fix1ts`가 찍히면 다음을 합니다.

```bash
scripts/run_b2ts.sh <server> summary
scripts/run_b2ts.sh <server> export    # data/b2ts_boost/<env>/fix1ts/ 와 docs/results/b2ts_<server>.json 을 씁니다
```

- **`export`가 쓴 파일을 사용자에게 알리고, 커밋할지 묻습니다.** 이 두 가지만 커밋 대상입니다. `runs/`는 커밋하지 않습니다.
  - `main`에 바로 커밋합니다. 서버마다 파일 이름이 달라 충돌하지 않습니다.
  - 커밋 메시지 형식: `b2ts: <server> WebArena results (fix1ts, boosting on sampled thoughts: <site> boosting, held-out, ens/fewshot N tasks each; run at <hash>)`.
  - 커밋 메시지에 Claude 관련 trailer를 넣지 않습니다. `git push`는 사용자가 합니다.
- **함께 보고할 것:** `summary` 결과, 채택된 feedback 수와 `T = 0 policy` 줄, 실패했다가 다시 돌린 job, `progress.txt`에 찍힌 git commit, 복원 줄의 디스크 변화, 시작과 끝 시각(KST).
- **32B 서버는 내리지 않고 둡니다.** 내릴지는 사용자가 정합니다.

네 서버의 파일이 모이면 s5090에서 표를 하나로 만듭니다. 비교 기준은 각 서버의 `fewshot`과, ReAct 형태의 이전 결과(ALFWorld `fix1`: 69 → 75, `fix12`: 75 → 83, 70 → 70; WebArena 원안: 39 → 36)입니다.
