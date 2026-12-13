# thought sampling + 계수 축소(shrinkage) 실험 (b2tsh, WebArena-Lite) — 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 스크립트는 `scripts/run_b2tsh.sh`이고, 구현은 `ver1/boost2.py`(`--sampled_policy`, `--shrink`)와 `boost/think.py`(`SampledThinkPolicy`)입니다. 여기 없는 규칙(실패했을 때, 하지 않는 것)은 `GUIDE_b2.md` 7절과 8절을 그대로 따릅니다.

## 0. 무엇을, 왜 하나

지난 실험(`fix1ts`, `GUIDE_b2ts.md`)은 boosting 계산에 쓰는 확률을 thought 8개의 평균으로 바꾸고, 채택은 boosting 원래 규칙(line search가 α > 0, 후보 3개 중 loss를 가장 많이 줄인 것)으로 했습니다.

WebArena에서는 네 사이트 중 세 곳이 **round 1의 feedback 하나로 끝났습니다.**

- 학습 step이 사이트마다 10~19개뿐이라 반대로 막는 step이 없었습니다. 그래서 line search가 계수 상한 1.0까지 갔고, 계수 합 ≤ 1 제한 때문에 round 1에서 예산을 다 썼습니다.
- 그 feedback 중 둘(shopping, reddit)은 "답을 더 자세히 써라" 같은 문체 feedback이었습니다. 다음 round라면 다른 step(판단 오류)에서 feedback을 쓸 수 있었는데, 그 기회가 없었습니다.

이번 실험은 **계수 축소(shrinkage, Friedman 2001)** 하나만 더합니다.

- 채택된 feedback의 계수 = 0.5 × line search가 찾은 계수
- round 1의 feedback이 예산의 절반만 쓰므로, 남은 round에서 다른 step의 feedback이 들어갈 수 있습니다.

채택 규칙, writer, B 선택, 평가는 바뀌지 않습니다.

| 단계 | `fix1ts` (지난 실험) | `fix1tsh` (이번) |
|---|---|---|
| boosting의 확률 | thought 8개 평균 | 같음 |
| 채택 | α > 0, 후보 3개 중 loss 감소가 가장 큰 것 | 같음 |
| 채택된 계수 | line search 값 그대로 | **line search 값 × 0.5** |
| 평가(`ens`, `fewshot`), held-out | thought 하나(T = 0) | 같음 |

평가하는 정책이 그대로이므로 baseline은 다시 돌리지 않습니다.

| 항목 | 값 |
|---|---|
| 구성 | `fix1tsh`: `--score_unit step --alpha_sum_cap 1 --no_repick --candidates 3 --sampled_policy --thought_samples 8 --shrink 0.5` |
| 평가 arm | `ens`(boosting 결과), `fewshot`(feedback 없는 policy, 같은 서버에서) |
| 평가 세트 | WebArena-Lite 129 task, task마다 1회 |

고정된 것: ReAct 형태, prompt에 demonstration 3개(D = `pool[:3]`), B = 2, round 10번, seed 0, Qwen3-32B-AWQ bf16. 바꾸지 않습니다.

이번에는 **WebArena만** 돌립니다. ALFWorld는 WebArena 결과를 본 뒤 같은 구성으로 따로 돌립니다.

## 1. 이 서버가 맡는 것

| 서버 | vLLM | 맡는 것 |
|---|---|---|
| `s5090` | `wa2`: 32B :8000, :8002, set a b c | WebArena **shopping_admin** 35 task |
| `a3090` | `wa_pairs`: 32B :8000, :8002, set a b | WebArena **shopping** 45 task |
| `b3090` | `wa_pairs`: 32B :8000, :8002, set a b | WebArena **gitlab** 30 task |
| `r4090` | `wa_tp`: 32B :8000, set a b | WebArena **reddit** 19 task |

지난 실험과 배정이 다릅니다. 가장 무거운 사이트(shopping_admin: round당 boosting이 가장 길고 `ens`가 task당 가장 느림)를 가장 빠른 s5090에, 가장 가벼운 reddit을 가장 느린 r4090에 둡니다. 네 서버 모두 `STAGE` 기본값이 `web`입니다.

서버마다 하는 일은 같습니다.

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
   - 32B 서버가 표의 포트에 그대로 떠 있으면 다시 띄우지 않고 씁니다.
   - **8B 서버가 떠 있으면 32B를 올릴 GPU 메모리가 모자랍니다.** 그 서버를 쓰는 작업이 없는지 확인하고, 내려도 되는지 사용자에게 한 번 확인한 뒤 **PID를 지정해** `kill -TERM <pid>`로 내립니다. `pkill -f`는 쓰지 않습니다.
4. **환경:** `/workspace/venvs/{jitrl,webarena,vllm}`, `third_party/jitrl`, 복원 연결 파일(`third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json`)이 있어야 합니다. 없으면 설치하지 말고 보고합니다.
5. **디스크:** `df -h /`를 보고합니다. 50 GB 미만이면 시작하지 않습니다.

## 3. 실행 순서

```bash
scripts/run_b2tsh.sh <server> serve    # 이 서버의 32B vLLM(bf16). 이미 떠 있으면 건너뜁니다
scripts/run_b2tsh.sh <server> check    # 마지막 줄이 "check passed (web fix1tsh: <옵션>)"
scripts/run_b2tsh.sh <server> smoke    # 맡은 사이트의 boosting 1 round + 복원 1회 + fewshot task 1개 (runs/b2tsh_smoke)
setsid nohup scripts/run_b2tsh.sh <server> all > logs/<server>_b2tsh.out 2>&1 &
```

- **`check`가 확인하는 것:** 포트마다 `qwen3-32b`가 떠 있는지, bf16인지, KV cache(32,768 token 이상), 데이터 파일의 sha256, webarena venv, set별 사이트 URL, 복원 연결(plan만), 디스크, 단위 테스트.
  - 맡은 사이트가 모든 set에서 응답해야 합니다. `DOWN`이 나오면 사이트를 직접 띄우지 말고 보고합니다.
- **`smoke`가 통과해야 `all`을 시작합니다.** `smoke`가 찍는 다음 줄들을 보고합니다.
  - `boosting on the mean over 8 sampled thoughts (T = 0.7, smoothing 0.111)`: thought sampling이 돌았다는 표시입니다.
  - `candidate N: alpha …, loss reduction …, chosen …`: 후보 3개의 결과입니다. 여기의 alpha는 line search 값(축소 전)입니다. 셋 다 `chosen False`이면 셋 모두 α = 0이었다는 뜻이고, 고장이 아닙니다.
  - `adopted: alpha A = line search B x shrink 0.5`: **A가 B의 절반이어야 합니다.** 아니면 `all`을 시작하지 말고 보고합니다.
  - `T = 0 policy on the training steps: loss A -> B, first choice C -> D`: 평가에 쓰일 정책(thought 하나)으로 학습 step을 다시 잰 값입니다.
  - `restored <site> set <set> (disk free on /: A GB -> B GB)`: 복원은 교체된 container를 남기지 않습니다. A에서 B로 5 GB 넘게 줄었으면 `all`을 시작하지 말고 보고합니다.
- **`all`은 서버에서 한 번에 하나만 실행합니다.** 시작할 때 이전 실행의 job 점유 기록(`logs/b2tsh/<server>/web_claims`)을 지웁니다.
- **재시작:** 끝난 boosting, 끝난 task, 끝난 arm은 건너뜁니다. 멈췄으면 같은 `all` 명령을 다시 실행합니다. 멈출 때는 PID를 지정해 `kill -TERM`으로 내립니다.
- **실행 중에는 `scripts/run_b2tsh.sh`를 고치지 않습니다.** 코드가 틀렸다고 보이면 고치지 말고 보고합니다.
- **끝났는지 기다리는 명령에 `pgrep -f "<스크립트 이름>"`을 쓰지 않습니다.** 그 명령 자신이 걸려서 끝나지 않습니다. `progress.txt`에 `COMPLETE` 또는 `NOT COMPLETE`가 찍혔는지로 판단합니다.

## 4. 지켜보기와 보고

```bash
scripts/run_b2tsh.sh <server> status          # boosting은 round와 계수 합, 평가는 끝난 task 수
tail -n 30 logs/b2tsh/<server>/progress.txt   # 시작, 끝, 복원, 실패 기록
scripts/run_b2tsh.sh <server> summary         # boosting, held-out, 성공률 표
```

- **보고는 한국어로, 시각은 KST로 씁니다.** 로그의 시각은 서버 시계(UTC일 수 있음)입니다.
- **boosting이 끝나면 먼저 보고합니다.**
  - 채택된 feedback 수와 각 feedback의 계수(축소 후), 계수 합
  - 학습 loss와 첫 선택의 전후: 평균한 분포의 값과 `T = 0 policy` 줄의 값 둘 다
  - 출처: `logs/b2tsh/<server>/boost_fix1tsh_<site>.log`의 `adopted alpha=… (line search … x 0.5)` 줄과 마지막 두 줄
- **held-out 비교가 끝나면 그 숫자를 보고합니다.** `(i)`가 feedback 없음, `(c)`가 이 구성입니다.
- **중간 결과로 결론을 내리지 않습니다.** 쉬운 task가 먼저 끝납니다.

## 5. 결과를 읽을 때 알아야 할 것

고장이 아니므로 고치려 하지 말고 숫자를 그대로 보고합니다.

- **round가 지난 실험보다 많아집니다.** 계수 합이 1에 닿기까지 여러 round가 필요합니다. 10 round를 다 쓰거나, B로 뽑을 step이 떨어져 `no candidate step left`로 끝날 수 있습니다.
- **뒤 round의 계수는 작습니다.** 계수 합 ≤ 1 안에서 매번 절반씩 쓰므로 round 2의 최대는 0.25, round 3은 0.125입니다.
- **로그의 `alpha=`는 두 가지입니다.** `candidate` 줄의 값은 line search 값(축소 전)이고, `adopted alpha=` 줄과 결과 파일의 `feedbacks[].alpha`가 실제로 쓰는 값(축소 후)입니다. 결과 파일의 `alpha_line_search`가 축소 전 값입니다.
- **loss의 크기가 thought 하나일 때와 다릅니다.** 평균한 분포에서는 step당 loss가 1~5 수준입니다. 평가 정책과 비교할 값은 `T = 0 policy` 줄입니다.
- **로그의 `edge=+2 (+6 -4)`는 기록일 뿐이고 채택에 쓰지 않습니다.**
- **같은 구성을 다시 돌려도 숫자가 조금 다를 수 있습니다.**

## 6. 예상 시간

어림값입니다. 지난 실험(`fix1ts`)의 같은 사이트 실측에서 잡았고, round가 늘어나는 만큼 boosting을 길게 잡았습니다.

| 서버 | boosting | arm 둘 (두 set에서 동시에) | 합계 |
|---|---|---|---|
| s5090 shopping_admin 35 | 1.5~2.5시간 | 2.5~3시간 | 4~5.5시간 |
| a3090 shopping 45 | 0.5~1.5시간 | 3~4시간 | 4~5.5시간 |
| b3090 gitlab 30 | 1.5~3시간 | 3~4시간 | 4.5~6.5시간 |
| r4090 reddit 19 | 0.5~1.5시간 | 2~2.5시간 | 3~4시간 |

서버 전체가 8시간을 넘길 것 같으면 그때의 `status`와 함께 사용자에게 알립니다.

## 7. 끝난 뒤

`progress.txt`에 `COMPLETE <server> web fix1tsh`가 찍히면 다음을 합니다.

```bash
scripts/run_b2tsh.sh <server> summary
scripts/run_b2tsh.sh <server> export    # data/b2tsh_boost/web/fix1tsh/ 와 docs/results/b2tsh_<server>.json 을 씁니다
```

- **`export`가 쓴 파일을 사용자에게 알리고, 커밋할지 묻습니다.** 이 두 가지만 커밋 대상입니다. `runs/`는 커밋하지 않습니다.
  - `main`에 바로 커밋합니다. 서버마다 파일 이름이 달라 충돌하지 않습니다.
  - 커밋 메시지 형식: `b2tsh: <server> WebArena results (fix1tsh, sampled thoughts + shrink 0.5: <site> boosting, held-out, ens/fewshot N tasks; run at <hash>)`.
  - 커밋 메시지에 Claude 관련 trailer를 넣지 않습니다. `git push`는 사용자가 합니다.
- **함께 보고할 것:** `summary` 결과, 채택된 feedback 수와 계수, `T = 0 policy` 줄, 실패했다가 다시 돌린 job, `progress.txt`에 찍힌 git commit, 복원 줄의 디스크 변화, 시작과 끝 시각(KST).
- **32B 서버는 내리지 않고 둡니다.** 내릴지는 사용자가 정합니다.

네 서버의 파일이 모이면 s5090에서 표를 하나로 만듭니다. 비교 기준은 각 서버의 `fewshot`, 지난 실험 `fix1ts`(WebArena 34 → 36: shopping 11 → 13, shopping_admin 9 → 8, gitlab 10 → 10, reddit 4 → 5), 그리고 baseline(ReAct 36, ACE 36, AWM 35, JitRL 33, ReasoningBank 31)입니다.
