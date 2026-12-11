# boosting2 수정안 실험 (b2fix, ALFWorld) — 서버별 실행 안내

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 runbook입니다. 실행 스크립트는 `scripts/run_b2fix.sh`이고, 구현은 `ver1/boost2.py`입니다. 여기 없는 규칙(실패했을 때, 하지 않는 것)은 `GUIDE_b2.md` 7절과 8절을 그대로 따릅니다.

## 0. 무엇을, 왜 하나

첫 실험(`GUIDE_b2.md`)에서 boosting2는 feedback 없는 policy보다 낮았습니다(ALFWorld `main`: 72 → 65). 원인을 두 층으로 나눴고, 이번 실험은 층마다 처방을 넣어 봅니다.

| 층 | 원인 | 처방 | 옵션 |
|---|---|---|---|
| 1 | 계수를 3~13 step에서 정해, 나머지 step에서 loss가 올랐습니다 | line search를 `B_k` 밖의 모든 step에서 합니다 | `--score_unit step` |
| 1 | 계수 합이 1을 넘어 기본 policy가 거꾸로 작용했습니다 | line search 구간을 `[0, min(1, 1 − 지금까지의 계수 합)]`으로 합니다 | `--alpha_sum_cap 1` |
| 1 | 같은 step을 여러 round에서 다시 읽었습니다 | 채택된 round의 step도 후보에서 뺍니다 | `--no_repick` |
| 2 | ReAct 형태에서는 확률이 한 action에 몰려, loss가 줄어도 첫 선택이 바뀌지 않습니다. feedback이 고친 step과 망가뜨린 step의 수가 비슷했습니다 | round마다 feedback 후보를 3개 받고, "첫 선택을 expert action으로 바꾼 step 수 − expert action에서 벗어나게 한 step 수"가 양수인 것 중 가장 큰 것만 채택합니다 | `--candidates 3 --adopt edge` |

**구성(config).**

| 이름 | 내용 |
|---|---|
| `fix1` | 층 1의 세 가지만 |
| `fix12` | `fix1` + 층 2 |
| `fix12_s1` | `fix12`를 `--seed 1`로. feedback이 달라질 때 결과가 얼마나 움직이는지 봅니다 |
| `fix12nc` | `fix12`에서 계수 합 제한만 뺀 것 |

고정된 것: ALFWorld만, Qwen3-8B bf16, ReAct 형태(`--policy think`), demonstration 3개를 prompt에 넣음(첫 실험의 `main` 조건), B = 2, round 10번, task마다 1회. 바꾸지 않습니다.

## 1. 이 서버가 맡는 것

| 서버 | vLLM | 구성 |
|---|---|---|
| `s5090` | `alf2`: 8B :8004, :8006 | `fix12` |
| `r4090` | `alf2`: 8B :8004, :8006 | `fix12_s1` |
| `b3090` | `alf4`: 8B :8004, :8006, :8012, :8014 | `fix1` |
| `a3090` | `alf4`: 8B :8004, :8006, :8012, :8014 | `fix12nc` |

서버마다 하는 일은 같습니다.

1. 방 4개의 boosting (방을 vLLM 서버에 나눠서).
2. `ens` arm 134 task. 짝수 번째와 홀수 번째 task를 서로 다른 vLLM 서버에서 돕니다.
3. held-out 비교: 방마다 D에 없는 demonstration 10개의 step에서 feedback 없음 / 이 구성.
4. `fewshot` arm 134 task. 같은 서버에서 잰 feedback 없는 policy의 성공률입니다.

다른 서버의 구성을 대신 돌리지 않습니다.

## 2. 시작 전 점검 (아무것도 바꾸지 않음)

하나라도 어긋나면 멈추고 사용자에게 묻습니다.

1. **코드:** `git pull` 뒤 `git log --oneline -1`을 보고합니다. `git status --short`에 고친 파일이 없어야 합니다(추적되지 않은 결과 파일은 괜찮습니다).
2. **이 서버에서 돌고 있는 것:** `nvidia-smi`와 `ps -eo pid,etime,args | grep -E "vllm|run_b2|run_rollouts|python" | grep -v grep`으로 봅니다.
   - **`scripts/run_b2.sh`나 `scripts/run_rollouts.sh`의 작업이 아직 돌고 있으면 시작하지 않습니다.** 무엇이 돌고 있는지 보고하고, 기다릴지 사용자에게 묻습니다. a3090은 첫 실험의 WebArena가 끝나지 않았을 수 있습니다.
   - `run_rollouts.sh <server> after_b2`가 대기 중이면, 이 실험이 도는 동안에도 계속 기다립니다(프로세스 이름으로 판단하기 때문입니다). 그대로 둡니다.
   - 다른 폴더(`/workspace/boosting_exp` 등)의 실험이 GPU를 쓰고 있으면 사용자에게 묻기 전에는 GPU를 쓰는 phase를 실행하지 않습니다.
3. **포트에 떠 있는 서버:** `curl -s localhost:<port>/v1/models`로 :8000, :8002, :8004, :8006, :8012, :8014를 봅니다.
   - 8B 서버가 표의 포트에 그대로 떠 있으면 다시 띄우지 않고 씁니다.
   - 32B 서버(:8000, :8002)가 떠 있으면 GPU 메모리가 모자랍니다. 그 서버를 쓰는 작업이 없는지 확인하고, 내려도 되는지 사용자에게 한 번 확인한 뒤 **PID를 지정해** `kill -TERM <pid>`로 내립니다. `pkill -f`는 쓰지 않습니다.
4. **환경:** `/workspace/venvs/{jitrl,vllm}`과 `ALFWORLD_DATA`(기본 `/workspace/alfworld_data`)가 있어야 합니다. 없으면 설치하지 말고 보고합니다.

## 3. 실행 순서

```bash
scripts/run_b2fix.sh <server> serve    # 이 서버의 8B vLLM(bf16). 이미 떠 있으면 건너뜁니다
scripts/run_b2fix.sh <server> check    # 마지막 줄이 "check passed (<구성>: <옵션>)"
setsid nohup scripts/run_b2fix.sh <server> all > logs/<server>_b2fix.out 2>&1 &
```

- **`check`가 확인하는 것:** 포트마다 `qwen3-8b`가 떠 있는지, bf16인지, 데이터 파일의 sha256, ALFWorld 게임이 열리는지, 단위 테스트.
- **`all`은 서버에서 한 번에 하나만 실행합니다.** 시작할 때 이전 실행의 job 점유 기록(`logs/b2fix/<server>/claims`)을 지웁니다.
- **재시작:** 끝난 boosting, 끝난 task, 끝난 job은 건너뜁니다. 멈췄으면 같은 `all` 명령을 다시 실행합니다.
- **실행 중에는 `scripts/run_b2fix.sh`를 고치지 않습니다.**

## 4. 지켜보기와 보고

```bash
scripts/run_b2fix.sh <server> status          # boosting은 방별 round와 계수 합, 평가는 끝난 task 수
tail -n 30 logs/b2fix/<server>/progress.txt   # 시작, 끝, 실패 기록
scripts/run_b2fix.sh <server> summary         # boosting, held-out, 성공률 표
```

- **보고는 한국어로, 시각은 KST로 씁니다.** 로그의 시각은 서버 시계(UTC일 수 있음)입니다.
- **boosting이 끝나면 먼저 보고합니다.** 방별로 채택된 feedback 수, 계수와 그 합, 학습 loss와 첫 선택의 전후, 채택 기준에서 탈락한 round 수(`rounds rejected by the edge rule`)입니다.
- **held-out 비교가 끝나면 그 숫자를 보고합니다.** `(i)`가 feedback 없음, `(c)`가 이 구성입니다.
- **중간 결과로 결론을 내리지 않습니다.** 쉬운 task가 먼저 끝납니다.

## 5. 결과를 읽을 때 알아야 할 것

고장이 아니므로 고치려 하지 말고 숫자를 그대로 보고합니다.

- **채택된 feedback이 0개인 방이 있을 수 있고, 첫 실험보다 자주 그럴 것입니다.** `fix12` 계열은 후보 3개가 모두 기준에서 탈락하면 그 round를 버립니다. 그 방의 `ens`는 `fewshot`과 같아집니다.
- **10 round를 채우기 전에 멈출 수 있습니다.** 계수 합이 1에 닿으면 `stop: coefficient sum at the cap`으로 끝납니다(`fix12nc`는 해당 없음).
- **boosting 로그에 round마다 후보가 세 줄씩 찍힙니다.** `edge=+2 (+5 -3)`은 그 feedback 하나만 넣었을 때 첫 선택이 expert action으로 바뀐 step이 5개, 벗어난 step이 3개라는 뜻입니다.
- **계수가 0보다 큰데 채택되지 않은 round가 있습니다**(`not adopted (edge)`). loss는 줄지만 망가뜨리는 step이 더 많은 feedback입니다.
- **같은 구성을 다시 돌려도 숫자가 조금 다를 수 있습니다.** 같은 방법도 134 task 중 ±4개쯤 흔들립니다.

## 6. 예상 시간

어림값입니다. 첫 실험의 실측(s5090: held-out 23분, `fewshot` 21분, `ens` 약 2시간)에서 계산했습니다.

| 구성 | 예상 |
|---|---|
| `fix1` | boosting 20~40분, 전체 3~4시간 |
| `fix12`, `fix12_s1`, `fix12nc` | boosting 1~2시간(후보가 3배), 전체 4~5시간 |

서버 전체가 8시간을 넘길 것 같으면 그때의 `status`와 함께 사용자에게 알립니다.

## 7. 끝난 뒤

`progress.txt`에 `COMPLETE <server> <구성>`이 찍히면 다음을 합니다.

```bash
scripts/run_b2fix.sh <server> summary
scripts/run_b2fix.sh <server> export    # data/b2fix_boost/alf/<구성>/ 와 docs/results/b2fix_<server>.json 을 씁니다
```

- **`export`가 쓴 파일을 사용자에게 알리고, 커밋할지 묻습니다.** 이 두 가지만 커밋 대상입니다. `runs/`는 커밋하지 않습니다.
  - `main`에 바로 커밋합니다. 서버마다 파일 이름이 달라 충돌하지 않습니다.
  - 커밋 메시지에 Claude 관련 trailer를 넣지 않습니다. `git push`는 사용자가 합니다.
- **함께 보고할 것:** `summary` 결과, 실패했다가 다시 돌린 job, `progress.txt`에 찍힌 git commit, 시작과 끝 시각(KST).

네 서버의 파일이 모이면 s5090에서 표를 하나로 만듭니다. 비교 기준은 첫 실험의 `main`(b3090: feedback 없음 72, boosting2 65)과 각 서버의 `fewshot`입니다.
