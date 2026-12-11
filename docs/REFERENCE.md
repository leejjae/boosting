# Self-teacher boosting: 구현 참고 문서

파일 구성, 환경, 명령, 출력 형식, 구현에서 정한 것, 확인한 것을 모아 둔 문서. 실행 순서만 필요하면 [GUIDE_v1_K3.md](../GUIDE_v1_K3.md).

`spec_ver1.md`(K-shot expert demonstration으로 policy boosting)과 `spec_ver2.md`(한 task 여러 trial에서 world model
boosting)의 구현. 벤치마크는 ALFWorld valid_unseen 전체(134 task)와 WebArena-Lite(map/wikipedia 제외 129 task).
코드의 docstring은 spec의 절 번호(예: `ver1 3.5`)로 대응을 적어 두었다.

## 구성

| 파일 | 내용 | spec |
|---|---|---|
| `boost/core.py` | gradient, 검사식, line search(bisection), refit, ensemble. LLM을 부르지 않는 순수 계산 | ver1 3.2–3.7, 부록 A–C / ver2 3.3–3.7, 3.9 |
| `boost/llm.py` | vLLM client: chat, action 문자열의 sequence log-prob, 반응 token별 top-k 분포. prefix cache 읽기 | 3.1 |
| `boost/models.py` | `Policy` (class set 위 log π), `WorldModel` (token 자리의 lumped class 분포) | ver1 3.1–3.3 / ver2 3.2, 3.3, 3.11 |
| `boost/writer.py` | 후보 feedback 작성 프롬프트(ver1: 자유 형식 note, ver2: `Condition/Action/Result`), 관찰 기록 | ver1 3.5 / ver2 3.2, 3.5, 3.9 |
| `boost/envs/alfworld.py` | TextWorld wrapper, expert, prompt (policy / world model) | |
| `boost/envs/webarena.py` | BrowserGym episode runner, 관측 텍스트, 제안, prompt. evaluator는 jitrl-release 재사용 | |
| `ver1/gen_demos_alfworld.py` | ALFWorld train split + handcoded expert → demonstration pool | ver1 2.1 |
| `ver1/gen_demos_webarena.py` | 비-Lite 단일 사이트 WebArena 태스크에서 성공한 π_θ 궤적 → demonstration pool | ver1 7 |
| `ver1/boost.py` | LOO prompt, 단계 0 진단, 라운드(d*, A, 후보, 검사, line search, 채택) | ver1 3.3–3.7, 3.10, 6.1 |
| `ver1/boost2.py` | boosting2: 모든 step의 gradient, 상위 B개 step, feedback 하나(상황·행동·근거), 읽지 않은 demonstration에서 line search, α=0이면 그 step을 빼고 계속 | boosting2 3.3–3.7, 3.10, 6.1, 6.5 |
| `ver1/stage1.py` | 검증용 demonstration에서 (i)(a)(b)(c)의 expert action log-prob | ver1 6.2 |
| `ver1/evaluate.py` | test task를 한 번씩 푼다. arm = fewshot / context / ens1 / ens | ver1 3.8, 6.3 |
| `ver2/learner.py` | task 단위 world-model boosting (계수 재조정, 라운드, 관찰 기록), action-time ensemble | ver2 3.4–3.9 |
| `ver2/run.py` | trial loop. arm = none / context / ens1 / ens, ablation flag | ver2 3.10, 6.2, 6.3 |
| `ver2/stage0.py` | (0-a) 남는 손실 (0-b) 전제 (0-c) 격차, expert demonstration으로 | ver2 6.1 |
| `analysis/summarize.py` | 성공률 / boosting 요약 표 | |
| `tests/test_core.py` | spec 부록 B의 숫자 예(검사값 0.45, α≈0.57) 등 | |

## 환경

- **venv.** ALFWorld 쪽은 `/workspace/venvs/jitrl/bin/python`(alfworld 0.4.2), WebArena 쪽은 `/workspace/venvs/webarena/bin/python`(browsergym).
  `boost/`는 numpy만 쓰므로 두 venv에서 모두 돈다.
- **LLM 서버.** `scripts/serve_vllm.sh split`(5090×2: :8000, :8002) 또는 `tp`(4090×2: :8000). 반드시
  `scripts/vllm_serve_prompt_cache.py`로 띄운다(prompt-logprob 요청이 prefix cache를 읽게 하는 wrapper, `--enable-prompt-tokens-details`).
  plain vLLM이면 모든 스크립트에 `--no_read_cache`를 준다(몇 배 느려진다). world model의 top-k는 서버의 `--max-logprobs`(기본 20)를 넘을 수 없다.
- **데이터.** `ALFWORLD_DATA`(기본 `/workspace/alfworld_data`). WebArena는 jitrl-release의 evaluator·Lite 등록·config를 쓴다:
  `third_party/jitrl/`에 필요한 파일만 복사해 두었다(`JITRL_RELEASE`로 다른 위치를 줄 수 있다; 목록은 `third_party/jitrl/README.md`). 사이트 URL은
  `common.site_urls(site_set)`(호스트 `WA_HOST_ADDR`, 기본 172.17.0.1, 세트 b/c는 포트 +10000/+20000).
- **다른 서버에 배포.** 이 저장소를 `git clone`/`git pull`하고, `alfworld_data`와 두 venv를 준비하고, 사이트 복구용
  `third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json`을 그 서버의 Docker 호스트로 만든다(git에 없음, `.example.json` 참고). 서버가 하나(tp)면 모든 명령의 `--port 8000`.
  ver1과 ver2는 시연 pool만 공유한다. WebArena는 둘 다 사이트를 복구하므로 같은 컨테이너 세트에서 동시에 돌리지 않는다.

## ver1: K-shot expert demonstration → policy boosting

```bash
cd /workspace/boosting
PY=/workspace/venvs/jitrl/bin/python
# 1) demonstration pool: task type마다 20개 (앞 10개 = D 후보, 10번부터 = 검증용)
$PY ver1/gen_demos_alfworld.py --out data/alfworld_demos.json --pool 20
# 2) 단계 0 (6.1): 남는 손실만 본다. <out>/<task_type>.json 의 stage0
$PY ver1/boost.py --env alfworld --demos data/alfworld_demos.json --K 3 --T 0 --port 8000 --out runs/v1/alf_K3_s0
# 3) boosting (task type 6개를 차례로; --groups로 나눠 포트별로 돌려도 된다)
$PY ver1/boost.py --env alfworld --demos data/alfworld_demos.json --K 3 --port 8000 --out runs/v1/alf_K3
python analysis/summarize.py boost runs/v1/alf_K3
# 4) 단계 1 (6.2): 검증용 demonstration에서 (i)(a)(b)(c)
$PY ver1/stage1.py --env alfworld --boost runs/v1/alf_K3 --demos data/alfworld_demos.json --port 8000
# 5) 단계 2 (6.3): 134 task, arm별·shard별
for arm in fewshot context ens1 ens; do for s in 0 1; do
  $PY ver1/evaluate.py --env alfworld --boost runs/v1/alf_K3 --demos data/alfworld_demos.json --arm $arm \
      --port $((8000 + 2*s)) --shard $s/2 --out runs/v1/alf_K3/eval > runs/v1/alf_K3_${arm}_$s.log 2>&1 &
done; done
python analysis/summarize.py ver1 runs/v1/alf_K3/eval
```

- `--K 1`: prompt에 demonstration 없이 boosting하고, 검사는 같은 trajectory에서 A를 뺀 step으로 한다(3.9). evaluation은
  `--eval_demos none`(가)과 `all`(나) 두 가지.
- `--no_fewshot`: ablation 6.4(boosting·evaluation 모두 demonstration 없음; evaluation에 `--eval_demos none`). 6.6의 구현 순서대로
  이 구성을 먼저 돌려 손실이 내려가고 계수가 갈리는지 보는 것을 권한다.
- 그 밖: `--refit`(3.7 기존 계수 재-line search), `--show_model_choice`(7: 모형이 고르려던 action도 writer에 보여 줌), `--m --N --T`.
- `fewshot` arm도 `--boost` 폴더가 필요하다(D와 K를 거기서 읽는다). `--T 0` 결과 폴더를 써도 된다.

### WebArena (venvs/webarena)

```bash
PYW=/workspace/venvs/webarena/bin/python
# demonstration 수집: 비-Lite 단일 사이트 태스크(526개), 성공만, 시도마다 사이트 복구. 한 번만 모아 commit한 공유 pool
scripts/collect_web_demos.sh            # 세트마다 stream 하나 → data/webarena_demos.json
$PYW ver1/boost.py --env webarena --demos data/webarena_demos.json --K 3 --port 8000 --out runs/v1/web_K3
for site in shopping shopping_admin gitlab reddit; do   # 사이트당 한 stream (DB 상태가 사이트 안에서 이어진다)
  $PYW ver1/evaluate.py --env webarena --boost runs/v1/web_K3 --demos data/webarena_demos.json --arm ens --site $site \
       --site_set a --port 8000 --out runs/v1/web_K3/eval &
done
```

`--exclude_lite_templates`를 주면 Lite와 intent template이 같은 태스크를 demonstration 후보에서 뺀다(누설 방지, 대신 수가 크게 준다).
수집(`gen_demos_webarena.py --restore`)과 ver2(`run.py --restore`)는 기본으로 시도·trial마다 사이트를 복구한다(바뀐 컨테이너는 지움).
ver1 평가는 round마다 복구한다(`run_v1_K3.sh web_eval`).

**evaluator 수정 (third_party/jitrl, 2026-12-03).** jitrl-release의 live 검사는 program_html 검사에서 예외가 나면 그 검사를
건너뛰어 점수 1.0이 남았고(첫 write action에서 성공 처리), 쇼핑 관리자 비밀번호가 `admin123`이라 관리자 REST helper가 늘
예외를 냈다. 예외는 0점, 메시지 없는 string_match는 0점, 비밀번호는 `admin1234`로 고쳤다. `analysis/audit_live_eval.py`는
DB를 바꾸는 태스크 전부를 아무것도 하지 않은 agent로 채점해, 통과하거나 검사가 오류 나는 태스크를 찾는다.
2026-12-03 결과(353개, 수정한 evaluator): 아무것도 안 하고 통과하는 태스크는 비-Lite 772 하나(`webarena.BROKEN_CHECK`, 시연 후보에서
뺀다). Lite 123, 142(shopping), 139, 140(reddit)은 시작 페이지에 검사 대상 요소가 없어 JS 검사가 오류(→ 0점)를 낸다. 고치기 전
evaluator라면 이 넷은 아무것도 안 해도 성공이었다(JitRL이 평가에서 뺀 104·117·118·123·139·140·142와 겹친다).
한 사이트의 수집을 컨테이너 세트 n개에 나누려면 같은 `--work`로 `--shard i/n --site_set <세트>`를 하나씩 띄운다.
`--max_success`는 디스크의 성공 파일 수로 세므로 shard들이 합쳐서 그 수에 이르면 함께 멈춘다(마지막에 진행 중이던
태스크가 성공하면 1–2개 넘을 수 있다).

### 세 서버에 나눠 돌리기 (K = 3)

서버별 준비부터 결과 취합까지의 순서는 [GUIDE_v1_K3.md](../GUIDE_v1_K3.md)에 있다.

`scripts/run_v1_K3.sh <server> [phase ...]`가 한 서버의 몫을 처음부터 끝까지 돌린다. group(task type, site) 단위로 서버를
나누므로 한 group의 모든 arm은 같은 하드웨어에서 비교된다. 모든 단계는 이어서 돌릴 수 있다(끝난 파일은 건너뛰고,
WebArena arm은 `.complete` 표시로 건너뛴다).

| server | GPU / vLLM | 컨테이너 세트 | WebArena | ALFWorld |
|---|---|---|---|---|
| `s5090` | 5090×2, `split` | a b c | shopping | clean, look |
| `a3090` | 3090×4, `pairs` | a b | shopping_admin | simple, heat |
| `b3090` | 3090×4, `pairs` | a b | gitlab, reddit | cool, two_obj |

```bash
scripts/run_v1_K3.sh a3090 serve          # vLLM 띄우기 (이미 떠 있으면 건너뜀)
scripts/run_v1_K3.sh a3090 check          # 아무것도 바꾸지 않는 사전 점검
nohup scripts/run_v1_K3.sh a3090 > logs/a3090.out 2>&1 &   # all: (alf_boost→alf_eval) ∥ (web_demos→web_boost→web_eval)
```

WebArena 평가는 사이트마다 세트 수만큼 arm을 동시에 돌리고, 매 라운드 전에 쓰는 세트를 `site_restore.py --execute`로
복원한다(본 실험 4 arm + `--no_fewshot` 4 arm; `ABLATION=0`이면 본 실험만). 시연은 사이트당 `MAX_SUCCESS`(기본 13 = D 3 +
stage1 검증 10)개까지 모으고 stage1은 `--val_from 3`. 진행 기록은 `logs/v1_K3/<server>/progress.txt`, 작업별 로그도 같은 폴더.
결과를 합칠 때는 세 서버의 `runs/v1/{alf_K3,alf_K3_nofs,web_K3,web_K3_nofs}`를 한 트리로 복사한다(stage1 보고서는
`stage1_<server>.json`이라 겹치지 않는다).

## ver2: 한 task 여러 trial → world model boosting

```bash
# 단계 0 (6.1): expert demonstration으로 (0-a)(0-b)(0-c). episode를 돌리지 않는다
$PY ver2/stage0.py --env alfworld --demos data/alfworld_demos.json --n_demos 10 --port 8000 --out runs/v2/stage0
# 단계 1 (6.2): 134 task × 5 trial, arm별·shard별
for arm in none context ens1 ens; do for s in 0 1; do
  $PY ver2/run.py --env alfworld --arm $arm --port $((8000 + 2*s)) --shard $s/2 --out runs/v2/alf > runs/v2_alf_${arm}_$s.log 2>&1 &
done; done
python analysis/summarize.py ver2 runs/v2/alf
# WebArena: 세트마다 한 stream (--shard i/n), trial마다 사이트 복구
$PYW ver2/run.py --env webarena --arm ens --site reddit --site_set a --shard 0/2 --port 8000 --out runs/v2/web
```

세 서버 분담과 단계는 `scripts/run_v2.sh <server> [phase ...]`와 [GUIDE_v2.md](../GUIDE_v2.md).

ablation(6.3): `--no_check`, `--no_refit`, `--kinds descriptions|records`, `--T 1|3|5`.

## 출력

- ver1 boosting: `<out>/<group>.json` — `stage0`(demo별·step별 손실, expert top-1 비율), `rounds`(d*, A, 후보 글, 후보별 검사값·계수·손실 감소·채택),
  `feedbacks`(글, α), `final`(손실, 채택 수, α가 1에 붙은 비율 / 0과 1 사이 비율). 6.5의 로그.
- ver1 evaluation: `<out>/<arm>/task_XXXX.json` — step마다 후보 수, 선택, few-shot만 썼을 때의 선택, 달라졌는지(`changed`).
- ver2: `<out>/<arm>/task_XXXX/trial_YY.json` — 행동 기록, 성공(평가 전용), `trial_log`(재조정 전후 계수, 라운드별 A·후보·검사값·계수·채택 종류),
  `learner`(transition과 feedback 전체; 재시작 시 여기서 복원).
- 모든 forward 결과는 `cache*.sqlite`에 저장되어 재실행·재시작 때 다시 계산하지 않는다.

## 구현에서 정한 것 (spec 7장 "정해야 할 것"과 그 밖)

| 항목 | 정한 값 | 이유 / 바꾸는 법 |
|---|---|---|
| action 확률 | `log π(a + <|im_end|> | prompt)`의 합(생성 모형 자신의 sequence log-prob)을 class set 위에서 정규화 | 길이 정규화 없음. thought 없이 action만 답하게 한다 |
| policy의 class set | ALFWorld: admissible command 전체(`help` 제외). WebArena: π_θ의 제안 n=5개(T=0.7) 중 유효한 것 + (demo step이면) expert action | WebArena에는 admissible 목록이 없다 |
| 행동 선택 | 각 arm 정책의 argmax | `ver2/run.py --decode sample` |
| prompt 배치 | `[demos][현재 episode][admissible][feedback][지시]` | feedback이 바뀌어도 앞부분이 prefix cache로 공유된다 |
| K 단위 | task type마다 K개(ALFWorld), 사이트마다 K개(WebArena) | demo 파일의 group 단위 |
| WebArena demo in prompt | 압축형(사이트 경로·제목·action, 트리 없음) | 트리를 넣으면 context가 넘친다 |
| world model의 class | π_θ의 top-k token + 실제 token + `other`. teacher가 top-k 밖에서 준 값은 (teacher의 k번째 log-prob − 1)로 둔다 | ver2 7 '상위 token 근사'. `--topk`와 서버 `--max-logprobs`를 같이 올리면 근사가 줄어든다 |
| WebArena 반응 | URL 경로, 제목, 오류, 이전 페이지에 없던 트리 줄(bid·호스트 제거, 800자) | ver2 3.11 '달라진 부분만' |
| 관찰 기록 | `"action" -> "반응"` 줄을 묶은 글, α=1, 재조정하지 않음. action 때는 기록 전부를 한 prompt로 합쳐 teacher 하나로 계산 | ver2 3.9, 3.11 |
| 마지막 trial | 끝난 뒤 boosting을 하지 않는다 | 그 feedback을 쓸 trial이 없다 |
| 라운드 중단 | ver1: 통과 후보 없음 또는 T. ver2: trial마다 T (`--min_token_loss`로 손실이 작으면 건너뜀, 기본 0 = 끔) | |
| writer | 같은 LLM, T=1.0, n=N 샘플, 중복 제거 | `--writer_temperature` |
| seed | 평가 task/trial seed = `42 + index*101 + trial` (jitrl-release 프로토콜) | |

## boosting2 (`spec_boosting2.md`)에서 정한 것 (2026-12-10)

구현은 `ver1/boost2.py`, 실행은 `scripts/run_b2.sh`, runbook은 [GUIDE_b2.md](../GUIDE_b2.md). evaluation과 held-out 비교는 `ver1/evaluate.py`, `ver1/stage1.py`를 그대로 쓴다.

| 항목 | 정한 값 | 이유 / 바꾸는 법 |
|---|---|---|
| 이름 | spec의 N(demonstration 수)은 `--n_demos`, B는 `--B`, K(round 수)는 `--rounds` | ver1 코드의 `--K`(demonstration 수), `--N`(후보 수)과 뜻이 겹친다 |
| 실험 값 | N = 3, B = 2, round 10번, ReAct 형태(`--policy think`) | spec 7장: N = 3이면 B < N이라 2 |
| group 파일 | `version: 'ver1'`, `K` = demonstration 수를 유지하고 `method: 'boost2'`를 더한다 | `evaluate.py`, `stage1.py`가 고치지 않고 읽는다 |
| 첫 실험 뒤의 수정안 (기본값은 모두 꺼짐) | `--alpha_sum_cap 1`: line search 구간이 `[0, min(1, 1 − 계수 합)]`. `--no_repick`: 채택된 round의 step도 후보에서 뺀다. `--candidates M --adopt edge`: round마다 후보 M개, edge = (teacher 혼자서 첫 선택을 expert action으로 바꾼 채점 step 수) − (벗어나게 한 step 수)가 양수이고 α > 0인 것 중 edge가 가장 큰 것을 채택 | ReAct 형태에서는 확률이 한 action에 몰려 loss가 틀린 step의 꼬리 값으로 정해진다. 실행은 `scripts/run_b2fix.sh`, runbook은 [GUIDE_b2fix.md](../GUIDE_b2fix.md) |
| B_k의 순서 | step의 loss가 큰 순서, 같으면 앞 step | g = 1 − exp(−loss)는 loss에 대해 증가라 순서가 같다. loss가 36을 넘으면 g가 부동소수점에서 1.0으로 같아진다 |
| LLM에 보여 주는 것 | state(`envmod.situation`), expert action, 그 action에 대한 환경의 반응(600자까지), 오답 | "근거" 줄에 적을 반응이 state에는 없다 |
| 오답 | expert action을 뺀 class 가운데 지금 모형의 점수가 가장 높은 것 (`Problem.wrong_argmax`) | spec 3.5 (2). ver1의 `--show_model_choice`는 expert action 자신이 나올 수 있다 |
| feedback의 형식 | 영어 label `Situation: / Action: / Evidence:` 세 줄 | 환경과 prompt가 영어이다. `--format rule`(두 줄), `obs`(`Observation:` 한 줄) |
| 형식이 틀린 글 | 세 번까지 다시 뽑고(seed + 1씩), 그래도 틀리면 그대로 line search에 넘긴다 | 쓸지는 형식이 아니라 line search가 정한다 |
| writer | 같은 LLM, T = 1.0, round마다 한 번. seed = `seed:group:round` | `--writer_temperature` |
| line search | `Problem.line_search(iters=20, tol=0)` | spec 3.6의 20번 |
| 형식 ablation | `--probes rule,obs`: 같은 B_k에 대해 다른 형식으로 쓴 글의 내적, α, loss 감소량만 기록한다. 채택하지 않는다 | spec 6.4 "같은 B_k에 대해 형식만 바꿔" |
| 채점 단위 | demonstration. `--score_unit step`과 N = 1은 B_k 밖의 모든 step | spec 3.6, 3.9, 6.4 |
| WebArena의 class set | ver1의 ReAct 형태와 같다: feedback 자신의 action이 채점 step의 class set에 더해지고, 채택되면 유지된다 | `boost/think.py` |
| 읽은 demonstration의 loss 변화 | 채택된 round에만 기록한다(`read_loss`) | α = 0이면 모형이 그대로이다 |

## 확인한 것 / 아직 하지 않은 것 (2026-12-03)

확인한 것 (pilot, 이 서버 5090×2):
- `tests/test_core.py`(spec 부록 B 숫자 예: 검사값 0.45, α≈0.57 재현), `tests/test_learner.py`(가짜 모형으로 라운드·기록·복원).
- `data/alfworld_demos.json` 생성: task type마다 20개. `pick_two_obj_and_place`는 expert가 30 step 안에 못 끝낸 게임 210개를
  건너뛰어서 짧은 게임 쪽으로 치우쳐 있다(`--max_steps`로 조정).
- ver1 ALFWorld: `pick_clean` K=3, T=1, N=2 → 단계 0 평균 step 손실 4.23, expert top-1 64.5% → 1라운드 후 2.97 / 71.0%(α=0.93).
  stage1(검증 demo 3개)과 evaluate(2 task)까지 돈다.
- ver2 ALFWorld: 1 task, 2 trial, T=1, N=2 → 후보 1개 통과(α=0.078), trial 2에서 사용.
- WebArena: Lite 1 태스크 3 step(리셋·제안·점수·실행·hidden evaluator·world-model 분포), 비-Lite demo 수집 1 태스크, demo 조립 → ver1 boosting.

아직 하지 않은 것:
- 전체 실험(134 task / 129 task)과 WebArena demo pool 실제 수집.
- JitRL과의 비교(ver1 7, ver2 6.2)는 이 폴더에 없다. jitrl-release의 실행 결과·코드를 쓴다.
