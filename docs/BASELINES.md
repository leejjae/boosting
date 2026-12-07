# ver1 K-shot baselines (`baselines/`)

ver1(K = 3)과 같은 조건에서 비교하는 baseline입니다. 기본 다섯 개는 **ReAct(K-shot), AWM, JitRL, ACE, ReasoningBank**이고, test task마다 **한 번씩** 풉니다.
Reflexion과 EvoTest는 같은 task를 반복해서 시도해야 배우는 방법이라 trial 1회 조건에서는 의미가 없습니다. 그래서 기본 목록에서 빼고 옵션(`BASELINES=...`)으로만 남겼습니다(2026-12-07 결정).
메서드 로직과 프롬프트는 `/workspace/experiment_1`(commit 6766ee0)의 `experiments/{alfworld,webarena}_baselines`와 `alfworld_jitrl`에서 가져왔습니다.
실행 인프라는 ver1 것을 그대로 씁니다.

## ver1과 같은 것

| 항목 | 값 |
|---|---|
| 환경 wrapper | `boost/envs/alfworld.py`(`AlfFactory`), `boost/envs/webarena.py`(`Runner`). WebArena evaluator는 2026-12-03에 고친 `third_party/jitrl`(fail-closed) |
| task와 순서 | ALFWorld valid_unseen 134(`data/alfworld_valid_unseen_134.json`), WebArena-Lite 129(`data/webarena_lite_129.json`). group 안에서는 plan 순서 |
| seed | `plan seed + index * 101 + 1`(ver1 evaluate와 같음). actor sampling의 vLLM seed는 `seed * 1000 + step` |
| D | group pool의 앞 K개. ver1 `fewshot` arm의 D와 같고, 렌더링은 `envmod.demos_block`. 각 task 파일의 `demos`에 id가 남습니다 |
| 모델 | ALFWorld는 Qwen3-8B(`BOOST_MODEL=qwen3-8b`, :8004/:8006), WebArena는 Qwen3-32B-AWQ bf16(:8000/:8002). judge, reflection, evolver, workflow 유도, step scorer도 모두 이 actor 모델이 맡습니다(gpt-oss는 쓰지 않음) |
| step 한도, 종료 조건 | plan의 `max_steps`(30). WebArena 종료 조건은 Runner와 같습니다(message, live check ≥ 1, terminated) |

## D를 메모리에 넣기 (warm start, spec_ver1 6.3)

spec 6.3은 "모든 방법에 같은 demonstration을 준다"고 정합니다. ver1은 D에서 학습하므로, 메모리가 있는 baseline도 **첫 test task 전에 D(K=3, expert 성공 궤적)로 메모리를 채웁니다**(2026-12-07 결정). 결과 표에는 각 방법이 D를 받는 방식을 이렇게 적습니다.

| 메서드 | prompt의 D | 메모리의 D |
|---|---|---|
| `react` | 있음 | 없음(메모리가 없음) |
| `awm` | 있음 | D의 궤적마다 workflow를 유도합니다(AWM offline 방식). 성공이 알려져 있어 judge를 거치지 않습니다 |
| `ace` | 있음 | D로 Reflector와 Curator를 한 바퀴 돌린 뒤(offline), test task에서 online으로 이어 갑니다 |
| `reasoningbank` | 있음 | D의 궤적마다 성공용 지시문으로 메모리 항목을 뽑아 bank에 넣습니다(status = success, judge 없음) |
| `jitrl` | 있음 | D를 같은 key(위치, 정규화한 action, history)로 다시 따라가며 episode로 저장합니다. step 점수는 test episode와 같은 judge가 매깁니다 |
| `reflexion`, `evotest` | 있음 | 없음(실패에서만, 자기 rollout에서만 배우는 방법이라 넣을 것이 없음) |

- warm start 로그와 그 뒤의 상태는 `<out>/<method>/<group>/warm_start.json`에 남습니다. 첫 task가 끝나기 전에 stream이 다시 시작되면 이 파일을 다시 씁니다.
- 추가 비용은 group마다 LLM 호출 3–6번입니다.
- `--no_warm_start`를 주면 예전처럼 메모리가 빈 상태에서 시작합니다(D는 prompt에만 들어감).

평가 결과와 환경 reward는 어떤 role에도 보이지 않습니다. 성공 판단이 필요한 메서드는 actor 모델의 YES/NO judge(T=0, 1 token logprob)를 씁니다.

## trial이 1회라서 바꾼 것

experiment_1의 baseline은 task당 5 trial이었습니다. 여기서는 task마다 한 번씩만 풀기 때문에, 메모리를 **group(ALFWorld 방 종류, WebArena site; GUIDE_DEMOS.md) 단위로 task에서 다음 task로 넘깁니다.**
AWM과 JitRL은 원래부터 task 사이에 메모리를 넘기는 방식이었습니다.

| 메서드 | 내용 |
|---|---|
| `react` | ReAct actor(Think → Action, T = 0.7)에 D만 넣은 K-shot ReAct |
| `reflexion` | judge가 실패로 본 task마다 reflection을 하나 씁니다. 앞선 task들의 reflection 중 마지막 3개가 guide가 됩니다. 질의 문구를 "the same task"에서 "a similar task of the same kind"로 바꿨습니다 |
| `evotest` | group마다 prompt tree를 하나 둡니다. UCB(c=1, d=0.8), freeze_on_win, evolver T=0.7은 원본과 같습니다. evolver는 부모 노드의 transcript와 그 task를 읽습니다. 프롬프트 문구는 다음 episode가 같은 종류의 다른 task라는 내용으로 바꿨습니다 |
| `awm` | 원본과 같습니다(per room을 per group으로 바꿈) |
| `ace` | ACE online, label 없음(ace-agent/ace의 `mode='online'`, `no_ground_truth`). playbook이 group 안에서 이어지고, actor의 guide로 들어갑니다(D도 prompt에 함께 들어감). task가 끝나면 Reflector가 playbook을 기준으로 진단하고, Curator가 ADD bullet을 추가합니다(T=0). playbook 코드는 ace-appworld의 `playbook.py`, 프롬프트는 experiment_1 `alfworld_ace_sd`의 label 없는 버전과 그 웹용 수정본(`prompts/*/ace_*.txt`)입니다 |
| `reasoningbank` | google-research/reasoning-bank의 WebArena 파이프라인입니다. MaTTS는 task당 rollout이 여러 번 필요해서 뺐습니다. task 전에는 instruction-aware query 임베딩과 가장 비슷한 이전 task 하나(top-1)를 고르고, 그 task의 메모리 항목을 원본 문구와 함께 system prompt에 넣습니다. task 후에는 YES/NO judge의 성공·실패에 맞는 원본 지시문(T=1.0)으로 query와 think/action 궤적에서 메모리 항목을 최대 3개 뽑습니다. 임베딩은 Qwen3-Embedding-8B(원본 코드에 있는 옵션)를 CPU에서 bf16으로 돌립니다(`baselines/embed_server.py`, :8010). 원본은 judge의 이유 문장을 덧붙이지만, 우리 judge는 1 token이라 넣지 않습니다. ALFWorld용 지시문은 도메인 단어만 바꿨습니다 |
| `jitrl` | 아래 절 참고 |

## JitRL

- **선택:** `score(a) = log p(a) + w · Ã(s, a)`의 argmax입니다.
- **p (원본과 다름):** ver1 정책 π_θ(a | s, D)를 class set 위에서 정규화한 값입니다.
  - class set은 ALFWorld에서는 admissible command 전체, WebArena에서는 π_θ(· | s, D)의 제안 5개(T=0.7) 중 유효한 것입니다.
  - 원본은 actor가 직접 말한 top-3 확률을 썼습니다.
  - 그래서 메모리에서 아무것도 검색되지 않으면 결과가 ver1의 `fewshot` arm과 같습니다. 두 방법의 차이는 메모리 하나뿐입니다.
- **검색:** WebArena upstream 규칙을 따릅니다.
  - 같은 location key인 step만 봅니다. ALFWorld는 에이전트가 있는 receptacle(goal slot 추상화), WebArena는 정규화한 URL입니다.
  - task 문장의 1-gram Jaccard가 0.27보다 커야 합니다.
  - 유사도 = 0.7 · history Jaccard + 0.3 · task Jaccard ≥ r − 0.1 · min(step/20, 1)이고, 위에서 k = 3개를 씁니다.
- **Ã:** Eq. 25로 정규화합니다(후보 집합 C에서 max |A|로 나눔). return의 할인율 γ는 0.95입니다.
  - 탐색 확률은 ALFWorld가 적응형, WebArena가 0.05입니다.
  - episode weight w는 min(1 + ep/50 · 0.5, 1.5)입니다.
- **step 보상:** task가 끝나면 actor 모델이 guided JSON으로 매깁니다.
  - ALFWorld는 7단계 rubric에 × 0.1, WebArena는 upstream의 −3..+3 rubric(evaluate_success 모드라 결과를 보지 않음)입니다.
  - 6000/12000/18000 token 예산으로 세 번 모두 실패하면 그 episode는 메모리에 넣지 않고 `method_log`에 사유를 남깁니다. 점수를 지어내지 않습니다.
- **ALFWorld 상태 추적:** experiment_1의 `state_construction.py`, `action_utils.py`, `goal_predicate.py`를 `baselines/jitrl_alf/`에 그대로 복사했습니다.
  - goal slot은 task 문장에서 정규식으로 읽습니다. 원본은 pddl_params(특권 정보)에서 읽었습니다.
  - inventory 탐침 step은 쓰지 않고, take/put 관찰로 무엇을 들고 있는지 추적합니다.

## 실행과 출력

```bash
BOOST_MODEL=qwen3-8b /workspace/venvs/jitrl/bin/python -m baselines.run --env alfworld --method ace \
    --group kitchen --demos data/alfworld_room_demos.json --port 8004 --out runs/v1_4s/alf_base_K3
/workspace/venvs/webarena/bin/python -m baselines.run --env webarena --method jitrl --group reddit --site_set a \
    --demos data/webarena_demos.json --port 8000 --out runs/v1_4s/web_base_K3
```

- **출력:** task 하나에 JSON 하나를 씁니다(`<out>/<method>/<group>/task_XXXX.json`).
  - 들어가는 것: 성공 여부, step(ReAct는 raw output·think·grounding, JitRL은 상위 option·검색 수·선택 변화), 그 task에서 쓴 guide, method log, `method_state_after`.
- **재시작:** 끝난 task가 plan 순서의 앞부분(prefix)이어야 합니다. 마지막 파일의 state에서 이어서 돕니다.
  - WebArena는 사이트를 복원한 뒤에 다시 시작해야 합니다. `scripts/run_v1_4s.sh`는 job을 시작할 때마다 복원합니다.
- **요약:** `python analysis/summarize.py ver1 runs/v1_4s/{alf,web}_base_K3`
- **오프라인 검사(GPU, vLLM, 사이트 없음):**
  - `tests/test_baselines.py`
  - `tests/smoke_baselines_offline.py {alfworld,webarena}`: 가짜 LLM. ALFWorld는 실제 게임, WebArena는 가짜 runner로 돕니다.
