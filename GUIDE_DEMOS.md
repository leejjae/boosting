# Expert demonstration과 평가 세트: 모든 서버·모든 baseline 공통 규칙

우리 방법(ver1/ver2)과 모든 baseline은 **같은 D**를 쓰고, **같은 평가 과제**에서 비교합니다.
D가 하나라도 다르면 결과를 합치거나 비교할 수 없습니다. 아래 파일을 **다시 만들지 말고** `git pull`로 받아서 그대로 쓰세요.

## 1. 한눈에 보기

| | ALFWorld | WebArena |
|---|---|---|
| 그룹 | 방 종류 4개: kitchen, living_room, bedroom, bathroom | site 4개: shopping, shopping_admin, gitlab, reddit |
| 시연 파일 | `data/alfworld_room_demos.json` | `data/webarena_demos.json` |
| 시연 출처 | train split, ALFWorld 공식 handcoded expert | Lite가 아닌 WebArena 과제, 더 강한 에이전트의 성공 궤적(AgentRewardBench, OpenHands) |
| **D** (K = 3) | 그룹마다 `pool[:3]` | 그룹마다 `pool[:3]` |
| 검증용 시연 | 그룹마다 `pool[3:13]` (10개) | 그룹마다 `pool[3:13]` (reddit은 7개) |
| 평가 | valid_unseen 134개 (`data/alfworld_valid_unseen_134.json`) | WebArena-Lite 129개 (`data/webarena_lite_129.json`) |
| 쓰지 않는 것 | valid_seen, train의 다른 게임 | WebArena-Lite 과제의 시연 |

- 시연과 평가 과제는 겹치지 않습니다.
- ALFWorld 평가는 train에 없는 방에서 합니다. valid_unseen에는 방 종류마다 처음 보는 방이 하나씩 있습니다(kitchen 10, living_room 219, bedroom 308, bathroom 424).
- 정책 모델 π_θ는 `Qwen/Qwen3-32B-AWQ`(thinking 끔)입니다. baseline도 같은 모델을 씁니다.
  - **ver1 4서버 재실험(`scripts/run_v1_4s.sh`, GUIDE_v1_4s.md)은 예외입니다:** ALFWorld는 `Qwen/Qwen3-8B`(bf16)로 돌리고, ver1과 모든 baseline이 같은 8B를 씁니다. WebArena는 32B-AWQ 그대로입니다(2026-12-07 결정).

## 2. D 목록

### ALFWorld (`data/alfworld_room_demos.json`)

| 그룹 | id | 과제 유형 | 방(scene) | 단계 | 목표 |
|---|---|---|---|---|---|
| kitchen | kitchen:0 | pick_cool_then_place_in_recep | 5 | 17 | cool some egg and put it in microwave. |
| kitchen | kitchen:1 | pick_clean_then_place_in_recep | 15 | 18 | clean some knife and put it in diningtable. |
| kitchen | kitchen:2 | pick_heat_then_place_in_recep | 11 | 15 | heat some egg and put it in diningtable. |
| living_room | living_room:0 | pick_two_obj_and_place | 214 | 17 | find two creditcard and put them in armchair. |
| living_room | living_room:1 | pick_and_place_simple | 207 | 13 | put a vase in coffeetable. |
| living_room | living_room:2 | look_at_obj_in_light | 216 | 8 | examine the vase with the desklamp. |
| bedroom | bedroom:0 | look_at_obj_in_light | 309 | 6 | look at alarmclock under the desklamp. |
| bedroom | bedroom:1 | pick_two_obj_and_place | 316 | 22 | put two pencil in drawer. |
| bedroom | bedroom:2 | pick_and_place_simple | 322 | 5 | put a keychain in armchair. |
| bathroom | bathroom:0 | pick_and_place_simple | 416 | 8 | put some handtowel on countertop. |
| bathroom | bathroom:1 | pick_two_obj_and_place | 402 | 14 | put two candle in cabinet. |
| bathroom | bathroom:2 | pick_clean_then_place_in_recep | 426 | 28 | clean some soapbar and put it in garbagecan. |

각 시연의 `gamefile`에 게임 경로가 있습니다(`json_2.1.1/train/...`). 단계 수는 D 전체로 kitchen 50, living_room 38, bedroom 33, bathroom 50입니다.

D를 고른 규칙(`ver1/gen_demos_alfworld_room.py`, seed 0):
1. train 게임을 방 번호로 나눕니다(1–30 kitchen, 201–230 living_room, 301–330 bedroom, 401–430 bathroom).
2. 그 방 종류에서 train 게임이 가장 많은 과제 유형 3개를 고르고, 유형마다 시연 하나를 D로 씁니다. D의 세 시연은 서로 다른 방에서 나옵니다.
3. 유형 안에서는 게임을 seed로 섞고, expert가 30단계 안에 성공한 첫 게임을 씁니다.
4. 검증용 10개는 그 방 종류의 모든 과제 유형을 많은 순서로 돌아가며 같은 방식으로 고릅니다.

평가 데이터는 D를 고르는 데 쓰지 않았습니다. 그래도 골라진 유형은 평가 구성과 맞습니다. 예를 들어 kitchen 평가 77개 중 65개가 cool·clean·heat이고, bedroom 평가 27개 중 18개가 look_at입니다.

expert는 의미 없는 `look`과 `inventory`를 섞어 넣는 경우가 있습니다. 시연은 expert 출력 그대로이며 이 단계도 지우지 않았습니다.

### WebArena (`data/webarena_demos.json`)

| 그룹 | id | 만든 에이전트 | 성공 확인 | 단계 | 목표 (앞부분) |
|---|---|---|---|---|---|
| shopping | shopping:468 | Claude 3.7 Sonnet | 사람 + 공식 평가기 | 3 | Add DkRgVNY Lace Spcling Lingerie … |
| shopping | shopping:126 | Claude 3.7 Sonnet | 사람 + 공식 평가기 | 5 | What is the price range of Canon photo printer in the One Stop Market? |
| shopping | shopping:24 | Claude 3.7 Sonnet | 사람 + 공식 평가기 | 2 | List out reviewers, if exist, who mention about price being unfair |
| shopping_admin | shopping_admin:185 | Claude 3.7 Sonnet | 사람 + 공식 평가기 | 7 | Give me the brand of the products that have 3 units left |
| shopping_admin | shopping_admin:677 | Qwen2.5-VL-72B | 사람 + 공식 평가기 | 5 | Lookup orders that are processing |
| shopping_admin | shopping_admin:203 | GPT-4o | 공식 평가기 | 3 | Get the purchase date and order id of the most recent pending order |
| gitlab | gitlab:593 | GPT-4o | 사람 + 공식 평가기 | 7 | Create a milestone for the upcoming task of merging all branches to main … |
| gitlab | gitlab:417 | Qwen2.5-VL-72B | 사람 + 공식 평가기 | 8 | Go to the merge request on 404 link I have to review … |
| gitlab | gitlab:171 | Claude 3.7 Sonnet | 사람 + 공식 평가기 | 2 | Tell me the full names of the repositories where I made contributions … |
| reddit | reddit:623 | Claude 3.7 Sonnet | 사람 + 공식 평가기 | 6 | Ask for advice about gift for birthday in a subreddit for relations |
| reddit | reddit:604 | Claude 3.7 Sonnet | 사람 + 공식 평가기 | 6 | Post my question, "what is the SOTA web navigation agent repo" … |
| reddit | reddit:583 | Claude 3.7 Sonnet | 사람 + 공식 평가기 | 7 | Create a new forum named PlantsForCatParents … |

- id의 숫자는 WebArena task id입니다. 단계 수는 D 전체로 shopping 10, shopping_admin 15, gitlab 17, reddit 19입니다.
- 모든 시연은 WebArena-Lite에 없는 과제입니다. 다만 12개 중 9개는 Lite 과제와 같은 과제 유형(intent template)입니다.
- 각 단계의 `state`에는 그때의 페이지가 들어 있습니다. 접근성 트리는 앞 16,000자까지만 저장했습니다. 페이지 주소는 컨테이너 세트 b 기준입니다.
- 만든 방법은 `ver1/import_demos_webarena.py`에 있습니다. 각 단계의 `candidates`는 ver1 손실 계산에 쓰려고 π_θ에게서 받은 행동 제안 5개입니다. 전문가 정보가 아니므로 baseline은 쓰지 않아도 됩니다.

## 3. baseline 규칙

1. **전문가 시연은 D뿐입니다.** baseline은 그룹마다 위 3개만 씁니다. few-shot 예시, 메모리, 검색용 저장소, 미세조정 등 어떤 형태로 쓰든 상관없습니다. 각 시연의 상태, 행동, 다음 관찰을 모두 써도 됩니다.
2. **검증용 시연(`pool[3:13]`)은 시연으로 쓰지 않습니다.** 프롬프트나 학습 데이터에 넣지 않습니다. 하이퍼파라미터나 설정을 고를 때만 쓸 수 있고, 그 경우 결과에 그렇게 썼다고 적습니다.
3. **그 밖의 데이터는 쓰지 않습니다.** 다른 train 게임의 expert 궤적, valid_seen, 평가 과제의 정답이나 시연, 평가 중 expert 호출은 모두 금지입니다.
4. **평가 조건이 같아야 합니다.** 평가 과제, 순서, seed, 최대 단계(30), temperature(0.7), 과제당 반복(5회)은 `data/alfworld_valid_unseen_134.json`과 `data/webarena_lite_129.json`에 적힌 값을 그대로 씁니다. 반복 t의 seed는 `seed + index*101 + t`입니다.
   - **ver1 4서버 재실험은 예외입니다:** 과제당 1회(t = 1, seed `seed + index*101 + 1`)만 풉니다(2026-12-07 결정). 데이터 파일의 `eval_repeats`는 체크섬을 지키려고 고치지 않았습니다.
5. **결과는 그룹별로 보고합니다.** ALFWorld는 방 종류별 평가 과제 수가 kitchen 77, living_room 11, bedroom 27, bathroom 19이고, WebArena-Lite는 shopping 45, shopping_admin 35, gitlab 30, reddit 19입니다.

## 4. 같은 파일인지 확인

실험을 시작하기 전에 서버마다 아래 값이 같은지 확인합니다. 하나라도 다르면 실험을 멈추고 `git pull`부터 합니다.

```bash
sha256sum data/alfworld_room_demos.json data/webarena_demos.json data/alfworld_valid_unseen_134.json data/webarena_lite_129.json
# 1a4036b60d92b56247834bac9852b4d5dff2ea9cfd5c250ec74bffd953215bba  data/alfworld_room_demos.json
# bf78465e811dc2777726a04eb5470210f539a2245a74f3fe38af3f8752fd41e6  data/webarena_demos.json
# 70053da7a50fee87449ca1f25b5d8c461f567bbee6c00fae1e34761201d3a0a5  data/alfworld_valid_unseen_134.json
# 8e5aedb43c2dd83b6f2e8739cc3574e2d2308c008a16c49c7eb292d929128583  data/webarena_lite_129.json

python3 -c "
import json
for f in ('data/alfworld_room_demos.json', 'data/webarena_demos.json'):
    for g, pool in json.load(open(f))['groups'].items():
        print(f'{g:15s} D =', [d['id'] for d in pool[:3]], ' val =', len(pool[3:13]))"
```

## 5. 아직 코드에 반영되지 않은 것

- **ver1 4서버 재실험에는 반영했습니다.** `scripts/run_v1_4s.sh`, `ver1/evaluate.py`, `baselines/run.py`는 시연 파일의 `grouping`(`room_type`)을 보고 평가 과제를 나누고, ALFWorld stage 1은 `--val_from 3 --n_val 10`(`pool[3:13]`)으로 돕니다(2026-12-07).
- **아직 옛 그룹을 쓰는 것:** `scripts/run_v1_K3.sh`, `scripts/run_v2.sh`, `ver2/run.py`는 과제 유형별 그룹과 옛 풀 `data/alfworld_demos.json`을 씁니다.
- **방 종류별로 돌리려면 고쳐야 할 곳:** 풀 경로, 평가 과제의 그룹(평가 계획 파일의 `room_type`), 서버별 `ALF_GROUPS`, 검증 구간(`ver1/stage1.py --val_from 3`)입니다.
- **고치기 전에는 ALFWorld 결과를 이 규칙의 결과로 보지 않습니다.**
