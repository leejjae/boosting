# ver1 4s — a3090 WebArena-Lite baseline 결과 (few-shot, K = 3): gitlab 5개 방법, shopping AWM

- 서버: a3090 (RTX 3090 × 4, `wa_pairs`: Qwen3-32B-AWQ bf16 tp2 :8000, :8002). ReasoningBank 임베딩은 Qwen3-Embedding-8B(CPU, :8010)
- 코드: `5c10cc4` (`progress.txt`의 `phase all` 줄), `scripts/run_v1_4s.sh a3090 all`
- 실행: 2026-12-08 10:14 – 18:59 KST
- 데이터: `data/webarena_demos.json`(K = 3, D = `pool[:3]`), test = `data/webarena_lite_129.json`의 gitlab 30 task, shopping 45 task, task마다 1회
- 설정: 모든 방법이 같은 D를 prompt에 넣습니다. ACE, AWM, JitRL, ReasoningBank는 첫 test task 전에 D로 메모리를 채우고(warm start), 그 메모리를 task에서 다음 task로 이어 씁니다. ReAct는 D를 few-shot prompt로만 받습니다. JitRL judge는 actor와 같은 모델입니다. 구현은 `docs/BASELINES.md`
- 이 서버의 몫(`GUIDE_v1_4s.md` 1절): gitlab baseline 5개 전부와 shopping AWM. shopping의 나머지 baseline은 s5090(JitRL, ACE, ReAct)과 b3090(ReasoningBank)이 맡았습니다.
- 사이트 세트: gitlab JitRL은 set b, 나머지(shopping AWM 포함)는 set a
- 참고: gitlab JitRL은 task 14개를 끝낸 뒤 12:58 KST에 Playwright `Target crashed`로 멈췄습니다(`FAILED web base:jitrl gitlab`).
  gitlab set b를 복원한 뒤 같은 인자로 다시 띄웠습니다(13:14 KST). 끝난 task는 건너뛰고, 메모리는 마지막 task 파일의 `method_state_after`에서 이어받습니다(`baselines/run.py`의 `resume`).

결과 파일(`runs/v1_4s/web_base_K3/<method>/<site>/task_*.json`)은 `runs/`라 커밋하지 않았습니다. 서버 사이에는 rsync로 옮깁니다.

## 성공률

| site | 방법 | n | 성공 | 성공률 (%) | step/task | 초/task | 시작 – 끝 (KST, 12-08) |
|---|---|---|---|---|---|---|---|
| gitlab | ACE (online) | 30 | 12 | 40.00 | 13.9 | 247 | 10:15 – 12:22 |
| gitlab | AWM | 30 | 9 | 30.00 | 18.1 | 273 | 12:25 – 14:42 |
| gitlab | JitRL | 30 | 6 | 20.00 | 19.0 | 673 | 10:15 – 16:22 (재시작 포함) |
| gitlab | ReAct (K-shot) | 30 | 9 | 30.00 | 14.8 | 209 | 17:14 – 18:59 |
| gitlab | ReasoningBank | 30 | 6 | 20.00 | 17.8 | 293 | 14:45 – 17:12 |
| shopping | AWM | 45 | 13 | 28.89 | 9.6 | 324 | 10:14 – 14:24 |

같은 gitlab 30 task에서 ReAct 형태 ver1 재실험(`v1r_4s`, `v1r_4s_a3090_webarena.md`)은 `fewshot` 36.67%(11/30), `context` 40.00%(12/30)입니다.
ReAct baseline(30.00%)과 `v1r_4s fewshot`은 둘 다 D만 prompt에 넣지만 실행 코드가 다릅니다(`baselines/` 와 `ver1/evaluate.py`).

## task별 결과 (O = 성공, · = 실패, 괄호 안은 step 수)

### gitlab

| task | ace | awm | jitrl | react | reasoningbank |
|---|---|---|---|---|---|
| 9 | O (2) | O (3) | O (12) | O (2) | O (3) |
| 25 | · (6) | · (30) | · (30) | · (8) | · (8) |
| 34 | O (4) | O (9) | · (30) | · (30) | · (3) |
| 39 | O (4) | O (3) | · (30) | · (11) | · (30) |
| 43 | O (1) | O (1) | · (3) | O (1) | O (1) |
| 44 | O (3) | · (3) | · (4) | · (3) | · (3) |
| 45 | · (4) | · (5) | · (4) | · (4) | · (30) |
| 49 | O (4) | O (5) | O (3) | O (3) | O (3) |
| 62 | O (11) | · (1) | · (30) | O (2) | · (30) |
| 63 | O (18) | · (1) | · (30) | · (12) | · (30) |
| 71 | · (8) | · (20) | · (3) | · (18) | · (2) |
| 73 | · (1) | · (30) | · (30) | O (9) | · (18) |
| 75 | · (30) | O (14) | · (5) | O (12) | O (7) |
| 81 | · (30) | · (30) | · (30) | · (30) | · (30) |
| 83 | O (6) | O (10) | · (30) | · (4) | · (9) |
| 96 | O (6) | O (6) | O (5) | O (9) | · (30) |
| 99 | · (13) | · (30) | · (8) | · (9) | · (8) |
| 100 | O (5) | · (30) | O (4) | O (4) | · (19) |
| 105 | O (4) | O (4) | O (4) | O (4) | O (4) |
| 111 | · (6) | · (7) | O (4) | · (6) | O (4) |
| 112 | · (30) | · (30) | · (30) | · (30) | · (30) |
| 122 | · (30) | · (30) | · (30) | · (30) | · (30) |
| 124 | · (30) | · (30) | · (30) | · (30) | · (12) |
| 128 | · (30) | · (30) | · (30) | · (30) | · (30) |
| 130 | · (30) | · (30) | · (30) | · (30) | · (30) |
| 143 | · (30) | · (30) | · (30) | · (13) | · (30) |
| 156 | · (30) | · (30) | · (30) | · (30) | · (30) |
| 157 | · (24) | · (30) | · (30) | · (30) | · (30) |
| 163 | · (9) | · (30) | · (13) | · (9) | · (9) |
| 164 | · (8) | · (30) | · (17) | · (30) | · (30) |
| 성공 | 12 | 9 | 6 | 9 | 6 |

### shopping (AWM)

| task | awm | task | awm |
|---|---|---|---|
| 4 | O (2) | 78 | · (5) |
| 10 | O (4) | 79 | · (8) |
| 22 | · (3) | 82 | · (4) |
| 28 | · (3) | 84 | O (2) |
| 29 | · (14) | 86 | · (3) |
| 31 | · (6) | 89 | · (7) |
| 36 | O (26) | 93 | O (5) |
| 37 | O (5) | 94 | · (5) |
| 41 | · (9) | 95 | · (13) |
| 42 | O (3) | 103 | · (8) |
| 46 | O (2) | 104 | · (30) |
| 54 | · (8) | 109 | O (3) |
| 55 | O (4) | 117 | · (6) |
| 56 | · (6) | 118 | · (30) |
| 58 | · (30) | 119 | · (3) |
| 65 | · (8) | 120 | O (1) |
| 66 | O (4) | 121 | · (6) |
| 67 | · (19) | 123 | · (3) |
| 68 | · (30) | 129 | · (30) |
| 72 | · (2) | 142 | · (6) |
| 74 | O (2) | 148 | · (3) |
| 76 | · (3) | 162 | · (30) |
| 77 | · (30) |  | |
| 성공 | 13 / 45 | | |

## `summary` 원문 (baseline 부분, `runs/v1_4s/summary_a3090_final.txt`)

```
== runs/v1_4s/web_base_K3 (baselines)
ace      all=40.00 (n=30) | gitlab=40.0(30)
awm      all=29.33 (n=75) | gitlab=30.0(30) shopping=28.9(45)
jitrl    all=20.00 (n=30) | gitlab=20.0(30)
react    all=30.00 (n=30) | gitlab=30.0(30)
reasoningbank all=20.00 (n=30) | gitlab=20.0(30)
```
