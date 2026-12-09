# ver1 ReAct 방식 재실험(v1r_4s) — a3090 WebArena 결과

- 서버: a3090 (RTX 3090 × 4, `wa_pairs`: Qwen3-32B-AWQ bf16 tp2 :8000, :8002, KV cache 92,960 token씩)
- 코드: `97a334e` (`progress.txt`의 모든 phase 줄), `--policy think`
- 실행: 2026-12-09 09:56 – 13:06 KST, `scripts/run_v1r_4s.sh a3090 all`
- 데이터: `data/webarena_demos.json`(K = 3, D = `pool[:3]`), test = `data/webarena_lite_129.json`, task마다 1회
- 부스팅: s5090이 push한 `data/v1r_boost/web_K3` (shopping_admin 노트 2개, gitlab 노트 2개)
- job과 vLLM: shopping_admin `ens1`(세트 b, :8000 혼자), gitlab `context`(세트 a, :8002), gitlab `fewshot`(세트 b, :8002)
- 참고: shopping_admin `ens1`이 4/35 task를 끝낸 뒤 10:12 KST부터 Playwright 응답을 기다리며 멈췄습니다(약 28분 동안 vLLM 요청 0).
  그 프로세스만 PID로 내리고 shopping_admin 세트 b를 복원한 뒤 같은 `ver1/evaluate.py` 인자로 다시 띄웠습니다(10:42 KST, 끝난 task는 건너뜀).
  그래서 `progress.txt`에 `FAILED web ens1 shopping_admin`과 첫 `all`의 `WebArena pipeline FAILED`가 남아 있습니다.
  모든 job이 끝난 뒤 `all`을 다시 실행해 `COMPLETE a3090`을 찍었습니다.
  Playwright 대기에는 시간 제한이 없어 보여서 다른 서버에서도 같은 멈춤이 생길 수 있습니다.

다른 서버 결과와 합치기 전의 중간 결과입니다.

## 성공률

| job | site | n | 성공 | 성공률 (%) | 노트가 action을 바꾼 step (`changed`) |
|---|---|---|---|---|---|
| ens1 | shopping_admin | 35 | 5 | 14.29 | 153 / 597 |
| context | gitlab | 30 | 12 | 40.00 | 103 / 463 |
| fewshot | gitlab | 30 | 11 | 36.67 | 0 / 490 (노트 없음) |

## 처리 시간

| job | 시작 – 끝 (KST) | step/task | 비고 |
|---|---|---|---|
| shopping_admin ens1 | 09:57 – 13:06 | 17.1 | 멈춤 약 30분 포함. 재시작 뒤 14 s/step |
| gitlab context | 09:59 – 12:28 | 15.4 | |
| gitlab fewshot | 09:59 – 11:59 | 16.3 | |

## `summary` 원문 (eval 부분)

```
== runs/v1r_4s/web_K3/eval
context  all=40.00 (n=30) | gitlab=40.0(30)
ens1     all=14.29 (n=35) | shopping_admin=14.3(35)
fewshot  all=36.67 (n=30) | gitlab=36.7(30)
```
