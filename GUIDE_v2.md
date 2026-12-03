# ver2 실행 가이드 (세 서버)

ver2는 한 task를 여러 trial 풀면서, trial 사이에 world model을 boosting합니다(spec_ver2). 서버마다 맡는 group은 ver1과 같습니다.

| server | WebArena | ALFWorld | 컨테이너 세트 |
|---|---|---|---|
| s5090 | shopping (45) | pick_clean (31), look_at_obj (18) | a b c |
| a3090 | shopping_admin (35) | simple (24), heat (23) | a b |
| b3090 | gitlab (30), reddit (19) | cool (21), two_obj (17) | a b |

- **arm:** none(π_θ, 학습 없음) / context / ens1 / ens. 한 task에 5 trial을 돌립니다(`TRIALS`).
- **사이트 복원:** WebArena는 trial마다 사이트를 복원한 뒤 시작합니다. JitRL `--restore_each_trial`과 같은 방식이고, 앞 trial이 바꾼 상태로 다음 trial이 통과하는 일을 막습니다. 한 번에 약 50초가 걸립니다.
- **시연:** trial은 few-shot 없이 π_θ로 시작하므로 시연이 필요 없습니다. stage0 진단만 `data/alfworld_demos.json`과 `data/webarena_demos.json`의 앞 10개를 씁니다. WebArena 시연 파일이 아직 없으면 WebArena stage0만 건너뜁니다.

## 1. 준비

설치, venv, 모델, 사이트 복원 연결은 [GUIDE_v1_K3.md](GUIDE_v1_K3.md) 1–5절과 같습니다. ver1을 돌린 서버라면 이미 끝난 상태입니다.

- **ver1이 아직 돌고 있으면 그 폴더에서 `git pull` 하지 마세요.** 돌고 있는 스크립트 파일이 바뀌면 bash가 꼬일 수 있습니다. ver2를 바로 시작하려면 새 폴더에 clone합니다.
  ```bash
  git clone git@github.com:leejjae/boosting.git /workspace/boosting_v2 && cd /workspace/boosting_v2
  cp /workspace/boosting/third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json \
     third_party/jitrl/experiments/webarena_sd/host/      # git에 없는 접속 파일
  ```
  - 이 경우 ver1의 WebArena 수집 프로세스는 먼저 꺼 둡니다(`pkill -f "gen_demos_webarena.py collect"`). 컨테이너 세트를 ver2가 씁니다.
- **WebArena는 ver1과 동시에 돌리지 않습니다.** ver2는 trial마다 같은 컨테이너 세트를 복원하므로, 같은 세트를 쓰는 ver1 WebArena 평가가 망가집니다.

## 지금 할 일 (2026-12-03): ver2 WebArena만 먼저

ver2 WebArena 결과를 가장 먼저 봅니다. ALFWorld ver2, stage0, ver1 WebArena는 나중에 합니다. ver1 ALF는 그대로 둡니다.

```bash
# 1) 이 서버의 WebArena 작업을 모두 끔 (ver1 시연 수집 등). ver1 ALF는 건드리지 않음
pkill -f "gen_demos_webarena.py collect"
ps aux | grep -E "env webarena|gen_demos_webarena" | grep -v grep     # 아무것도 없어야 함

# 2) ver1이 /workspace/boosting에서 돌고 있으므로 새 폴더에 clone (위 1절)
git clone git@github.com:leejjae/boosting.git /workspace/boosting_v2 && cd /workspace/boosting_v2
cp /workspace/boosting/third_party/jitrl/experiments/webarena_sd/host/host_restore_connection.json \
   third_party/jitrl/experiments/webarena_sd/host/

# 3) 점검 후 WebArena만 실행 (a3090 / b3090)
scripts/run_v2.sh a3090 check
nohup scripts/run_v2.sh a3090 web > logs/a3090_v2_web.out 2>&1 &
scripts/run_v2.sh a3090 status
```

- **arm을 도는 순서:** 첫 pass에서는 task마다 none과 ens를 번갈아 돌립니다. 그래서 중간에 멈춰 보더라도 같은 task 위에서 두 arm을 비교할 수 있습니다. context와 ens1은 두 번째 pass에서 돌립니다.
- **결과 모으기:** `runs/v2/web/`를 s5090의 `/workspace/boosting/runs/v2/web/`로 rsync합니다.

## 2. smoke, 본 실행

```bash
scripts/run_v2.sh a3090 serve check        # vLLM 확인, 점검 (ver1과 같음)
scripts/run_v2.sh a3090 smoke              # ALFWorld 1 task와 WebArena 1 task, 2 trial (runs/v2_smoke)
nohup scripts/run_v2.sh a3090 > logs/a3090_v2.out 2>&1 &     # all: check → stage0 → (alf ∥ web)
```

- **smoke 출력:** trial마다 `act …s learn …s restore …s` 형태로 행동 시간, 학습 시간, 복원 시간이 나옵니다. 이 값으로 전체 시간을 가늠합니다.
- **WebArena 진행 방식:** 컨테이너 세트마다 stream 하나가 돌고, 각 stream은 site 태스크를 n개 간격으로 나눠 맡습니다. stream 안에서는 arm을 차례로 돌립니다.
- **ALFWorld 진행 방식:** arm 4개를 `ALF_SHARDS`(기본 2)개 프로세스로 나눠 돌립니다.
- **단계별 실행:** `scripts/run_v2.sh a3090 stage0`, `… alf`, `… web`처럼 따로 돌릴 수 있습니다. 끝난 trial 파일은 건너뛰므로, 같은 명령을 다시 실행하면 이어서 돕니다.

## 3. 진행 확인과 결과

```bash
scripts/run_v2.sh a3090 status      # arm마다 끝난 trial 수 / 목표 수 (task 수 × 5)
tail -f logs/v2/a3090/progress.txt
scripts/run_v2.sh a3090 summary     # arm별 trial별 성공률 (Average / Final)
```

- **결과 위치:** `runs/v2/{alf,web}/<arm>/…/task_XXXX/trial_YY.json`. 파일 이름이 task 단위라 세 서버의 `runs/v2`를 그대로 합칠 수 있습니다.
  - 예: `rsync -a a3090:/workspace/boosting/runs/v2/ runs/v2/`
- **stage0 보고서:** `runs/v2/stage0_{alf,web}/stage0_<server>.json`.
- **ablation (spec 6.3):** `V2_FLAGS="--no_refit" RUNS=runs/v2_norefit scripts/run_v2.sh a3090 alf web`처럼 결과 폴더를 따로 둡니다.
