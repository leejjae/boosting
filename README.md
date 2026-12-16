# boosting

LLM 정책 위의 training-free gradient boosting을 ALFWorld와 WebArena-Lite에서 실험하는 저장소입니다. feedback 문장 f_j의 log-ratio를 약한 학습기로 씁니다.

- **Setting 1 (b2lr):** expert demonstration 3개로 boosting합니다. 구현은 `ver1/boost2.py`, runbook은 `GUIDE_b2lr.md`입니다.
- **LoRA SFT baseline:** 같은 데이터로 학습한 LoRA입니다. 구현은 `ver1/lora_sft.py`, 실행은 `scripts/run_lora_sft.sh`입니다.
- **Setting 2 (rl3):** rollout과 성공 여부만으로 boosting합니다. 구현은 `ver1/rl3.py`, runbook은 `GUIDE_rl3.md`입니다.

**처음이면 [guideline.md](guideline.md)를 읽습니다.** 거기에 다음이 있습니다.
- 방법의 정의
- 현재 구성과 결과
- 실행 명령
- 서버 공통 규칙
- 결과 위치
- 코드 지도와 문서 목록

의존성: `third_party/jitrl`(ALFWorld와 WebArena 환경, 사이트 복원), venv `/workspace/venvs/{jitrl,webarena,vllm,lora}`
