# Self-teacher boosting (ver1 / ver2)

spec_ver1(K-shot demonstration → policy boosting)과 spec_ver2(trial 간 world model boosting)를 ALFWorld와 WebArena-Lite에서 구현한 저장소.
- 세 서버에서 ver1 K=3 실행: [GUIDE_v1_K3.md](GUIDE_v1_K3.md), ver2 실행: [GUIDE_v2.md](GUIDE_v2.md)
- 네 서버에서 ver1 K=3 + K-shot baseline(ALFWorld Qwen3-8B, WebArena Qwen3-32B): [GUIDE_v1_4s.md](GUIDE_v1_4s.md), baseline 구현: [docs/BASELINES.md](docs/BASELINES.md), Claude Code용 runbook: [GUIDE_v1_4s_agent.md](GUIDE_v1_4s_agent.md), 데이터 규칙: [GUIDE_DEMOS.md](GUIDE_DEMOS.md)
- boosting2(`spec_boosting2.md`: 모든 step의 gradient, round마다 feedback 하나)를 네 서버에서: [GUIDE_b2.md](GUIDE_b2.md)
- boosting2 수정안(넓은 채점 범위, 계수 합 ≤ 1, 다시 읽지 않기, 첫 선택 기준의 채택)을 네 서버에서: [GUIDE_b2fix.md](GUIDE_b2fix.md)
- 파일 구성·명령·구현 결정: [docs/REFERENCE.md](docs/REFERENCE.md)
