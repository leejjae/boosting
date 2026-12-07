# Specification ver1: K-shot expert demonstration으로 하는 self-teacher boosting

> ver1은 policy $\pi_k(a \mid s)$를 boosting한다. 정답은 expert의 action이다.
> 한 task를 여러 trial 하는 setting에서 world model을 boosting하는 방법은 `spec_ver2.md`에 있다.

---

## 0. 요약

파라미터를 고정한 LLM agent에게 처음 보는 환경의 expert demonstration $K$개를 준다. feedback 하나를 읽힌 LLM이 self-teacher이다. demonstration의 expert action을 정답으로 삼아, 지금 모형이 expert와 다르게 고르는 step을 찾고, 그것을 고쳐 주는 self-teacher를 gradient boosting으로 하나씩 더한다. evaluation에서는 그렇게 만든 ensemble로 test task를 한 번씩 푼다.

- 파라미터는 갱신하지 않는다. 필요한 미분은 forward 확률의 닫힌 식이다.
- evaluation 중에는 reward나 성공 신호를 쓰지 않는다. 쓰는 supervision은 demonstration $K$개뿐이다.
- boosting되는 모형은 policy이고, weak learner는 self-teacher가 만든 차이이다.
- $K \ge 2$에서는 demonstration을 prompt에도 넣는다(few-shot). boosting할 때는 leave-one-out(LOO)으로, 정답을 재는 demonstration만 prompt에서 뺀다.
- 그래서 ensemble은 few-shot LLM에서 출발하고, 질문은 "few-shot 위에 boosting이 더할 것이 있는가"이다.

---

## 1. 표기

| 기호 | 뜻 |
|---|---|
| $\pi_\theta$ | 파라미터 $\theta$를 고정한 LLM. feedback이 없는 처음 모형 |
| $D = \{d_1, \dots, d_K\}$ | expert demonstration $K$개. $D_{-i}$는 $d_i$를 뺀 나머지 |
| $(s_t, a_t)$ | demonstration의 step $t$: state와 expert가 고른 action. 모든 demonstration의 step을 통틀어 $t$로 센다 |
| $f_k$, $\alpha_k$ | $k$번째 feedback(글)과 그 계수 |
| $q_k$ | self-teacher. $f_k$를 넣은 LLM |
| $h_k(s, a)$ | weak learner. self-teacher가 feedback 없는 LLM과 다르게 고르는 정도 |
| $F_k(s, a)$ | self-teacher $k$개를 더한 모형이 action $a$에 주는 점수 |
| $\pi_k$ | ensemble. $F_k$를 확률로 바꾼 것. $\pi_0 = \pi_\theta$ |
| $\ell_t$, $L$ | step $t$의 손실, 전체 손실 |
| $g_t(a)$ | 손실을 점수로 미분한 것 (gradient) |
| $c$, $h_c$ | 아직 채택되지 않은 후보 feedback과 그 weak learner |
| $d^\ast$, $A$ | 라운드에서 고른 demonstration, 그 안에서 LLM에 보여 준 step의 묶음 |
| $L_{\setminus d^\ast}$ | $d^\ast$ 밖의 step에서 잰 손실 |
| $\pi_k(\cdot \mid s; \alpha)$ | 후보 $c$를 $k$번째 feedback 자리에 계수 $\alpha$로 넣은 모형. $\alpha = 0$이면 $\pi_{k-1}$이고, 채택하면 $\alpha = \alpha_k$인 $\pi_k$가 된다 |

아래 첨자 $k$는 더한 self-teacher의 개수이다. 처음 모형이 $F_0$이고, $k$번째 self-teacher를 더하면 $F_k$이다.

---

## 2. Preliminaries

### 2.1 설정

파라미터 $\theta$를 고정한 LLM $\pi_\theta$가 처음 보는 환경에서 task를 푼다. state $s$는 지금까지의 상호작용 기록이고, agent는 $s$를 보고 action $a$를 낸다.

- $\theta$를 갱신할 수 없다.
- evaluation 중에는 reward나 성공 신호가 주어지지 않는다.
- evaluation 전에, 같은 환경의 다른 task에 대한 expert demonstration $K$개가 주어진다. $K \in \{1, 3, 5, 10\}$을 본다.
- test task는 한 번씩만 푼다.

### 2.2 Gradient boosting

gradient boosting은 처음 모형 $F_0$에 단순한 함수(weak learner) $h_k$를 하나씩 더해 좋은 모형을 만든다. 분류에서는 모형이 class마다 점수를 주고, 점수를 확률로 바꾸고, 정답 class에 준 확률의 음의 로그를 손실로 쓴다. 라운드 $k$는 네 단계이다.

| 단계 | 하는 일 |
|---|---|
| ① gradient | 손실을 점수로 미분한다. 지금 모형 $F_{k-1}$이 어디서 어느 쪽으로 틀렸는지 알려 준다 |
| ② weak learner | gradient와 같은 방향인 함수 $h_k$를 구한다. 보통은 학습으로 얻는다 |
| ③ line search | 손실이 가장 줄어드는 계수 $\alpha_k$를 정한다 |
| ④ 갱신 | $F_k = F_{k-1} + \alpha_k h_k$ |

파라미터 학습이 필요한 것은 ②뿐이고, ①과 ③은 정답이 있어야 계산된다. 그래서 풀 것은 두 가지이다. 학습 없이 함수를 얻는 방법(3.1절)과 정답(3.3절).

---

## 3. Method

### 3.1 Self-teacher와 weak learner

**어떻게.** feedback $f_k$는 demonstration에서 뽑은 글이다. 관찰 기록일 수도 있고 서술(reflection)일 수도 있다. 같은 LLM에 $f_k$를 넣은 것이 self-teacher이다.

$$
q_k(a \mid s) := \pi_\theta(a \mid s, f_k)
$$

weak learner는 self-teacher가 feedback 없는 LLM과 다르게 고르는 정도이다.

$$
h_k(s, a) := \log q_k(a \mid s) - \log \pi_\theta(a \mid s)
$$

**왜 $q_k$를 그대로 더하지 않는가.** $q_k$ 안에는 $\pi_\theta$가 이미 들어 있다. 그대로 더하면 $\pi_\theta$가 아는 것이 self-teacher 수만큼 겹쳐 더해진다. feedback이 만든 변화만 떼어 낸 것이 $h_k$이다. *(부록 D)*

**이득.**

- 학습이 없다. forward 두 번(feedback을 넣고, 빼고)으로, 어떤 state에서도 값이 나오는 함수 하나를 얻는다.
- $f_k$와 무관한 state에서는 $q_k \approx \pi_\theta$이므로 $h_k \approx 0$이다. 어느 state에 어느 feedback을 쓸지 따로 고를 필요가 없다.

### 3.2 Ensemble

**어떻게.** feedback 없는 LLM에서 출발해 self-teacher를 하나씩 더한다.

$$
F_0 := \log \pi_\theta, \qquad F_k := F_{k-1} + \alpha_k\, h_k, \qquad \pi_k(a \mid s) := \frac{\exp F_k(s, a)}{\sum_{a'} \exp F_k(s, a')}
$$

$a'$는 그 state에서 고를 수 있는 action이다. 풀어 쓰면 $F_k = (1 - \sum_j \alpha_j)\log \pi_\theta + \sum_j \alpha_j \log q_j$로, feedback 없는 LLM과 self-teacher들을 로그에서 가중 평균한 것이다.

**왜.** gradient boosting의 모형과 같은 꼴이다. class가 action이고 처음 모형이 $\log \pi_\theta$이다.

**이득.** $\alpha_k = 1$은 $f_k$를 context에 넣은 것과 같은 세기이다($F_1 = \log q_1$). 계수의 눈금이 정해진다.

모형의 꼴은 정해졌지만 $f_k$와 $\alpha_k$를 무엇으로 정할지가 남았다. 그러려면 정답이 필요하다.

### 3.3 정답, 손실, prompt 규칙

**어떻게.** 정답은 expert의 action이다.

$$
\ell_t := -\log \pi_k(a_t \mid s_t), \qquad L := \sum_t \ell_t
$$

expert의 action은 환경의 명령어 형식 그대로이므로, "같은 action인가"는 문자열이 같은가로 정해진다.

$K \ge 2$에서는 demonstration을 prompt에도 넣되(few-shot), 정답을 재는 demonstration만 뺀다(leave-one-out).

| 언제 | prompt에 넣는 demonstration |
|---|---|
| boosting 중, $d_i$에 속한 step에서 | $D_{-i}$ |
| evaluation | $D$ 전부 |

식에는 이것을 따로 적지 않는다. $d_i$에 속한 step $t$에서 $\pi_\theta(a \mid s_t)$는 $\pi_\theta(a \mid s_t, D_{-i})$를, $q_k(a \mid s_t)$는 $\pi_\theta(a \mid s_t, D_{-i}, f_k)$를 뜻한다.

**왜 expert action인가.** 정답은 LLM 밖에서 와야 한다. 실행한 action을 정답으로 두면 지난 행동을 따라 하게 만드는 feedback이 통과하고, self-teacher의 선택을 정답으로 두면 계수가 항상 1이 된다. expert의 action은 "그 state에서 무엇을 했어야 하는가"를 직접 알려 준다.

**왜 leave-one-out인가.** 정답을 재는 demonstration이 prompt에 있으면 답을 보고 푸는 것이 된다. 나머지는 넣지 않을 이유가 없다.

**이득.** 처음 모형이 few-shot LLM이다. 통과하는 feedback이 없으면 few-shot 그대로이므로, 질문이 "few-shot 위에 boosting이 더할 것이 있는가"로 정해진다.

이제 라운드 $k$의 네 단계이다. 지금 모형은 $F_{k-1}$이다.

### 3.4 ① Gradient: 어디가 틀렸는가

**어떻게.** 손실 $\ell_t$를 점수로 미분한다. *(부록 A)*

$$
g_t(a) = \mathbb{1}[a = a_t] - \pi_{k-1}(a \mid s_t)
$$

"expert의 선택 − 모형의 선택"이다.

**왜 backprop이 필요 없는가.** 미분하는 변수가 $\theta$가 아니라 점수이고, 식에 들어가는 것은 forward로 얻은 확률뿐이다.

**이득.** 모형이 expert의 action에 낮은 확률을 준 step이 바로 드러난다.

*예: 모형은 drawer를 열려 했는데 expert는 cabinet을 열었다. 이 step에서 gradient가 크다.*

### 3.5 ② Weak learner: 제안하고 거르기

gradient는 demonstration의 step에서만 정의된다. test task의 새 state에서도 쓰려면 어디서나 계산되는 함수로 옮겨야 한다.

**어떻게.**

1. step당 평균 손실이 가장 큰 demonstration $d^\ast$를 고른다.
2. $d^\ast$ 안에서 손실이 큰 step $m$개($A$)를 LLM에 보여 주고, 후보 feedback $c$를 $N$개 쓰게 한다.
3. 후보마다 self-teacher $q_c$와 weak learner $h_c$를 만든다. 3.1절의 식에서 $f_k$ 자리에 후보 $c$를 넣은 것이다.

   $$
   q_c(a \mid s) := \pi_\theta(a \mid s, c), \qquad h_c(s, a) := \log q_c(a \mid s) - \log \pi_\theta(a \mid s)
   $$

   - **기준은 $\pi_\theta$이다.** $q_c$의 prompt에는 후보 $c$ 하나만 넣고, 이미 채택된 $f_1, \dots, f_{k-1}$은 넣지 않는다. 그래서 $h_c$는 "지금 모형과의 차이"가 아니라 "$c$ 하나가 feedback 없는 LLM을 바꾸는 정도"이다. 앞의 feedback과의 관계는 검사식의 $\pi_{k-1}$이 맡는다.
   - **prompt 규칙(3.3절)을 따른다.** $d_i$에 속한 step $t$에서는 $h_c(s_t, a) = \log \pi_\theta(a \mid s_t, D_{-i}, c) - \log \pi_\theta(a \mid s_t, D_{-i})$이다.
   - **계산하는 곳.** $d^\ast$ 밖의 모든 step $t$에서, 그 state에서 고를 수 있는 모든 action $a$에 대해 계산한다. 아래 검사식의 평균에 모든 action의 값이 필요하기 때문이다. step마다 forward 두 번(후보를 넣고, 빼고)이고, 뺀 쪽은 모든 후보가 공유하므로 미리 저장해 둔다.
4. $d^\ast$ 밖의 step에서 gradient와 같은 방향인 후보만 남긴다.

$$
\sum_{t \notin d^\ast}\sum_{a} g_t(a)\,h_c(s_t, a) = \sum_{t \notin d^\ast}\Big[h_c(s_t, a_t) - \mathbb{E}_{a \sim \pi_{k-1}(\cdot \mid s_t)}\big[h_c(s_t, a)\big]\Big] > 0
$$

우변의 뜻은 "후보 self-teacher가 expert의 action을, 지금 모형이 고르던 action들보다 더 밀어 주는가"이다.

**왜 이 검사인가.** 이 값이 양수라는 것은 "후보를 조금 더하면 손실이 줄어든다"와 같은 말이다. *(부록 B)* gradient boosting이 weak learner에 요구하는 조건이다.

**왜 $d^\ast$를 빼는가.** 후보를 쓸 때 본 demonstration으로 검사하면, 본 것을 옮겨 적은 후보가 통과한다. 다른 demonstration에서도 통하는 feedback만 남긴다.

**이득.** LLM은 후보를 내기만 한다. 쓸 만한지는 프롬프트가 아니라 gradient가 판정한다.

*예: 후보 "이 환경에서 컵은 cabinet 안에 있다". 이 글을 읽은 self-teacher가 다른 demonstration에서도 expert가 고른 action의 확률을 올리면 통과한다.*

### 3.6 ③ Line search: 얼마나 더할 것인가

통과한 후보는 "조금 더하면 손실이 준다"는 것만 확인됐다. 얼마나 더할지는 아직 모른다.

**어떻게.** 후보 $c$를 $k$번째 feedback 자리에 계수 $\alpha$로 넣은 모형(점수 $F_{k-1} + \alpha h_c$)을 $\pi_k(\cdot \mid s; \alpha)$라 쓰면 *(부록 B)*

$$
\frac{\partial L_{\setminus d^\ast}}{\partial \alpha} = -\sum_{t \notin d^\ast}\Big[h_c(s_t, a_t) - \mathbb{E}_{a \sim \pi_k(\cdot \mid s_t; \alpha)}\big[h_c(s_t, a)\big]\Big]
$$

이다. ②의 검사식과 같은 식이고 평균을 내는 모형만 바뀌었다. 이 값이 0이 되는 $\alpha$를 $0 \le \alpha \le 1$에서 찾는다. 1에서도 음수이면 $\alpha = 1$로 둔다.

**왜.**

- 손실은 $\alpha$에 대해 볼록이라 *(부록 C)* 0이 되는 곳이 많아야 하나이고, 범위를 반씩 좁히면 찾는다.
- $\alpha$는 "이 self-teacher를 얼마나 더했을 때 expert의 action을 가장 잘 맞히는가"이다.
- 상한 1은 context에 넣은 것과 같은 세기이다. 그보다 세게 더하지 않는다.

**이득.** 저장해 둔 확률만으로 계산한다. LLM을 다시 부르지 않는다.

*예: 다른 demonstration 일부에서 expert가 cabinet이 아닌 곳으로 갔다면, $\alpha$는 1보다 작은 값에서 멈춘다.*

### 3.7 ④ 갱신과 멈춤

남은 후보 중 $L_{\setminus d^\ast}$를 가장 많이 줄이는 것을 $f_k$로 채택한다. 그 self-teacher가 $q_k$, 계수가 $\alpha_k$이다.

$$
F_k = F_{k-1} + \alpha_k\, h_k
$$

①로 돌아간다. 통과하는 후보가 없거나 $T$ 라운드에 닿으면 멈춘다.

한 라운드에서 정하는 것은 새 계수 하나이고, 앞의 계수는 그대로 둔다. 새 feedback이 앞의 feedback과 겹치는 것이 로그에서 보이면, 라운드 끝에 기존 계수를 하나씩 다시 line search하는 단계를 켠다(계산은 저장한 확률만 쓴다).

### 3.8 Evaluation

prompt에 $D$ 전부를 넣고, 마지막 ensemble로 action을 고른다.

$$
\pi_k(a \mid s) \propto \pi_\theta(a \mid s)\,\exp\Big(\sum_{j=1}^{k} \alpha_j\, h_j(s, a)\Big)
$$

boosting 때의 처음 모형은 "$K-1$개를 본 LLM"이고 evaluation 때는 "$K$개를 본 LLM"이라, 계수를 맞춘 조건과 쓰는 조건이 거의 같다.

### 3.9 $K = 1$

뺄 것을 빼면 prompt에 남는 demonstration이 없다. 그래서 prompt에 demonstration 없이 boosting만 한다. 검사도 같은 trajectory 안에서, 후보에 보여 준 step을 뺀 나머지($t \notin A$)로 한다. evaluation은 두 가지를 돌린다.

| | evaluation의 prompt | 성격 |
|---|---|---|
| (가) | demonstration 없음 | 계수를 맞춘 조건과 같다. 1-shot baseline보다 낮을 수 있다 |
| (나) | demonstration 있음 | 조건이 다르다. 1-shot 근처에서 출발한다 |

(나)는 "demonstration 없이 맞춘 계수를 그대로 옮겨 썼다"고 적어야 하고, 계수가 그 조건에서 최적이라고는 주장할 수 없다. 주장은 $K \ge 2$의 결과로 세운다.

### 3.10 전체 절차

**Boosting (evaluation 전).**

1. 모든 demonstration의 step에서 $\pi_\theta$의 action 확률을 계산해 저장한다(prompt 규칙을 따른다).
2. 라운드를 최대 $T$번 반복한다.
   1. 각 step의 $\ell_t$와 $g_t$를 계산한다(① gradient, 3.4절).
   2. $d^\ast$와 $A$를 고르고 후보 $N$개를 받는다. $d^\ast$ 밖에서 gradient와 같은 방향인 후보만 남긴다(② weak learner, 3.5절).
   3. 남은 후보마다 계수를 찾는다(③ line search, 3.6절).
   4. 손실을 가장 많이 줄이는 후보를 더한다(④ 갱신, 3.7절). 남은 후보가 없으면 반복을 끝낸다.

**Evaluation.**

3. prompt에 $D$ 전부를 넣고, 마지막 ensemble로 test task를 한 번씩 푼다(3.8절).

**비용.** prompt가 demonstration마다 달라서, 확률을 $K$가지 prompt로 따로 계산한다. 라운드마다 (후보 수 × $d^\ast$ 밖의 step 수)번의 forward가 들고, evaluation에서는 step마다 (채택된 feedback 수 + 1)번이 든다.

---

## 4. Gradient boosting과의 대응

| gradient boosting | 여기서 |
|---|---|
| 데이터 (입력, 정답) | demonstration의 step: 입력 $s_t$, 정답 $a_t$ |
| class | action |
| 처음 모형 $F_0$ | few-shot LLM의 $\log \pi_\theta$ |
| weak learner $h_k$ | self-teacher $q_k$가 만든 차이 $\log q_k - \log \pi_\theta$ |
| ① gradient | expert의 선택 − 모형의 선택 |
| ② $h_k$를 학습 | 못 맞힌 step을 보고 feedback을 쓰게 하고, gradient로 거른다 |
| ③ line search | $\partial L_{\setminus d^\ast} / \partial \alpha = 0$ |
| ④ $F_k = F_{k-1} + \alpha_k h_k$ | 같다 |
| 완성된 모형의 사용 | 그 모형으로 test task의 action을 고른다 |

---

## 5. 성질과 한계

- **soft voting과 다르다.** 다음 self-teacher를 지금 ensemble이 expert와 다르게 고르는 step에서 만든다. 앞의 feedback이 이미 고친 step은 손실이 작아 다시 뽑히지 않는다. 계수도 손실로 정해진다.
- **기존 방식을 특수한 경우로 포함한다.** 모든 $\alpha_k = 1$이면 log-ratio를 그대로 누적하는 Method 1이다. feedback들이 서로 독립인 정보이면 이것은 feedback을 전부 context에 넣은 self-teacher와 같다. *(부록 E)*
- **보장의 범위.** 식이 보장하는 것은 demonstration에서 expert의 action을 더 잘 맞힌다는 것까지이다. test task는 다른 task이므로 성공률은 실험으로 확인해야 한다.
- **더할 것이 없을 수 있다.** few-shot LLM이 남은 demonstration의 expert action을 이미 잘 맞히면 통과하는 후보가 없고, 방법은 few-shot과 같아진다.
- **계수가 전부 1에 붙을 수 있다.** 그 경우 얻은 것은 feedback을 고르는 절차뿐이다.

---

## 6. 실험

### 6.1 단계 0: 남는 손실

leave-one-out에서 few-shot LLM($\pi_0$)의 손실이 얼마나 남는지 본다. demonstration별·step별 $\ell_t$와, expert의 action이 1위인 step의 비율을 낸다. 남는 손실이 거의 없으면 boosting이 고칠 곳이 없고 방법은 few-shot과 같아지므로, 여기서 방향을 다시 정한다.

### 6.2 단계 1: 검증용 demonstration에서의 비교

boosting에 쓰지 않은 demonstration을 따로 둔다(분석 전용, $K$에 세지 않는다. ALFWorld는 training split에서 가져온다). 그 step에서 expert action의 평균 log 확률을 비교한다. prompt에는 $D$ 전부를 넣는다.

| | 구성 |
|---|---|
| (i) | few-shot만 ($\pi_0$) |
| (a) | few-shot + 채택된 feedback을 전부 context에 넣은 LLM |
| (b) | few-shot + ensemble, 계수 1 고정 |
| (c) | few-shot + ensemble, boosting으로 정한 계수 |

- (c)가 (i)보다 높아야 boosting이 few-shot 위에 무언가를 더한 것이다.
- (c)가 (a)보다 높아야 ensemble을 쓸 이유가 있다.
- (c)와 (b)의 차이가 계수의 기여이다.

$K$를 바꿔도 (c)가 (a)를 넘지 못하면 이 방향은 접는다.

### 6.3 단계 2: task 성공률

단계 1을 통과하면 한다. test task를 한 번씩 풀고 성공률을 잰다.

- **방법.** (i), (a), (b), (c)
- **$K$.** 1, 3, 5, 10. $K = 1$은 3.9절의 (가), (나)
- **baseline에 주는 것.** 모든 방법에 같은 demonstration을 준다. 결과 표에 각 방법이 받는 것을 적는다.

### 6.4 Ablation

- **prompt에 few-shot을 넣지 않는 구성.** boosting과 evaluation 모두 demonstration 없이 한다. few-shot과 boosting이 겹치는 정보인지 더해지는 정보인지를 본다.
- **정답의 출처 (선택).** expert demonstration 대신 자가판정으로 고른 자기 trajectory를 정답으로 쓴다. 나빠지는 정도가 expert demonstration을 쓰는 근거가 된다.
- **라운드 수 $T$.** 1, 3, 5

### 6.5 남길 로그

- 라운드마다: $d^\ast$, $A$의 step, 후보 글, 후보별 검사값, 후보별 계수, 손실 감소, 채택 여부
- 라운드마다: 전체 평균 손실, demonstration별 평균 손실
- 끝난 뒤: 채택된 feedback 수, 계수의 분포(상한 1에 붙은 비율, 0과 1 사이인 비율)
- evaluation: step마다 few-shot만 썼을 때의 선택과 ensemble의 선택이 달랐는지

### 6.6 구현 순서

prompt에 few-shot을 넣지 않는 구성(6.4절)을 먼저 구현한다. 손실이 많이 남아서 boosting이 제대로 도는지(손실이 내려가는지, 계수가 갈리는지)를 확인하기 쉽고, prompt가 한 가지라 가볍다. 거기서 코드가 맞는 것을 본 뒤 LOO로 넘어간다.

---

## 7. 정해야 할 것

| 항목 | 기본값 | 비고 |
|---|---|---|
| $m$ (보여 줄 step 수) | 3 | |
| $N$ (후보 수) | 5 | |
| $T$ (라운드 수) | 5 | |
| $K$를 세는 단위 | task type마다 $K$개 | ALFWorld에서 ReAct가 쓰는 단위. 환경 전체로 $K$개로 할지 확인 필요 |
| 후보를 쓸 때 보여 주는 내용 | $A$의 state와 expert action | 지금 모형이 고르려던 action도 함께 보여 줄지 |
| feedback의 형식 | 자유 (관찰 기록, 서술) | 형식을 정할지 |
| WebArena의 demonstration 출처 | 미정 | training split이 없으면 따로 구해야 한다 |
| demonstration이 context에 다 안 들어갈 때 | prompt에는 일부만, 나머지는 boosting에만 | WebArena에서 해당할 수 있다 |
| JitRL과의 비교 조건 | 미정 | 받는 것이 다르다. 같은 demonstration을 주는 구성이 가능한지 확인 |
| thought를 쓰는 agent의 action 확률 | 지금 코드의 방식 | demonstration의 step에서 thought를 어떻게 둘지 확인 |

---

## 부록

### A. Gradient (3.4절)

$\ell_t = -F_{k-1}(s_t, a_t) + \log \sum_{a'} \exp F_{k-1}(s_t, a')$이다. $F_{k-1}(s_t, a)$로 미분하면 첫 항에서 $-\mathbb{1}[a = a_t]$가, 둘째 항에서 $\pi_{k-1}(a \mid s_t)$가 나온다. 부호를 바꾸면 $g_t(a)$이다. $\blacksquare$

### B. 검사식과 line search 식 (3.5, 3.6절)

3.5절의 검사식과 3.6절의 line search 식은 둘 다 $L_{\setminus d^\ast}$를 계수 $\alpha$로 미분한 것이다. $L_{\setminus d^\ast}$의 정의에서 출발해 차례로 보인다.

**1단계: 무엇을 미분하는가.** 후보 $c$를 계수 $\alpha$로 더한 모형 $\pi_k(\cdot \mid s; \alpha)$가 $d^\ast$ 밖의 step에서 expert의 action을 얼마나 못 맞히는가가 $L_{\setminus d^\ast}$이다.

$$
L_{\setminus d^\ast} = \sum_{t \notin d^\ast} \ell_t, \qquad \ell_t = -\log \pi_k(a_t \mid s_t; \alpha)
$$

이 식에서 움직이는 것은 $\alpha$ 하나뿐이다. step $(s_t, a_t)$는 demonstration에 정해져 있고, $F_{k-1}$과 $h_c$는 forward로 계산해 저장한 숫자이다. 그래서 $L_{\setminus d^\ast}$는 $\alpha$만의 함수이고, 구할 것은 "$\alpha$를 조금 바꾸면 이 값이 얼마나 변하는가", 곧 $\partial L_{\setminus d^\ast} / \partial \alpha$이다.

**2단계: step 하나로 줄인다.** 합의 미분은 미분의 합이다.

$$
\frac{\partial L_{\setminus d^\ast}}{\partial \alpha} = \sum_{t \notin d^\ast} \frac{\partial \ell_t}{\partial \alpha}
$$

그래서 step 하나의 $\partial \ell_t / \partial \alpha$만 구하면 된다(3~6단계). 다 구한 뒤 7단계에서 다시 더한다.

**3단계: $\ell_t$를 점수로 쓴다.** 후보를 더한 모형에서 action $a$의 점수는 $F_{k-1}(s_t, a) + \alpha\, h_c(s_t, a)$이고, 확률은 점수를 softmax로 바꾼 것이다.

$$
\pi_k(a \mid s_t; \alpha) = \frac{\exp\big(F_{k-1}(s_t, a) + \alpha\, h_c(s_t, a)\big)}{\sum_{a'} \exp\big(F_{k-1}(s_t, a') + \alpha\, h_c(s_t, a')\big)}
$$

$a$에 expert의 action $a_t$를 넣고 $-\log$를 씌운다. 분수의 로그는 "분자의 로그 − 분모의 로그"이므로

$$
\ell_t = -\big[F_{k-1}(s_t, a_t) + \alpha\, h_c(s_t, a_t)\big] + \log \sum_{a'} \exp\big(F_{k-1}(s_t, a') + \alpha\, h_c(s_t, a')\big)
$$

이다. 첫 항은 expert action의 점수이고, 둘째 항은 모든 action의 점수를 합친 값이다.

**4단계: 첫 항을 미분한다.** $F_{k-1}(s_t, a_t)$는 $\alpha$와 무관해 미분하면 0이고, $\alpha\, h_c(s_t, a_t)$를 미분하면 $h_c(s_t, a_t)$이다. 앞의 부호까지 붙이면

$$
\frac{\partial}{\partial \alpha}\Big(-\big[F_{k-1}(s_t, a_t) + \alpha\, h_c(s_t, a_t)\big]\Big) = -h_c(s_t, a_t)
$$

이다.

**5단계: 둘째 항을 미분한다.** 로그의 미분은 "1 ÷ (로그 안쪽)"에 "안쪽의 미분"을 곱한 것이다.

- 로그 안쪽은 합 $\sum_{a'} \exp\big(F_{k-1}(s_t, a') + \alpha\, h_c(s_t, a')\big)$이다.
- 합의 각 항을 $\alpha$로 미분하면 자기 자신에 $h_c(s_t, a')$가 곱해진다. $e^{(\text{숫자}) + \alpha \times (\text{숫자})}$의 미분이기 때문이다.

따라서

$$
\frac{\partial}{\partial \alpha} \log \sum_{a'} \exp\big(F_{k-1}(s_t, a') + \alpha\, h_c(s_t, a')\big) = \sum_{a'} \frac{\exp\big(F_{k-1}(s_t, a') + \alpha\, h_c(s_t, a')\big)}{\sum_{a''} \exp\big(F_{k-1}(s_t, a'') + \alpha\, h_c(s_t, a'')\big)}\; h_c(s_t, a')
$$

이다. 분수는 3단계의 softmax 식 그대로이므로 $\pi_k(a' \mid s_t; \alpha)$이다. 그래서

$$
\frac{\partial}{\partial \alpha}(\text{둘째 항}) = \sum_{a'} \pi_k(a' \mid s_t; \alpha)\, h_c(s_t, a') = \mathbb{E}_{a \sim \pi_k(\cdot \mid s_t; \alpha)}\big[h_c(s_t, a)\big]
$$

이다. 각 action의 $h_c$를 그 action의 확률로 가중 평균한 값이다.

부록 A와 비교하면, 부록 A는 action 하나의 점수로 미분해서 합의 항 중 하나만 남았다. 여기서는 $\alpha$가 모든 action의 점수에 들어 있으므로 모든 항이 남고, 그래서 평균이 된다.

**6단계: step 하나의 결과.** 4단계와 5단계를 더한다.

$$
\frac{\partial \ell_t}{\partial \alpha} = -\Big[h_c(s_t, a_t) - \mathbb{E}_{a \sim \pi_k(\cdot \mid s_t; \alpha)}\big[h_c(s_t, a)\big]\Big]
$$

괄호 안은 "expert의 action에서 본 $h_c$"에서 "모형이 고를 action들에서 본 $h_c$의 평균"을 뺀 것이다.

- 괄호 안이 양수: 후보가 expert의 action을 다른 action들보다 더 밀어 준다. $\alpha$를 올리면 이 step의 손실이 준다.
- 괄호 안이 음수: 후보가 expert의 action보다 다른 action을 더 밀어 준다. $\alpha$를 올리면 이 step의 손실이 는다.

**7단계: 다시 더한다 (3.6절의 식).** 6단계의 결과를 2단계의 합에 넣는다.

$$
\frac{\partial L_{\setminus d^\ast}}{\partial \alpha} = -\sum_{t \notin d^\ast}\Big[h_c(s_t, a_t) - \mathbb{E}_{a \sim \pi_k(\cdot \mid s_t; \alpha)}\big[h_c(s_t, a)\big]\Big]
$$

이것이 3.6절의 식이다. 후보가 도움이 되는 step(양수)과 방해가 되는 step(음수)을 모두 더한 값이고, line search는 이 합이 0이 되는 $\alpha$, 곧 두 쪽이 균형을 이루는 곳을 찾는다.

**8단계: $\alpha = 0$에서 검사식이 된다 (3.5절의 식).** $\alpha = 0$이면 점수가 $F_{k-1}$ 그대로이므로 $\pi_k(\cdot \mid s_t; 0) = \pi_{k-1}(\cdot \mid s_t)$이다. 7단계의 식에 넣으면

$$
\frac{\partial L_{\setminus d^\ast}}{\partial \alpha}\bigg|_{\alpha = 0} = -\sum_{t \notin d^\ast}\Big[h_c(s_t, a_t) - \mathbb{E}_{a \sim \pi_{k-1}(\cdot \mid s_t)}\big[h_c(s_t, a)\big]\Big]
$$

이고, 오른쪽의 합은 3.5절 검사식의 값이다. 따라서

- 검사식이 양수이다.
- ⇔ $\alpha = 0$에서 $L_{\setminus d^\ast}$의 미분이 음수이다.
- ⇔ $\alpha$를 0에서 조금 올리면 $L_{\setminus d^\ast}$가 줄어든다.

3.5절의 "후보를 조금 더하면 손실이 줄어든다"는 이 뜻이다.

**9단계: gradient와의 내적과 같은 값이다.** 3.5절 검사식의 왼쪽은 gradient $g_t$와 $h_c$의 내적으로 적혀 있다. 부록 A의 $g_t(a) = \mathbb{1}[a = a_t] - \pi_{k-1}(a \mid s_t)$를 넣으면

$$
\sum_a g_t(a)\, h_c(s_t, a) = \sum_a \mathbb{1}[a = a_t]\, h_c(s_t, a) - \sum_a \pi_{k-1}(a \mid s_t)\, h_c(s_t, a) = h_c(s_t, a_t) - \mathbb{E}_{a \sim \pi_{k-1}(\cdot \mid s_t)}\big[h_c(s_t, a)\big]
$$

이다. 첫 합에서는 $a = a_t$인 항만 남고, 둘째 합은 평균이다. 8단계의 괄호 안과 같다. 그래서 "gradient와 같은 방향"(내적이 양수)과 "조금 더하면 손실이 준다"는 같은 말이다.

**10단계: 이미 채택된 계수.** 채택된 $f_j$의 계수 $\alpha_j$로 미분해도 1~7단계를 그대로 밟는다. $h_c$ 자리에 $h_j$가, $\pi_k(\cdot \mid s_t; \alpha)$ 자리에 지금 모형이 들어간다. 기존 계수를 다시 맞출 때(3.7절) 이 식을 쓴다.

**숫자로 확인.** $d^\ast$ 밖에 step이 두 개 있고, action은 셋이다. 후보는 open cabinet을 올리고 open drawer를 내린다.

| | action | $\pi_{k-1}$ | $h_c$ |
|---|---|---|---|
| step 1 (expert: open cabinet) | open cabinet | 0.2 | $+1.0$ |
| | open drawer | 0.5 | $-0.5$ |
| | go to sink | 0.3 | $0$ |
| step 2 (expert: open drawer) | open cabinet | 0.3 | $+1.0$ |
| | open drawer | 0.4 | $-0.5$ |
| | go to sink | 0.3 | $0$ |

$\alpha = 0$에서 6단계의 괄호 안을 step마다 계산한다.

- step 1: 평균 $= 0.2 \times 1.0 + 0.5 \times (-0.5) + 0 = -0.05$. 괄호 안 $= 1.0 - (-0.05) = 1.05$. 후보가 돕는다.
- step 2: 평균 $= 0.3 \times 1.0 + 0.4 \times (-0.5) + 0 = 0.1$. 괄호 안 $= -0.5 - 0.1 = -0.6$. 후보가 방해한다.
- 합(검사식) $= 1.05 - 0.6 = 0.45 > 0$. 검사를 통과한다. $\alpha = 0$에서 $L_{\setminus d^\ast}$의 미분은 $-0.45$이다.

line search에서 $\alpha$를 올리면 두 step 모두에서 open cabinet의 확률이 올라 평균이 커진다. step 1의 괄호 안은 줄고 step 2의 괄호 안은 더 음수가 된다. 계산하면 합이 $\alpha = 0.5$에서 약 $+0.06$, $\alpha = 0.6$에서 약 $-0.02$이므로, $\alpha \approx 0.57$에서 멈춘다. 이 후보는 상한 1까지 가지 않고, step 2를 망치지 않는 만큼만 더해진다. $\blacksquare$

### C. 볼록성 (3.6절)

부록 B의 식을 $\alpha$로 한 번 더 미분하면 $h_c(s_t, a_t)$는 사라지고 평균 항의 미분은 분산이 된다.

$$
\frac{\partial^2 L_{\setminus d^\ast}}{\partial \alpha^2} = \sum_{t \notin d^\ast} \mathrm{Var}_{a \sim \pi_k(\cdot \mid s_t; \alpha)}\big[h_c(s_t, a)\big] \ge 0 \qquad \blacksquare
$$

### D. $q_k$를 그대로 더하지 않는 이유 (3.1절)

| 더하는 것 | $f_k$와 무관한 state에서 일어나는 일 |
|---|---|
| 확률 $q_k$ | 확률의 합이 1이려면 $F_k = (1-\alpha_k)F_{k-1} + \alpha_k q_k$ 꼴이어야 한다. 새 self-teacher를 더할 때마다 앞의 self-teacher들의 몫이 모두 $(1-\alpha_k)$배로 줄어든다 |
| 로그 확률 $\log q_k$ | $q_k \approx \pi_\theta$이므로 $\log \pi_\theta$가 한 번 더 더해진다. 근거 없이 원래 높던 action이 더 높아진다 |
| 차이 $\log q_k - \log \pi_\theta$ | 0이 더해져 아무것도 바뀌지 않는다 |

셋째만 "무관한 feedback은 아무것도 더하지 않는다"를 만족한다. $\blacksquare$

### E. 모든 $\alpha_k = 1$일 때 (5장)

Bayes 정리로 $\pi_\theta(a \mid s, f_1, \dots, f_k) \propto \pi_\theta(a \mid s)\, p(f_1, \dots, f_k \mid s, a)$이다. feedback들이 $(s, a)$가 주어졌을 때 서로 독립이면 뒤 항은 $\prod_j p(f_j \mid s, a)$이고, $p(f_j \mid s, a) \propto q_j(a \mid s) / \pi_\theta(a \mid s)$이다. 따라서

$$
\pi_\theta(a \mid s, f_1, \dots, f_k) \propto \pi_\theta(a \mid s) \prod_{j=1}^{k} \frac{q_j(a \mid s)}{\pi_\theta(a \mid s)} = \pi_\theta(a \mid s)\exp\Big(\sum_{j=1}^{k} h_j(s, a)\Big)
$$

이고, 이것은 3.8절의 식에서 모든 $\alpha_j = 1$인 경우이다. $\blacksquare$

---

## specification_k_shot.md와 달라진 것

- RL part를 뺐다. KL-regularized update의 유도(그 문서의 부록 A)가 없다.
- 계수 $\beta w_j$가 $\alpha_k$ 하나가 됐다.
- log-ratio $r_j$를 weak learner $h_k$로 부른다. 계산은 같다.
- 번호를 0부터 센다. 처음 모형이 $F_0$이고, $k$번째 self-teacher를 더하면 $F_k$이다.
- 절차와 실험 계획은 그 문서를 따른다.
