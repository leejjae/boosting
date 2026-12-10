# Specification: Expert demonstration으로 하는 self-teacher boosting

> Setting 1(few-shot expert demonstration)의 방법이다. policy $\pi_k(a \mid s)$를 boosting하고, 정답은 expert의 action이다.
> `spec_ver1.md`의 방법을 고친 것이고, 달라진 것은 문서 끝에 모았다. Setting 2(rollout과 성공 신호)는 이 문서에서 다루지 않는다.

---

## 0. 요약

파라미터를 고정한 LLM agent에게 처음 보는 환경의 expert demonstration $N$개를 준다. feedback 하나를 읽힌 LLM이 self-teacher이고, self-teacher가 만든 점수 차이가 weak learner이다. 한 round는 gradient boosting의 네 단계 그대로이다.

1. **gradient.** 모든 demonstration의 모든 step에서 gradient를 계산한다. 지금 모형이 어디서 틀리는지가 나온다.
2. **weak learner.** gradient가 가장 큰 step $B$개를 LLM에 보여 주고 feedback 하나를 받는다.
3. **line search.** 그 feedback을 얼마나 섞을지를, LLM이 읽지 않은 demonstration에서 정한다.
4. **갱신.** 더한다.

- 파라미터는 갱신하지 않는다. 필요한 미분은 forward 확률의 닫힌 식이다.
- evaluation 중에는 reward나 성공 신호를 쓰지 않는다. 쓰는 supervision은 demonstration $N$개뿐이다.
- gradient는 step 단위로 계산한다. demonstration 단위가 쓰이는 곳은 3단계의 채점 범위와 prompt 규칙뿐이다.
- $N \ge 2$에서는 demonstration을 prompt에도 넣는다(few-shot). boosting할 때는 leave-one-out으로, 정답을 재는 demonstration만 prompt에서 뺀다.
- 그래서 ensemble은 few-shot LLM에서 출발하고, 질문은 "few-shot 위에 boosting이 더할 것이 있는가"이다.

---

## 1. 표기

| 기호 | 뜻 |
|---|---|
| $\pi_\theta$ | 파라미터 $\theta$를 고정한 LLM. feedback이 없는 처음 모형 |
| $\mathcal D = \lbrace d_n \rbrace_{n=1}^{N}$ | expert demonstration $N$개 |
| $(s_t, a_t)$ | demonstration의 step $t$: state와 expert가 고른 action. 모든 demonstration의 step을 통틀어 $t$로 센다. $t \in d_n$은 step $t$가 $d_n$에 속한다는 뜻이고, $t \in \mathcal D$는 어느 demonstration의 step이든 가리킨다 |
| $k$, $K$ | round 번호와 round 수의 상한 |
| $B$, $\mathcal B_k$ | round마다 LLM에 보여 주는 step 수, round $k$에 보여 준 step의 묶음 |
| $f_k$, $\alpha_k$ | round $k$의 feedback(글)과 그 계수 |
| $h_k(s, a)$ | weak learner. $f_k$를 넣은 LLM이 feedback 없는 LLM과 다르게 고르는 정도 |
| $F_k(s, a)$ | round $k$까지 더한 모형이 action $a$에 주는 점수 |
| $\pi_k$ | ensemble. $F_k$를 확률로 바꾼 것. $\pi_0 = \pi_\theta$ |
| $\ell_t$, $L$ | step $t$의 loss, 전체 loss |
| $g_t(a)$ | loss를 점수로 미분한 것 (gradient) |
| $L^{(k)}$ | round $k$의 채점용 loss. $\mathcal B_k$의 step이 하나도 없는 demonstration에서 잰 loss |
| $\mathbb E_\alpha$, $\mathrm{Var}_\alpha$ | 점수가 $F_{k-1} + \alpha h_k$인 모형에서 action을 뽑을 때의 평균과 분산. $\alpha = 0$이면 $\pi_{k-1}$로 잰 것이다 |

아래 첨자 $k$는 round 번호이다. 처음 모형이 $F_0$이고, round $k$가 끝나면 $F_k$이다. $\alpha_k = 0$이면 $F_k = F_{k-1}$이다.

---

## 2. Preliminaries

### 2.1 설정

파라미터 $\theta$를 고정한 LLM $\pi_\theta$가 처음 보는 환경에서 task를 푼다. state $s$는 지금까지의 상호작용 기록이고, agent는 $s$를 보고 action $a$를 낸다.

- $\theta$를 갱신할 수 없다.
- evaluation 중에는 reward나 성공 신호가 주어지지 않는다.
- evaluation 전에, 같은 환경의 다른 task에 대한 expert demonstration $N$개가 주어진다. $N \in \lbrace 1, 3, 5, 10 \rbrace$을 본다.
- test task는 한 번씩만 푼다.

### 2.2 Gradient boosting

gradient boosting은 처음 모형 $F_0$에 단순한 함수(weak learner) $h_k$를 하나씩 더해 좋은 모형을 만든다. 분류에서는 모형이 class마다 점수를 주고, 점수를 확률로 바꾸고, 정답 class에 준 확률의 음의 로그를 loss로 쓴다. round $k$는 네 단계이다.

| 단계 | 하는 일 |
|---|---|
| ① gradient | loss를 점수로 미분한다. 지금 모형 $F_{k-1}$이 어디서 어느 쪽으로 틀렸는지 알려 준다 |
| ② weak learner | gradient와 같은 방향인 함수 $h_k$를 구한다. 보통은 학습으로 얻는다 |
| ③ line search | loss가 가장 줄어드는 계수 $\alpha_k$를 정한다 |
| ④ 갱신 | $F_k = F_{k-1} + \alpha_k h_k$ |

파라미터 학습이 필요한 것은 ②뿐이고, ①과 ③은 정답이 있어야 계산된다. 그래서 풀 것은 두 가지이다. 학습 없이 함수를 얻는 방법(3.1절)과 정답(3.3절).

---

## 3. Method

3.1~3.3절에서 모형, 정답, loss를 정한다. 3.4~3.7절이 한 round의 네 단계이다. 3.8~3.10절은 evaluation, $N = 1$인 경우, 전체 절차이다.

### 3.1 Self-teacher와 weak learner

**어떻게.** feedback $f_k$는 demonstration을 보고 쓴 글이다(형식은 3.5절). 같은 LLM에 $f_k$를 넣은 것이 self-teacher이고, weak learner는 self-teacher가 feedback 없는 LLM과 다르게 고르는 정도이다.

$$
h_k(s, a) := \log \pi_\theta(a \mid s, f_k) - \log \pi_\theta(a \mid s)
$$

- **기준은 $\pi_\theta$이다.** self-teacher의 prompt에는 $f_k$ 하나만 넣고, 이미 채택된 feedback은 넣지 않는다. 그래서 $h_k$는 "$f_k$ 하나가 feedback 없는 LLM을 바꾸는 정도"이다. 앞의 feedback과의 관계는 gradient의 $\pi_{k-1}$이 맡는다.
- **계산은 forward 두 번이다.** $f_k$를 넣고 한 번, 빼고 한 번. 뺀 쪽은 모든 round가 공유하므로 처음에 한 번 저장해 둔다.

**왜 self-teacher의 확률을 그대로 더하지 않는가.** 그 확률 안에는 $\pi_\theta$가 이미 들어 있다. 그대로 더하면 $\pi_\theta$가 아는 것이 feedback 수만큼 겹쳐 더해진다. feedback이 만든 변화만 떼어 낸 것이 $h_k$이다. *(부록 D)*

**이득.**

- 학습이 없다. 어떤 state에서도 값이 나오는 함수 하나를 forward만으로 얻는다.
- $f_k$와 무관한 state에서는 두 확률이 거의 같아 $h_k \approx 0$이다. 어느 state에 어느 feedback을 쓸지 따로 고를 필요가 없다.

### 3.2 Ensemble

**어떻게.** feedback 없는 LLM에서 출발해 weak learner를 하나씩 더한다.

$$
F_0 := \log \pi_\theta, \qquad F_k := F_{k-1} + \alpha_k\, h_k, \qquad \pi_k(a \mid s) := \frac{\exp F_k(s, a)}{\sum_{a'} \exp F_k(s, a')}
$$

$a'$는 그 state에서 고를 수 있는 action이다.

**왜.** gradient boosting의 모형과 같은 꼴이다. class가 action이고 처음 모형이 $\log \pi_\theta$이다.

**이득.** $\alpha_k = 1$은 $f_k$를 prompt에 넣은 것과 같은 세기이다($F_0 + h_k = \log \pi_\theta(\cdot \mid \cdot, f_k)$). $\alpha_k = 0$은 넣지 않은 것이다. 계수의 눈금이 정해진다.

모형의 꼴은 정해졌지만 $f_k$와 $\alpha_k$를 무엇으로 정할지가 남았다. 그러려면 정답이 필요하다.

### 3.3 정답, loss, prompt 규칙

**어떻게.** 정답은 expert의 action이다.

$$
\ell_t(F) := -F(s_t, a_t) + \log \sum_{a} \exp F(s_t, a), \qquad L(F) := \sum_{t \in \mathcal D} \ell_t(F)
$$

$\ell_t(F_k) = -\log \pi_k(a_t \mid s_t)$이다. expert의 action은 환경의 명령어 형식 그대로이므로, "같은 action인가"는 문자열이 같은가로 정해진다.

$N \ge 2$에서는 demonstration을 prompt에도 넣되(few-shot), 정답을 재는 demonstration만 뺀다(leave-one-out).

| 언제 | prompt에 넣는 demonstration |
|---|---|
| boosting 중, $d_n$에 속한 step에서 | $\mathcal D$에서 $d_n$을 뺀 나머지 |
| evaluation | $\mathcal D$ 전부 |

식에는 이것을 따로 적지 않는다. $d_n$에 속한 step $t$에서 $\pi_\theta(a \mid s_t)$와 $\pi_\theta(a \mid s_t, f_k)$는 둘 다 prompt에 $d_n$을 뺀 나머지 demonstration이 들어 있는 것을 뜻한다.

**왜 expert action인가.** 정답은 LLM 밖에서 와야 한다. 실행한 action을 정답으로 두면 지난 행동을 따라 하게 만드는 feedback이 통과하고, self-teacher의 선택을 정답으로 두면 계수가 항상 1이 된다. expert의 action은 "그 state에서 무엇을 했어야 하는가"를 직접 알려 준다.

**왜 leave-one-out인가.** 정답을 재는 demonstration이 prompt에 있으면 답을 보고 푸는 것이 된다. 나머지는 넣지 않을 이유가 없다.

**이득.** 처음 모형이 few-shot LLM이다. 채택되는 feedback이 없으면 few-shot 그대로이므로, 질문이 "few-shot 위에 boosting이 더할 것이 있는가"로 정해진다.

이제 round $k$의 네 단계이다. 지금 모형은 $F_{k-1}$이다.

### 3.4 ① Gradient: 어디가 틀렸는가

**어떻게.** 모든 demonstration의 모든 step에서 loss $\ell_t$를 점수로 미분한다. *(부록 A)*

$$
g_t(a) = \mathbb I[a = a_t] - \pi_{k-1}(a \mid s_t), \qquad t \in \mathcal D
$$

"expert의 선택 − 모형의 선택"이다. expert action의 값 $g_t(a_t) = 1 - \pi_{k-1}(a_t \mid s_t)$는 0과 1 사이이고, 클수록 그 step에서 크게 틀리고 있다는 뜻이다.

**왜 이것을 보는가.** 어떤 함수 $h$든 조금 더하면 loss는 다음과 같이 변한다. *(부록 A)*

$$
L(F_{k-1} + \alpha h) = L(F_{k-1}) - \alpha \sum_{t \in \mathcal D} \sum_a g_t(a)\, h(s_t, a) + O(\alpha^2)
$$

가운데 합(gradient와 $h$의 내적)이 양수인 $h$를 조금 더하면 loss가 줄어든다. round가 할 일은 그런 $h_k$를 만들고(②), 얼마나 더할지 정하는 것(③)이다.

**왜 모든 step에서 계산하는가.** 위 식의 합이 모든 step에 대한 것이기 때문이다. 일부 demonstration에서만 계산하면 다른 demonstration에 있는 더 큰 항을 보지 못한다.

**왜 step 단위인가.** 미분의 대상인 점수 $F$가 (state, action)마다 값을 갖는 함수이기 때문이다. demonstration 하나의 loss $\sum_{t \in d_n} \ell_t$를 미분해도, 나오는 것은 그 demonstration의 step별 $g_t$를 나란히 놓은 것이다. trajectory 단위의 gradient가 따로 있지 않다.

**왜 backprop이 필요 없는가.** 미분하는 변수가 $\theta$가 아니라 점수이고, 식에 들어가는 것은 forward로 얻은 확률뿐이다.

**이득.** $g$를 매 round $F_{k-1}$로 다시 계산하므로, 앞의 feedback이 이미 고친 step은 $g_t \approx 0$이 되고 아직 틀리는 step만 큰 값으로 남는다. "$k$번째가 못 푼 것을 $k+1$번째가 푼다"가 여기서 나온다.

### 3.5 ② Weak learner: 읽히고 쓰게 하기

gradient는 demonstration의 step에서만 정의된다. test task의 새 state에서도 쓰려면 어디서나 계산되는 함수로 옮겨야 한다. 보통의 gradient boosting은 함수를 gradient에 숫자로 맞춰서 얻는다. 여기서는 파라미터를 학습할 수 없으므로, gradient가 큰 step을 LLM에 읽히고 feedback을 쓰게 해서 얻는다.

**어떻게.** 네 가지를 차례로 한다.

**(1) 읽힐 step을 고른다.** 후보 step 가운데 $g_t(a_t)$가 큰 순서로 $B$개를 고른다. 이 묶음이 $\mathcal B_k$이다.

$$
\mathcal B_k = \underset{(s_t, a_t)\, \in\, \mathcal D \setminus \bigcup_{j<k:\, \alpha_j = 0} \mathcal B_j}{\mathrm{top}_B}\; g_t(a_t)
$$

- 후보 step은 모든 demonstration의 모든 step에서, $\alpha_j = 0$으로 끝난 앞 round의 $\mathcal B_j$에 든 step을 뺀 것이다.
- $N \ge 2$에서는 $B < N$으로 둔다. 읽히는 demonstration이 많아야 $B$개이므로, 3.6절의 채점에 쓸 demonstration이 $N - B$개 이상 남는다.

**(2) LLM에 보여 준다.** $\mathcal B_k$의 step마다 세 가지를 준다.

- state $s_t$
- expert action $a_t$
- 모형이 가장 높은 확률을 준 오답 $\arg\min_a g_t(a)$. 오답에서는 $g_t(a) = -\pi_{k-1}(a \mid s_t)$이므로, 확률이 가장 큰 오답에서 $g_t$가 가장 작다

**(3) feedback 하나를 쓰게 한다.**

$$
f_k \sim \pi_\theta(\cdot \mid \mathcal B_k)
$$

형식은 세 부분이다.

```
상황: <관찰로 확인할 수 있는 조건>
행동: <할 action의 종류>, <하지 않을 action의 종류>
근거: <demonstration에서 관찰된 환경의 반응 한 줄>
```

- 교훈은 하나만 적는다. $\mathcal B_k$의 step들이 서로 다른 실수이면, 가장 여러 step에 공통인 것 하나를 고른다.
- 그 task에만 있는 값(물건의 번호나 위치)은 적지 않는다. 환경 전체에 공통인 사실은 적어도 된다.

**(4) weak learner를 만든다.** 3.1절의 식으로 $h_k$를 계산한다.

- 계산하는 곳은 채점용 demonstration(3.6절)의 모든 step이다. 그 state에서 고를 수 있는 모든 action에 대해 계산한다. line search의 평균에 모든 action의 값이 필요하기 때문이다.
- $\alpha_k > 0$으로 채택되면, 읽은 demonstration의 step에서도 계산한다. 다음 round의 gradient에 필요하다.
- prompt 규칙(3.3절)을 따른다.

**왜 $g_t(a_t)$가 큰 step인가.** step $t$가 내적에 보태는 양은 다음과 같다. *(부록 B)*

$$
\sum_a g_t(a)\, h(s_t, a) = \sum_{a \ne a_t} \pi_{k-1}(a \mid s_t)\,\big[h(s_t, a_t) - h(s_t, a)\big] \;\le\; g_t(a_t) \cdot \max_{a \ne a_t}\big[h(s_t, a_t) - h(s_t, a)\big]
$$

$g_t(a_t)$가 0에 가까운 step에서는 어떤 feedback도 보탤 것이 거의 없다. 보탤 수 있는 양의 상한이 큰 곳을 읽히는 것이다.

**왜 전체에서 고르는가.** $g_t(a_t)$의 합이 가장 큰 $B$개는 전체에서 고른 것이다. 한 demonstration 안에서만 고르면 그보다 작거나 같다. 여러 demonstration의 step이 함께 보이면 여러 task에 공통인 실수를 찾기도 쉽다.

**왜 $\alpha_j = 0$인 round의 step만 빼는가.**

- $\alpha_j = 0$이면 모형이 그대로라 같은 step이 또 뽑힌다. 그 demonstration에만 해당하는 실수는 채점을 통과할 수 없어서, 빼지 않으면 매 round를 차지한다.
- 채택된 round의 step은 빼지 않는다. 고쳐진 step은 gradient가 작아져 저절로 빠지고, feedback이 다루지 못한 step은 다음 round에 다시 뽑힌다.

**왜 오답을 함께 보여 주는가.** 위 식의 가운데 합에서 확률이 큰 오답일수록 가중치가 크다. 그 오답보다 expert action을 더 올리는 feedback이어야 기여가 크므로, 어느 action이 그 오답인지 알려 준다. 저장된 확률만 쓰므로 forward가 늘지 않는다.

**왜 이 형식인가.** feedback은 모든 step의 prompt에 들어간다. 그래서 좋은 feedback의 조건이 위 식에서 나온다.

| 조건 | 이유 | 형식에서 맡는 부분 |
|---|---|---|
| 다른 task에도 맞는 내용 | 계수는 읽지 않은 demonstration에서 정해진다. 그 task에만 있는 사실은 거기서 아무 일도 하지 못한다 | 고유값을 적지 않는다 |
| 언제 적용되는지가 글 안에 있다 | 조건 없이 "X를 해라"라고 쓰면 X가 틀린 step에서도 X의 점수가 올라 기여가 음수가 된다 | 상황 |
| 모형의 실제 오답을 겨냥한다 | 확률이 큰 오답보다 expert action을 올려야 기여가 크다 | 행동의 "하지 않을 것" |
| 교훈 하나, 짧게 | feedback 하나에 계수도 하나라, 좋은 교훈과 나쁜 교훈이 섞이면 나쁜 쪽만 끌 수 없다. 모형이 이미 맞히는 step에서는 점수가 흔들리면 손해만 난다 | 교훈은 하나만 |

"근거"는 예전의 observation information이 들어가는 자리이다. policy가 규칙을 맞는 상황에만 적용하도록 돕는다.

**왜 판단이 들어간 글을 써도 되는가.** 무엇이 맞는지는 expert action이 주고, 모형이 무엇을 잘못 고르는지는 $\pi_{k-1}$이 준다. LLM은 그 차이를 일반화해 글로 옮길 뿐이다. 옮긴 글이 틀렸거나 그 demonstration에만 맞으면 3.6절에서 $\alpha_k = 0$이 된다. LLM의 판단이 최종 판단으로 쓰이는 곳이 없다.

**왜 후보를 하나만 받는가.** weak learner에 필요한 조건은 내적이 양수라는 것 하나이고, 3.6절의 line search가 그것을 함께 확인한다. 후보를 여러 개 만들어 내적으로 거르는 단계를 따로 두면 forward가 후보 수만큼 든다. ver2 실험에서는 이 단계가 느렸고 후보 대부분이 버려졌다.

**이득.**

- LLM은 feedback을 쓰기만 한다. 쓸 만한지는 프롬프트가 아니라 expert action이 판정한다. 형식이 바꾸는 것은 채택되는 비율이고, 방법의 옳고 그름이 아니다.
- round마다 feedback 생성이 한 번이고, 버릴 후보를 만들지 않는다.

*예: "상황: 데워야 할 물건을 이미 들고 있다. 행동: 전자레인지로 가서 문부터 연다, 다른 곳을 더 찾지 않는다. 근거: 문이 열려 있어야 물건을 넣을 수 있다."*

### 3.6 ③ Line search: 얼마나 더할 것인가

②는 내적이 양수임을 보장하지 않는다. LLM이 쓴 feedback은 제안일 뿐이다. 받아들일지와 얼마나 더할지를 여기서 정한다.

**어떻게.** $\mathcal B_k$의 step이 하나도 없는 demonstration을 채점용 demonstration이라 한다. 거기서 잰 loss가 가장 작아지는 계수를 고른다.

$$
L^{(k)}(F) := \sum_{n:\, d_n \cap \mathcal B_k = \emptyset}\; \sum_{t \in d_n} \ell_t(F), \qquad \alpha_k := \underset{0 \le \alpha \le 1}{\arg\min}\; L^{(k)}(F_{k-1} + \alpha h_k)
$$

계산은 미분의 부호로 한다. *(부록 C)*

$$
\frac{\partial L^{(k)}}{\partial \alpha} = -\sum_{n:\, d_n \cap \mathcal B_k = \emptyset}\; \sum_{t \in d_n} \Big[h_k(s_t, a_t) - \mathbb E_\alpha\big[h_k(s_t, a)\big]\Big]
$$

대괄호 안은 "$f_k$가 expert action을 올리는 정도 − 지금 모형이 고를 action들을 올리는 정도의 평균"이다. $\alpha = 0$에서 이 미분은 채점용 demonstration에서의 내적에 $-1$을 곱한 값이다.

1. $\alpha = 0$에서 미분이 0 이상이면 $\alpha_k = 0$이다.
2. $\alpha = 1$에서 미분이 0 이하이면 $\alpha_k = 1$이다.
3. 둘 다 아니면 $[0, 1]$을 반씩 좁혀 미분이 0이 되는 곳을 찾는다. 20번 반복하면 구간 길이가 $10^{-6}$보다 작아진다.

loss가 $\alpha$에 대해 볼록이라 *(부록 C)* 미분이 0이 되는 곳은 많아야 하나이고, 위 절차가 그곳을 찾는다.

**왜 읽은 demonstration을 빼는가.** $f_k$는 $\mathcal B_k$를 보고 쓴 글이라, 읽은 demonstration의 state와 expert action을 알고 있다. 거기서는 본 내용을 옮겨 적기만 해도 loss가 줄고, 그 감소는 새 task에서의 감소를 뜻하지 않는다. 반대로 $f_k$는 읽지 않은 demonstration의 state도 expert action도 보지 못했다. 거기서의 감소는 본 적 없는 task에도 통한다는 증거이다. test가 새 task이므로 남겨야 할 것은 이쪽뿐이다.

**왜 단위가 demonstration인가.** 같은 demonstration의 step은 목표, 물건 위치, 앞부분 기록을 공유한다. 한 step을 본 feedback은 같은 demonstration의 다른 step의 답도 일부 알게 된다. 그래서 읽힌 step만이 아니라 그 demonstration을 통째로 뺀다.

**왜 $0 \le \alpha \le 1$인가.** 0은 "받아들이지 않음"을 허용한다. 1은 prompt에 넣은 것과 같은 세기이고, 그보다 세게 더하지 않는다.

**왜 닫힌 식으로 구하지 않는가.** 이 최솟값에는 닫힌 식이 없다. 2차 근사로 얻는 식 $\alpha_k \approx$ (내적) / (분산의 합)은 있지만 *(부록 F)*, feedback이 일부 step에서 점수를 크게, 틀린 쪽으로 바꾸면 이 식은 실제 최솟값을 한참 지나친다. 그 값을 쓰면 loss가 오히려 늘 수 있다. 위의 계산은 저장된 확률만 쓰므로 정확한 값을 구하는 데 드는 비용이 없다. 그래서 $\alpha_k$는 정확한 최솟값으로 정의하고, 근사식은 설명에만 쓴다.

**$\alpha_k = 0$의 뜻.** $f_k$를 조금만 섞어도 읽지 않은 demonstration에서 loss가 늘어난다는 뜻이다. 채점용 demonstration에서의 내적이 0 이하인 것과 같다. *(부록 C)* 이 feedback은 버린다.

**이득.**

- 저장해 둔 확률만으로 계산한다. LLM을 다시 부르지 않는다.
- 받아들일지(내적의 부호)와 얼마나 더할지(계수)가 한 번에 정해진다.

### 3.7 ④ 갱신과 멈춤

$$
F_k = F_{k-1} + \alpha_k\, h_k
$$

- $\alpha_k > 0$이면 $f_k$를 채택한다. 읽은 demonstration의 step에서도 $h_k$를 계산해 저장한다.
- $\alpha_k = 0$이면 아무것도 더하지 않고, $\mathcal B_k$의 step을 다음 round의 후보에서 뺀다(3.5절).
- ①로 돌아간다. $k = K$이거나 고를 step이 남지 않으면 멈춘다.

한 round에서 정하는 것은 새 계수 하나이고, 앞의 계수는 그대로 둔다. 선택 단계로, round 끝에 기존 계수 $\alpha_j$를 하나씩 다시 line search할 수 있다. 이때 $\alpha_j$는 round $j$의 채점용 demonstration($L^{(j)}$)에서만 다시 맞춘다. 계산은 저장한 확률만 쓴다. 기본값은 끔이다.

### 3.8 Evaluation

prompt에 $\mathcal D$ 전부를 넣고, 마지막 ensemble로 action을 고른다.

$$
\pi_K(a \mid s) \propto \pi_\theta(a \mid s)\,\exp\Big(\sum_{k=1}^{K} \alpha_k\, h_k(s, a)\Big)
$$

$\alpha_k = 0$인 항은 계산하지 않는다. step마다 forward는 (채택된 feedback 수 + 1)번이다.

boosting 때의 처음 모형은 "$N-1$개를 본 LLM"이고 evaluation 때는 "$N$개를 본 LLM"이라, 계수를 맞춘 조건과 쓰는 조건이 거의 같다.

### 3.9 $N = 1$

뺄 것을 빼면 prompt에 남는 demonstration이 없다. 그래서 prompt에 demonstration 없이 boosting만 한다. 다른 demonstration이 없으므로 채점도 같은 trajectory 안에서, LLM에 보여 준 step을 뺀 나머지($t \notin \mathcal B_k$)로 한다. evaluation은 두 가지를 돌린다.

| | evaluation의 prompt | 성격 |
|---|---|---|
| (가) | demonstration 없음 | 계수를 맞춘 조건과 같다. 1-shot baseline보다 낮을 수 있다 |
| (나) | demonstration 있음 | 조건이 다르다. 1-shot 근처에서 출발한다 |

(나)는 "demonstration 없이 맞춘 계수를 그대로 옮겨 썼다"고 적어야 하고, 계수가 그 조건에서 최적이라고는 주장할 수 없다. 채점이 같은 trajectory 안에서 이뤄지므로 3.6절의 보호도 약하다. 주장은 $N \ge 2$의 결과로 세운다.

### 3.10 전체 절차

**Input:** $\pi_\theta,\;\; \mathcal D = \lbrace d_n \rbrace_{n=1}^{N},\;\; K,\; B$

**Output:** $F_K$

1. $F_0 \leftarrow \log \pi_\theta$
2. **for** $k = 1, \dots, K$:
3. $\quad g_t(a) \leftarrow \mathbb I[a = a_t] - \pi_{k-1}(a \mid s_t), \quad t \in \mathcal D$
4. $\quad \mathcal B_k \leftarrow \underset{(s_t, a_t)\, \in\, \mathcal D \setminus \bigcup_{j<k:\, \alpha_j = 0} \mathcal B_j}{\mathrm{top}_B}\; g_t(a_t)$
5. $\quad f_k \sim \pi_\theta(\cdot \mid \mathcal B_k)$
6. $\quad h_k \leftarrow \log \pi_\theta(\cdot \mid \cdot, f_k) - \log \pi_\theta$
7. $\quad \alpha_k \leftarrow \underset{0 \le \alpha \le 1}{\arg\min}\; \sum_{n:\, d_n \cap \mathcal B_k = \emptyset}\; \sum_{t \in d_n} \ell_t(F_{k-1} + \alpha h_k)$
8. $\quad F_k \leftarrow F_{k-1} + \alpha_k h_k$
9. **return** $F_K$

**구현 순서로 풀어 쓰면.**

1. 모든 demonstration의 모든 step에서 $\pi_\theta$의 action 확률을 계산해 저장한다(prompt 규칙을 따른다).
2. round를 최대 $K$번 반복한다.
   1. 저장된 값으로 각 step의 $g_t$를 계산한다(①, 3.4절).
   2. $\mathcal B_k$를 고르고, LLM에 보여 주고, feedback $f_k$를 받는다(②, 3.5절).
   3. 채점용 demonstration의 step에서 $f_k$를 넣은 action 확률을 계산해 저장하고 $h_k$를 만든다(②, 3.5절).
   4. line search로 $\alpha_k$를 정한다(③, 3.6절).
   5. $\alpha_k > 0$이면 읽은 demonstration의 step에서도 $h_k$를 계산해 저장하고 $F_k$를 만든다. $\alpha_k = 0$이면 $\mathcal B_k$의 step을 후보에서 뺀다(④, 3.7절).
3. prompt에 $\mathcal D$ 전부를 넣고, 마지막 ensemble로 test task를 한 번씩 푼다(3.8절).

**비용.**

- 처음: 전체 step 수만큼 forward. prompt가 demonstration마다 달라서 $N$가지 prompt로 따로 계산한다.
- round마다: feedback 생성 한 번, 채점용 step 수만큼 forward. 채택되면 읽은 demonstration의 step 수만큼 더 든다.
- `spec_ver1.md`는 round마다 (후보 수 × 채점 step 수)번이었다. 후보가 하나라 그만큼 줄어든다.
- evaluation: step마다 (채택된 feedback 수 + 1)번.

---

## 4. Gradient boosting과의 대응

| gradient boosting | 여기서 |
|---|---|
| 데이터 (입력, 정답) | demonstration의 step: 입력 $s_t$, 정답 $a_t$ |
| class | action |
| 처음 모형 $F_0$ | few-shot LLM의 $\log \pi_\theta$ |
| weak learner $h_k$ | $f_k$를 넣은 LLM이 만든 차이 $\log \pi_\theta(\cdot \mid \cdot, f_k) - \log \pi_\theta$ |
| ① gradient | 모든 step에서, expert의 선택 − 모형의 선택 |
| ② $h_k$를 gradient에 맞춰 학습 | gradient가 가장 큰 step을 보여 주고 feedback을 쓰게 한다 |
| ③ line search | $\partial L^{(k)} / \partial \alpha = 0$, 읽지 않은 demonstration에서 |
| ④ $F_k = F_{k-1} + \alpha_k h_k$ | 같다 |
| 완성된 모형의 사용 | 그 모형으로 test task의 action을 고른다 |

보통의 gradient boosting과 다른 곳은 둘이다. ②에서 weak learner를 숫자로 맞추지 못하므로 gradient가 큰 곳을 읽혀서 만들고, ③에서 line search를 전체 데이터가 아니라 weak learner가 읽지 않은 demonstration에서 한다. 앞의 이유는 3.5절에, 뒤의 이유는 3.6절에 있다.

---

## 5. 보장과 한계

**보장되는 것.** 셋 다 $\alpha_k$가 line search의 정확한 최솟값이라는 데서 나온다.

- **채점용 loss는 늘지 않는다.** 매 round $L^{(k)}(F_k) \le L^{(k)}(F_{k-1})$이다. *(부록 C)*
- **채택은 내적의 부호와 같다.** $\alpha_k > 0$인 것은 채점용 demonstration에서의 내적이 양수일 때뿐이다. *(부록 C)*
- **모든 계수는 그 feedback이 읽지 않은 demonstration에서 정해진다.** $f_k$가 본 state와 expert action은 $\mathcal B_k$의 것뿐이다.

**성질.**

- **soft voting과 다르다.** 다음 feedback을 지금 ensemble이 expert와 다르게 고르는 step에서 만든다. 앞의 feedback이 이미 고친 step은 gradient가 작아 다시 뽑히지 않는다. 계수도 loss로 정해진다.
- **기존 방식을 특수한 경우로 포함한다.** 모든 $\alpha_k = 1$이면 log-ratio를 그대로 누적하는 Method 1이다. feedback들이 서로 독립인 정보이면 이것은 feedback을 전부 prompt에 넣은 LLM과 같다. *(부록 E)*

**보장되지 않는 것과 한계.**

- **전체 loss $L$의 단조 감소.** 읽은 demonstration에서의 loss는 재지 않는다. 채점 범위도 round마다 다르다.
- **채점용 demonstration의 치우침.** 채점용은 "큰 gradient가 없던 demonstration", 곧 덜 틀리는 쪽으로 치우친다. $\alpha_k$가 작게 나오는 방향의 치우침이다.
- **$N$이 작을 때.** 채점용 demonstration이 한두 개뿐이면 $\alpha_k$에 noise가 크다.
- **보장의 범위.** 식이 보장하는 것은 demonstration에서 expert의 action을 더 잘 맞힌다는 것까지이다. test task는 다른 task이므로 성공률은 실험으로 확인해야 한다.
- **더할 것이 없을 수 있다.** few-shot LLM이 expert action을 이미 잘 맞히면 채택되는 feedback이 없고, 방법은 few-shot과 같아진다.
- **빈손인 round.** 후보가 하나라, 그 feedback이 통하지 않으면 그 round는 아무것도 더하지 못한다.
- **계수가 전부 1에 붙을 수 있다.** 그 경우 얻은 것은 feedback을 고르는 절차뿐이다.
- **test 비용.** 채택된 feedback 수에 비례한다.

---

## 6. 실험

### 6.1 단계 0: 남는 loss

leave-one-out에서 few-shot LLM($\pi_0$)의 loss가 얼마나 남는지 본다. demonstration별·step별 $\ell_t$와, expert의 action이 1위인 step의 비율을 낸다. 남는 loss가 거의 없으면 boosting이 고칠 곳이 없고 방법은 few-shot과 같아지므로, 여기서 방향을 다시 정한다.

### 6.2 단계 1: 검증용 demonstration에서의 비교

boosting에 쓰지 않은 demonstration을 따로 둔다(분석 전용, $N$에 세지 않는다. ALFWorld는 training split에서 가져온다). 그 step에서 expert action의 평균 log 확률을 비교한다. prompt에는 $\mathcal D$ 전부를 넣는다. $L^{(k)}$는 계수를 고르는 데 쓴 값이라 낙관적이므로, 비교는 이 검증용 demonstration으로 한다.

| | 구성 |
|---|---|
| (i) | few-shot만 ($\pi_0$) |
| (a) | few-shot + 채택된 feedback을 전부 prompt에 넣은 LLM |
| (b) | few-shot + ensemble, 계수 1 고정 |
| (c) | few-shot + ensemble, 이 문서의 방법 |
| (d) | few-shot + ensemble, `spec_ver1.md`의 방법(demonstration 하나를 고르고 후보 여러 개를 거른다) |

- (c)가 (i)보다 높아야 boosting이 few-shot 위에 무언가를 더한 것이다.
- (c)가 (a)보다 높아야 ensemble을 쓸 이유가 있다.
- (c)와 (b)의 차이가 계수의 기여이다.
- (c)와 (d)는 같은 LLM forward 예산에서 비교한다. 이번 수정의 기여이다.

$N$을 바꿔도 (c)가 (a)를 넘지 못하면 이 방향은 접는다.

### 6.3 단계 2: task 성공률

단계 1을 통과하면 한다. test task를 한 번씩 풀고 성공률을 잰다.

- **방법.** (i), (a), (b), (c), (d)
- **$N$.** 1, 3, 5, 10. $N = 1$은 3.9절의 (가), (나)
- **baseline에 주는 것.** 모든 방법에 같은 demonstration을 준다. 결과 표에 각 방법이 받는 것을 적는다.

### 6.4 Ablation

- **feedback의 형식.** 같은 $\mathcal B_k$에 대해 형식만 바꿔 feedback을 쓰게 하고, 채점용 loss의 감소량과 $\alpha_k$를 비교한다. task를 돌리지 않아도 된다.

  | | 형식 |
  |---|---|
  | 관찰만 | 환경의 반응만 적는다 |
  | 규칙 | 상황과 행동 |
  | 규칙 + 근거 | 상황, 행동, 근거 (3.5절의 기본값) |

- **오답을 보여 주지 않는 구성.** LLM에 state와 expert action만 준다.
- **채점 단위를 step으로.** 채점용 loss를 $\sum_{t \notin \mathcal B_k} \ell_t$로 바꾼다. 읽힌 step만 빼고 나머지 step 전부로 채점한다. 그 demonstration에만 맞는 feedback이 얼마나 통과하는지를 본다.
- **prompt에 few-shot을 넣지 않는 구성.** boosting과 evaluation 모두 demonstration 없이 한다. few-shot과 boosting이 겹치는 정보인지 더해지는 정보인지를 본다.
- **$B$.** 1, 3, 5
- **$K$.** 5, 10, 25

### 6.5 남길 로그

- round마다: $\mathcal B_k$의 step과 그 step이 속한 demonstration, feedback 글, 채점용 demonstration에서의 내적, $\alpha_k$, 채점용 loss의 감소량
- round마다: 채점용 step별 loss 변화. 좋은 feedback은 몇 step에서 크게 줄고 나머지는 그대로이다. 나쁜 feedback은 많은 step에서 조금씩 는다
- round마다: 읽은 demonstration에서의 loss 변화(진단용), 전체 평균 loss, demonstration별 평균 loss
- 끝난 뒤: 채택된 feedback 수, $\alpha_k = 0$인 round의 비율, 계수의 분포(1에 붙은 비율, 0과 1 사이인 비율), 한 번이라도 읽힌 demonstration의 수
- evaluation: step마다 few-shot만 썼을 때의 선택과 ensemble의 선택이 달랐는지

### 6.6 구현 순서

prompt에 few-shot을 넣지 않는 구성(6.4절)을 먼저 구현한다. loss가 많이 남아서 boosting이 제대로 도는지(loss가 내려가는지, 계수가 갈리는지)를 확인하기 쉽고, prompt가 한 가지라 가볍다. 거기서 코드가 맞는 것을 본 뒤 leave-one-out으로 넘어간다.

---

## 7. 정해야 할 것

| 항목 | 기본값 | 비고 |
|---|---|---|
| $B$ (보여 줄 step 수) | 3 | `spec_ver1.md`의 $m$과 같은 값. $N \ge 2$에서는 $B < N$이어야 하므로 $N = 3$이면 2 |
| $K$ (round 수의 상한) | 10 | `spec_ver1.md`(round 5번, 후보 5개)와 forward 예산을 대략 맞추면 25 |
| line search의 반복 횟수 | 20 | 구간 길이가 $10^{-6}$보다 작아진다 |
| 채점 단위 | demonstration | step 단위는 6.4절의 ablation |
| 오답 action을 함께 보여 주기 | 켬 | 6.4절의 ablation |
| 이미 채택된 feedback을 LLM에 보여 주기 | 끔 | 켜면 같은 교훈을 다시 쓰는 round가 줄 수 있다. 대신 "읽지 않은 demonstration에서 계수를 정한다"가 느슨해진다. 채택된 feedback은 다른 demonstration을 읽고 쓴 글이기 때문이다 |
| feedback의 형식 | 상황, 행동, 근거 | 6.4절의 비교로 확정한다. prompt 문구는 구현에서 정한다 |
| 기존 계수를 다시 맞추는 단계 | 끔 | 3.7절 |
| $N$을 세는 단위 | task type마다 $N$개 | ALFWorld에서 ReAct가 쓰는 단위. 환경 전체로 $N$개로 할지 확인 필요 |
| WebArena의 demonstration 출처 | 미정 | training split이 없으면 따로 구해야 한다 |
| demonstration이 context에 다 안 들어갈 때 | prompt에는 일부만, 나머지는 boosting에만 | WebArena에서 해당할 수 있다 |
| LLM에 보여 주는 state의 범위 | policy가 받는 것과 같은 형식 | state가 긴 환경에서 줄일지 |
| JitRL과의 비교 조건 | 미정 | 받는 것이 다르다. 같은 demonstration을 주는 구성이 가능한지 확인 |
| thought를 쓰는 agent의 action 확률 | 지금 코드의 방식 | demonstration의 step에서 thought를 어떻게 둘지 확인 |
| Setting 2 | 다루지 않음 | 성공 신호만 있으면 실패한 rollout의 gradient가 0이 된다. 따로 정리해야 한다 |

---

## 8. 선행 연구와의 관계

| 이 문서의 부분 | 근거가 되는 연구 |
|---|---|
| gradient의 식, 매 round 모든 step에서 계산 (3.4절) | [Natarajan 2011](https://doi.org/10.5591/978-1-57735-516-8/IJCAI11-239). imitation learning에 같은 식의 gradient boosting을 쓴다. weak learner는 작은 relational regression tree이다 |
| weak learner의 조건은 내적이 양수라는 것 (3.5, 3.6절) | [Mason 1999](https://papers.nips.cc/paper/1766-boosting-algorithms-as-gradient-descent). 내적이 양수가 아니면 더하지 않는다 |
| line search에 닫힌 식이 없고 Newton 한 step으로 근사 (부록 F) | [Friedman 2001](https://doi.org/10.1214/aos/1013203451) |
| 근사의 오차를 묶는 성질 (부록 F) | [Bach 2010](https://doi.org/10.1214/09-EJS521). 3차 미분이 2차 미분의 상수배로 묶이는 loss의 분석 |
| weak learner를 만든 데이터와 채점하는 데이터를 나눔 (3.6절) | [Prokhorenkova 2017](https://doi.org/10.48550/arXiv.1706.09516). 한 예시의 residual을 그 예시 없이 만든 모형으로 계산한다. imitation learning에서는 [Ross 2011](https://doi.org/10.48550/arXiv.1011.0686). validation에서 가장 좋은 policy를 고른다 |
| self-teacher 방향이 늘 개선은 아니므로 계수를 expert 데이터로 정함 (3.6절) | [Agrawal 2026](https://doi.org/10.48550/arXiv.2606.05152), preprint. teacher가 더 좋아도 log-ratio 방향의 갱신이 성능을 내릴 수 있다는 반례 |
| 적은 trajectory에서의 overfit (3.6절) | [Yu 2016](https://doi.org/10.65109/hkor3178) |
| LLM이 쓴 글을 weak learner로 쓴 boosting. 가장 가까운 선행 연구 | [Manikandan 2023](https://doi.org/10.48550/arXiv.2306.14101), preprint. tabular 분류, AdaBoost, 후보를 validation error로 고른다 |
| 조건을 붙인 feedback (3.5절) | [Fu 2024](https://doi.org/10.48550/arXiv.2403.08978) (전문은 읽지 않음). 적용되는 상황을 밝히는 guideline. test 때 상황에 맞는 것을 골라 넣는 단계가 따로 있다는 점이 다르다. insight를 모아 prompt에 넣는 쪽은 [Zhao 2023](https://doi.org/10.48550/arXiv.2308.10144) (전문은 읽지 않음) |
| 오답을 보여 주고 결함을 글로 받기 (3.5절) | [Pryzant 2023](https://doi.org/10.18653/v1/2023.emnlp-main.494) |

Coverage: 이 절의 논문은 원문 자체가 아니라, 원문 전체를 도구가 자동으로 요약해 준 내용으로 읽었다. 논문에 인용하기 전에 정확한 식과 숫자를 원문에서 확인해야 한다.

---

## 부록

### A. Gradient와 1차 전개 (3.4절)

1. $\ell_t(F) = -F(s_t, a_t) + \log \sum_{a'} \exp F(s_t, a')$이다. $F(s_t, a)$로 미분하면 첫 항에서 $-\mathbb I[a = a_t]$가, 둘째 항에서 그 점수의 softmax 확률이 나온다. $F = F_{k-1}$에서 부호를 바꾸면 $g_t(a)$이다.
2. 점수가 $F_{k-1} + \alpha h$이면 점수를 $\alpha$로 미분한 값은 $h$이다. chain rule로 $\ell_t(F_{k-1} + \alpha h)$를 $\alpha$로 미분한 값은 $\alpha = 0$에서 $-\sum_a g_t(a)\, h(s_t, a)$이다.
3. $t \in \mathcal D$에 대해 더하면 3.4절의 식이다. $\blacksquare$

### B. Step별 기여와 그 상한 (3.5절)

1. $\sum_a g_t(a)\, h(s_t, a) = h(s_t, a_t) - \sum_a \pi_{k-1}(a \mid s_t)\, h(s_t, a)$이다.
2. $\sum_a \pi_{k-1}(a \mid s_t) = 1$이므로 이것은 $\sum_{a \ne a_t} \pi_{k-1}(a \mid s_t)\,[h(s_t, a_t) - h(s_t, a)]$와 같다.
3. 대괄호를 최댓값으로 바꾸고 $\sum_{a \ne a_t} \pi_{k-1}(a \mid s_t) = 1 - \pi_{k-1}(a_t \mid s_t) = g_t(a_t)$를 쓰면 상한이 나온다. $\blacksquare$

### C. Line search의 성질 (3.6절, 5장)

$\phi(\alpha) := L^{(k)}(F_{k-1} + \alpha h_k)$라 둔다. 이 부록과 부록 F에서 $\sum_t$는 채점용 demonstration의 step에 대한 합이다.

**(1) 미분.** 부록 A의 2번을 $\alpha = 0$이 아닌 곳에서 쓰면 3.6절의 미분식이 나온다. 평균을 내는 모형이 점수 $F_{k-1} + \alpha h_k$의 것으로 바뀔 뿐이다.

**(2) 볼록성.** 한 번 더 미분하면 $h_k(s_t, a_t)$는 사라지고 평균 항의 미분은 분산이 된다. 따라서 $\phi$는 볼록이다.

$$
\phi''(\alpha) = \sum_t \mathrm{Var}_\alpha\big[h_k(s_t, a)\big] \ge 0
$$

**(3) 채택과 내적.** $\phi'(0)$은 채점용 demonstration에서의 내적에 $-1$을 곱한 값이다. 내적이 0 이하이면 $\phi'(0) \ge 0$이고, 볼록이므로 $[0, 1]$에서의 최솟값은 $\alpha = 0$이다. 내적이 양수이면 $\alpha_k > 0$이다.

**(4) 단조성.** $\alpha_k$가 최솟값이므로 $\phi(\alpha_k) \le \phi(0)$, 곧 $L^{(k)}(F_k) \le L^{(k)}(F_{k-1})$이다.

**(5) 여러 계수.** 이미 채택된 $f_j$의 계수 $\alpha_j$에 대해서도 같은 식이 성립한다(3.7절의 선택 단계). loss는 계수 전체에 대해서도 볼록이다. 둘째 미분이 $h_j$들의 공분산 행렬의 합이기 때문이다. $\blacksquare$

### D. Self-teacher의 확률을 그대로 더하지 않는 이유 (3.1절)

| 더하는 것 | $f_k$와 무관한 state에서 일어나는 일 |
|---|---|
| 확률 $\pi_\theta(a \mid s, f_k)$ | 확률의 합이 1이려면 $(1-\alpha_k)$와 $\alpha_k$로 섞어야 한다. 새 feedback을 더할 때마다 앞의 feedback들의 몫이 모두 $(1-\alpha_k)$배로 줄어든다 |
| 로그 확률 $\log \pi_\theta(a \mid s, f_k)$ | $\log \pi_\theta(a \mid s)$와 거의 같은 값이 한 번 더 더해진다. 근거 없이 원래 높던 action이 더 높아진다 |
| 차이 $h_k(s, a)$ | 0이 더해져 아무것도 바뀌지 않는다 |

셋째만 "무관한 feedback은 아무것도 더하지 않는다"를 만족한다. $\blacksquare$

### E. 모든 $\alpha_k = 1$일 때 (5장)

Bayes 정리로 $\pi_\theta(a \mid s, f_1, \dots, f_k) \propto \pi_\theta(a \mid s)\, p(f_1, \dots, f_k \mid s, a)$이다. feedback들이 $(s, a)$가 주어졌을 때 서로 독립이면 뒤 항은 $\prod_j p(f_j \mid s, a)$이고, $p(f_j \mid s, a) \propto \pi_\theta(a \mid s, f_j) / \pi_\theta(a \mid s)$이다. 따라서

$$
\pi_\theta(a \mid s, f_1, \dots, f_k) \propto \pi_\theta(a \mid s) \prod_{j=1}^{k} \frac{\pi_\theta(a \mid s, f_j)}{\pi_\theta(a \mid s)} = \pi_\theta(a \mid s)\exp\Big(\sum_{j=1}^{k} h_j(s, a)\Big)
$$

이고, 이것은 3.8절의 식에서 모든 계수가 1인 경우이다. $\blacksquare$

### F. $\alpha_k$의 근사식과 오차 (3.6절)

구현에서는 쓰지 않는다. $\alpha_k$가 무엇으로 정해지는지를 설명할 때 쓰는 식이다.

부록 C의 $\phi$에 대해 다음과 같이 둔다.

$$
G := \sum_t \sum_a g_t(a)\, h_k(s_t, a), \qquad V := \sum_t \mathrm{Var}_0\big[h_k(s_t, a)\big], \qquad D := \max_t \Big[\max_a h_k(s_t, a) - \min_a h_k(s_t, a)\Big]
$$

$G$는 채점용 demonstration에서의 내적이고, $V$는 $h_k$가 action들의 점수를 얼마나 흔드는지이고, $D$는 한 step 안에서 $h_k$가 action마다 달라지는 폭의 최댓값이다. $G > 0$, $V > 0$인 경우를 본다. 근사값을 $\hat\alpha := G / V$라 쓴다. $0 \le \alpha \le 1$ 제약 없이 구한 $\phi$의 최솟값의 위치를 $\alpha^\star$라 쓴다($\phi$가 끝없이 줄어들면 $\alpha^\star = \infty$). 3.6절의 계수는 $\alpha_k = \min(\alpha^\star, 1)$이다.

**주장.**

1. $\hat\alpha$는 $\phi$를 $\alpha = 0$에서 2차까지 전개한 식 $\phi(0) - G\alpha + \frac12 V \alpha^2$의 정확한 최솟값이다.
2. $\frac{1}{D}\log(1 + D\hat\alpha) \le \alpha^\star$이다. $D\hat\alpha < 1$이면 $\alpha^\star \le -\frac{1}{D}\log(1 - D\hat\alpha)$이고, 따라서 $|\alpha^\star - \hat\alpha| \le \frac{D\hat\alpha^2}{2(1 - D\hat\alpha)}$이다.
3. $\frac{1}{D}\log(1 + D\hat\alpha)$는 $D\hat\alpha$의 크기와 무관하게 $\alpha^\star$를 넘지 않고, 이 값을 계수로 쓰면 loss가 늘지 않는다.

$D\hat\alpha$가 작으면 근사값과 정확한 값은 거의 같다($D\hat\alpha = 0.2$이면 상대 오차 12.5% 이내). 1에 가까워지면 주장 2의 보장이 사라진다.

**근사식이 크게 빗나가는 경우.** 모형이 이미 확신을 갖고 맞히던 step에서 feedback이 반대쪽으로 세게 미는 경우이다. $V$는 $\alpha = 0$에서의 분산인데, 모형이 한 action에 확률을 몰아 준 step에서는 그 분산이 거의 0이라 그 step이 분모에 잡히지 않는다. 하지만 $\alpha$가 커지면 그 step에서 expert action의 확률이 무너지면서 loss가 급히 는다.

*예: action이 둘인 step 두 개. 첫 step에서 모형은 expert action에 0.5를 주고, $h_k$는 expert action을 오답보다 1만큼 올린다. 둘째 step에서 모형은 expert action에 0.999를 주고, $h_k$는 expert action을 오답보다 10만큼 내린다. 이때 $\hat\alpha = 1.40$이고, 1로 잘라서 쓰면 loss가 0.69에서 3.45로 는다. 정확한 최솟값은 $\alpha^\star = 0.37$이고 그때의 loss는 0.56이다. 주장 3의 값은 0.27이고 그때의 loss는 0.58이다.*

**증명.**

**(1)** $\log \sum_a \exp(\cdot)$를 $\alpha$로 미분하면 차례로 평균, 분산, 3차 중심 moment가 나온다. 따라서 $\phi'(0) = -G$, $\phi''(0) = V$이고, $\phi'''(\alpha)$는 $h_k(s_t, a)$의 3차 중심 moment를 step에 대해 더한 것이다. 2차 전개의 최솟값은 $G / V$이다.

**(2)** 한 step 안에서 $h_k$와 그 평균의 차이는 크기가 $D$ 이하이므로, 3차 중심 moment의 크기는 $D \cdot \mathrm{Var}_\alpha[h_k(s_t, a)]$ 이하이다. 더하면 $|\phi'''(\alpha)| \le D\,\phi''(\alpha)$이고, 여기서 $\alpha \ge 0$일 때 $V e^{-D\alpha} \le \phi''(\alpha) \le V e^{D\alpha}$가 나온다.

**(3)** $\phi'(\alpha) = -G + \int_0^\alpha \phi''(u)\,du$에 넣으면 다음과 같다.

$$
-G + \frac{V}{D}\big(1 - e^{-D\alpha}\big) \;\le\; \phi'(\alpha) \;\le\; -G + \frac{V}{D}\big(e^{D\alpha} - 1\big)
$$

오른쪽이 0 이하인 구간은 $\alpha \le \frac1D \log(1 + D\hat\alpha)$이다. 이 구간에서 $\phi$는 줄기만 하므로 $\alpha^\star$는 그 끝점 이상이고, 끝점에서의 loss는 $\phi(0)$ 이하이다. $D\hat\alpha < 1$이면 왼쪽이 $\alpha = -\frac1D \log(1 - D\hat\alpha)$에서 0이 되고, 그 뒤로는 $\phi' \ge 0$이므로 $\alpha^\star$는 그 이하이다.

**(4)** $0 \le x < 1$에서 $x - \frac{x^2}{2} \le \log(1 + x)$이고 $-\log(1 - x) \le x + \frac{x^2}{2(1 - x)}$이다. $x = D\hat\alpha$를 넣으면 주장 2의 마지막 부등식이다. $\blacksquare$

---

## spec_ver1.md와 달라진 것

- **읽히는 step.** loss 평균이 가장 큰 demonstration 하나($d^\ast$) 안에서 고르던 것을, 모든 demonstration의 모든 step에서 고른다. demonstration을 고르는 단계가 없다.
- **채점 범위.** $d^\ast$ 밖의 step이던 것이, $\mathcal B_k$의 step이 하나도 없는 demonstration의 step이 됐다.
- **후보.** 후보 여러 개를 내적 검사로 거르던 것을, 후보 하나로 바꿨다. 검사는 line search가 겸한다.
- **멈춤.** "통과하는 후보가 없으면 멈춘다"가 "$\alpha_k = 0$이면 그 step들을 후보에서 빼고 계속한다"가 됐다.
- **feedback.** 형식이 자유이던 것을 상황, 행동, 근거의 세 부분으로 정했다. LLM에 모형의 오답을 함께 보여 준다.
- **$\alpha_k$의 계산.** 미분이 0이 되는 곳을 찾는 방식은 같다. 근사식과 그 오차를 부록 F에 더했다.
- **표기.** demonstration 수가 $K$에서 $N$으로, round 수가 $T$에서 $K$로, 보여 줄 step 수가 $m$에서 $B$로, 보여 준 step의 묶음이 $A$에서 $\mathcal B_k$로 바뀌었다. $d^\ast$, 후보 $c$, 후보 수, self-teacher의 기호 $q_k$는 없어졌다. $L_{\setminus d^\ast}$는 $L^{(k)}$가 됐다.
- **실험.** 6.2절에 `spec_ver1.md`의 방법과의 비교 (d)를, 6.4절에 feedback 형식·오답 표시·채점 단위의 ablation을 더했다.
- prompt 규칙(3.3절), $N = 1$의 처리(3.9절), 실험의 단계 구성은 그 문서를 따른다.
