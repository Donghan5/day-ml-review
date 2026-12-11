# Daily ML Review #014 — Maximum Likelihood Estimation (MLE)
2026-12-08 · 확률·통계 · 10~15분

## 1. 왜 최대우도추정인가?
Fisher가 1920년대 체계화한 최대우도추정(Maximum Likelihood Estimation)은 관측 데이터를 가장 잘 설명하는 확률모델의 파라미터를 찾는 원리다. Linear Regression의 MSE와 Logistic Regression의 BCE는 서로 무관한 경험적 손실이 아니라 서로 다른 확률분포에서 유도되는 음의 로그우도(Negative Log-Likelihood, NLL)다.

확률은 파라미터를 고정하고 데이터의 발생 가능성을 계산한다. 우도는 데이터를 고정하고 파라미터를 비교한다. 연속형 데이터에서는 확률밀도를 사용하며, 우도는 파라미터에 대한 확률분포가 아니다.

## 2. 수학적 정의와 가정
독립이고 동일한 분포(i.i.d.)에서 얻은 관측값 $D=(x_1,\ldots,x_n)$과 모델 $p_\theta$를 가정하면

$$L(\theta;D)=\prod_{i=1}^n p_\theta(x_i),\qquad \hat\theta=\arg\max_\theta L(\theta;D).$$

로그의 단조성 때문에 다음 목적함수는 동일한 최적점을 갖는다.

$$\hat\theta=\arg\min_\theta -\frac1n\sum_i\log p_\theta(x_i).$$

로그는 곱을 합으로 바꾸어 underflow를 줄이고 미분과 분산 학습을 쉽게 한다. 조건부 모델에서는 $p_\theta(y_i\mid x_i)$를 사용한다. 시계열처럼 독립성이 깨지는 경우에는 조건부 확률의 연쇄법칙으로 결합우도를 구성해야 한다. 식별 가능성(Identifiability), 모델의 적절성, 관측 과정의 편향 여부도 중요하다.

## 3. Bernoulli 예제
10번의 독립 시행에서 성공 7회, 실패 3회를 관측했다고 하자. 성공확률 $p$에 대한 우도와 로그우도는

$$L(p)=p^7(1-p)^3,\quad \ell(p)=7\log p+3\log(1-p).$$

$$\ell'(p)=\frac7p-\frac3{1-p}=0\Rightarrow \hat p=0.7.$$

$$\ell''(p)=-\frac7{p^2}-\frac3{(1-p)^2}<0.$$

| p | NLL (합계) |
|---:|---:|
| 0.1 | 16.434 |
| 0.3 | 9.498 |
| 0.5 | 6.931 |
| 0.7 | 6.109 |
| 0.9 | 7.645 |

0.7은 관측 데이터에 가장 높은 우도를 부여한다. 실제 성공확률이 반드시 0.7이라는 뜻은 아니다. 표본이 작으면 추정 불확실성이 크다.

## 4. Linear Regression: 왜 MSE인가?
조건부 평균 모델 $y_i=w^Tx_i+b+\epsilon_i$, 독립 오차 $\epsilon_i\sim\mathcal N(0,\sigma^2)$를 가정한다.

$$-\log L=\frac n2\log(2\pi\sigma^2)+\frac1{2\sigma^2}\sum_i(y_i-w^Tx_i-b)^2.$$

고정된 양의 분산에서는 NLL 최소화가 MSE 최소화와 같다. 분산까지 추정하면 $\hat\sigma^2=RSS/n$이다(불편 분산 추정량과 다르다). 더 근본적으로 제곱손실의 모집단 최적 예측은 정규성 없이도 조건부 평균이다.

$$\mathbb E[(Y-a)^2\mid X=x]=\operatorname{Var}(Y\mid X=x)+(\mathbb E[Y\mid X=x]-a)^2.$$

Gaussian 가정은 MSE를 우도로 해석하는 데 필요하지만 평균 예측 자체에 필수는 아니다. 이상치에 강한 조건부 중앙값 추정에는 MAE(Laplace 오차의 위치 MLE), 이분산에는 입력별 분산을 예측하는 Gaussian NLL을 고려한다.

## 5. Logistic Regression과 언어모델
$z=w^Tx+b$, $p=\operatorname{sigmoid}(z)$라면 Bernoulli 조건부 우도에서

$$\mathcal L=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)].$$

이것이 BCE다. 로짓에 대한 샘플 손실의 미분은 $p-y$이며 안정적인 구현은 $\max(z,0)-yz+\log(1+e^{-|z|})$를 사용한다. 다중 클래스에서는 Categorical NLL이 Softmax Cross-Entropy가 된다.

Decoder-only Transformer는 토큰의 조건부 분포를 학습한다.

$$p_\theta(t_{1:T})=\prod_{j=1}^T p_\theta(t_j\mid t_{<j}),\qquad \mathcal L=-\frac1T\sum_j\log p_\theta(t_j\mid t_{<j}).$$

토큰은 독립이 아니다. 연쇄법칙이 이를 처리한다. Teacher forcing에서는 실제 이전 토큰을 조건으로 사용한다. 높은 우도는 사실성이나 인간 선호를 보장하지 않는다.

## 6. 최적화와 연구 심화
Score는 $s_\theta(x)=\nabla_\theta\log p_\theta(x)$이다. 내부 최적점에서는 총 score가 0이다. Fisher Information은 정규성 조건에서

$$I(\theta)=\mathbb E[s_\theta s_\theta^T]=-\mathbb E[\nabla^2_\theta\log p_\theta(X)].$$

식별 가능한 올바른 모델, 내부의 참 파라미터, 비특이 정보행렬 등 정규성 조건 아래 MLE는 일치성(Consistency)과 점근적 정규성(Asymptotic Normality)을 갖는다.

$$\sqrt n(\hat\theta-\theta_0)\xrightarrow{d}\mathcal N(0,I(\theta_0)^{-1}).$$

Bernoulli에서는 $I(p)=1/[p(1-p)]$이다. 10회 중 7회 성공이면 근사 표준오차는 $\sqrt{0.7(0.3)/10}\approx0.145$이다. 작은 표본이나 경계에서는 Wald 구간이 부정확하므로 Wilson 구간 등을 사용한다. 신경망처럼 비식별성이나 특이 Hessian이 존재하는 모델에 위 정리를 무조건 적용할 수 없다.

모집단 NLL은 참 분포의 엔트로피와 KL divergence의 합이다.

$$\mathbb E_q[-\log p_\theta(X)]=H(q)+D_{KL}(q\|p_\theta).$$

모델이 틀렸다면 MLE는 조건 아래 모델 집합 내 KL 최적점으로 수렴할 수 있지만 참 분포를 복구하지 못한다. 이때 불확실성에는 sandwich covariance를 고려한다.

최적화는 모델별로 다르다. Gaussian 선형모델은 QR/SVD로 풀 수 있고, Logistic Regression은 convex NLL에 Newton/L-BFGS 등을 적용하며, Transformer는 비볼록 목적함수에 AdamW 등을 사용한다. 완전 분리된 Logistic Regression은 비정규화 유한 MLE가 존재하지 않을 수 있다.

## 7. 개선과 대안
| 방법 | 선택 기준 |
|---|---|
| MLE | 충분한 데이터와 적절한 확률모델 |
| MAP | 사전정보 또는 정규화 필요 |
| Bayesian inference | 파라미터 불확실성까지 적분 |
| Robust likelihood | 이상치·heavy tail |
| Weighted likelihood | 표본 선택 편향 또는 목표 분포 차이; 가중치 근거 필요 |

MAP는 $\arg\max_\theta[\log L+\log p(\theta)]$이다. Gaussian prior는 적절한 스케일에서 L2 penalty를 유도한다. 정규화 강도 선택은 hyperparameter tuning이며, pretrained model의 가중치를 새 데이터로 업데이트하는 fine-tuning과 다르다. SFT는 조건부 토큰 NLL을 사용하는 대표적 후학습 방법이지만 오늘은 세부 방법론을 다루지 않는다.

## 8. Model Evaluation
| 지표 | 수식 및 의미 | 한계 |
|---|---|---|
| NLL | $-\sum_i\log p_\theta(y_i\mid x_i)/n$ | 분포·단위가 다른 밀도 모델 간 단순 비교 불가 |
| Brier score | $\sum_i(p_i-y_i)^2/n$ | 이진 확률 예측의 제곱오차; 희귀 사건에 대한 해석 주의 |
| Perplexity | $\exp(\text{token NLL})$ | 동일 tokenizer와 평가 조건 필요; 사실성 측정 아님 |
| RMSE | $\sqrt{\sum_i(y_i-\hat y_i)^2/n}$ | 분산 및 확률 보정 평가 불가 |

NLL은 확률 예측의 strictly proper scoring rule이다(기대값 기준 참 분포에서 최적). 정확도와 달리 자신 있게 틀린 예측에 큰 페널티를 준다. Calibration은 reliability diagram으로 예측확률과 관측 빈도를 비교한다. ECE는 $\sum_b |B_b|/n\,|\operatorname{acc}(B_b)-\operatorname{conf}(B_b)|$로 계산할 수 있지만 bin 선택에 민감하다.

Train/Validation/Test를 먼저 분리하고 전처리와 파라미터 추정은 Train에서 수행한다. 시간 의존 로그는 temporal split, 동일 사용자 반복 관측은 group split을 사용한다. Validation에서 정규화와 calibration을 선택하되 calibration용 데이터는 학습에 사용하지 않는다. Test는 최종 평가에만 사용한다. Baseline은 클래스 빈도 기반 확률, 기존 Logistic Regression 또는 기존 배포 모델이다. 과적합은 train/test NLL 격차로 점검하고 희귀 클래스, 시간대, 사용자군별 NLL과 calibration을 분석한다. 동일 사례의 paired bootstrap(의존 데이터는 block/group bootstrap)으로 성능 차이의 불확실성을 추정한다.

## 9. MLOps 및 AI Infrastructure
예시: 서비스 장애 예측에서 1000건 중 실제 장애가 10건이라면 항상 0.01을 예측하는 baseline의 평균 NLL은 약 0.056이다. 정확도 99%만으로는 유용한 모델인지 알 수 없다. 새 모델은 미래 기간의 NLL, PR-AUC, 장애 탐지 recall, false alarm 비용 및 calibration을 비교해야 한다. 예측 후 실제 레이블이 지연되어 도착할 수 있으므로 feature drift와 실제 성능 저하를 구분한다.

분산 학습에서 NLL은 샘플 또는 유효 토큰별 합으로 분해된다. 각 worker의 loss 합 $S_j$와 유효 토큰 수 $N_j$를 사용하면 전역 평균은

$$\mathcal L_{global}=\frac{\sum_j S_j}{\sum_j N_j}.$$

예를 들어 worker A가 100토큰에서 NLL 합 200, B가 20토큰에서 합 60이면 전역 NLL은 260/120=2.167이다. worker 평균을 단순 평균하면 2.5로 잘못된다. DDP의 gradient 평균 방식까지 고려해 정규화해야 한다. Padding token은 제외하고 gradient accumulation에서도 동일한 원칙을 적용한다.

Softmax는 log-sum-exp로 안정화하고, mixed precision에서는 reduction의 FP32 누적과 overflow/NaN을 점검한다. 모델별 p95/p99 latency, throughput, peak RAM/VRAM, 요청당 비용을 동일 하드웨어·batch·concurrency 조건에서 측정한다. MLE 자체가 추론 비용을 결정하는 것은 아니며 모델 구조가 결정한다. 배포 전후 동일 평가셋의 NLL 및 업무 지표 회귀 테스트, canary, rollback을 구성한다.

## 10. Active Recall
1. MSE가 Gaussian MLE와 같다는 사실과 조건부 평균이 제곱손실의 최적 예측이라는 사실은 어떻게 다른가?
<details><summary>답변</summary>
Gaussian MLE 해석에는 독립적인 일정 분산 Gaussian 오차 가정이 필요하다. 조건부 평균의 제곱손실 최적성에는 정규성 가정이 필요하지 않으며 유한한 2차 모멘트가 있으면 된다.
</details>

2. SVD 복습: 선형 Gaussian MLE를 normal equations 대신 QR/SVD로 계산하는 이유는?
<details><summary>답변</summary>
Full column rank에서 AᵀA의 조건수는 A의 조건수의 제곱이다. QR/SVD는 이 악화를 피하며 SVD는 rank deficiency와 작은 특이값도 분석할 수 있다.
</details>

3. Worker별 유효 토큰 수가 다른 분산 언어모델 학습에서 loss 평균을 어떻게 계산해야 하는가?
<details><summary>답변</summary>
각 worker의 유효 토큰 NLL 합을 모두 더하고 전체 유효 토큰 수로 나눈다. worker별 평균의 단순 평균은 토큰 수가 다르면 잘못된 가중치를 부여한다.
</details>

## References
- [Stanford CS229 — Course Notes](https://cs229.stanford.edu/main_notes.pdf)
- [Goodfellow et al. — Deep Learning, Chapter 5](https://www.deeplearningbook.org/contents/ml.html)
- [White (1982) — Maximum Likelihood Estimation of Misspecified Models](https://doi.org/10.2307/1912526)
- [PyTorch — BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
- [scikit-learn — Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)

다음 회차: MAP와 Bayesian Estimation. 예제는 설명용이며 실측 벤치마크가 아니다. 참고 링크는 실시간 접속 검증하지 않았다. 외부 저장소는 수정하지 않았다.
