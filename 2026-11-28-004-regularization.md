# Daily ML Review #004 — Ridge, Lasso & Elastic Net
2026-11-28 · Regularization & Model Generalization · 10–15분

## 01. 등장 배경과 존재 이유
OLS의 BLUE 성질은 선형 불편 추정량 중 최소 분산이라는 의미이지 모든 추정량 중 최적이라는 의미는 아니다. 편향을 허용하면 분산을 줄여 일반화 성능을 개선할 수 있다.

| 방법 | 등장 | 목적 |
|---|---|---|
| Ridge | Hoerl & Kennard, 1970 | 다중공선성, 불안정한 계수 |
| Lasso | Tibshirani, 1996 | 변수 선택, 과적합 |
| Elastic Net | Zou & Hastie, 2005 | 상관 변수 선택 안정성 |

$$\hat w=\arg\min_w[\mathcal L_{data}(w)+\lambda\Omega(w)]$$

## 02. Bias–Variance Trade-off
$Y=f(X)+\epsilon$, 조건부 평균 0, 분산 $\sigma^2$인 잡음을 가정한다. 고정 입력의 독립 테스트 관측값에 대해:

$$\mathbb E[(Y-\hat f(x))^2]=\operatorname{Bias}^2+\operatorname{Variance}+\sigma^2$$

Bias는 평균 예측의 편차, Variance는 학습 표본에 따른 예측 변동, Irreducible Error는 제거할 수 없는 잡음이다. 정규화가 강해지면 전형적으로 분산은 줄고 편향은 커진다. 테스트 오차가 반드시 U자 형태인 것은 아니다.

## 03. Ridge — L2
중심화된 데이터와 별도 절편을 가정한다.

$$J(w)=\frac{\|y-Xw\|^2}{2n}+\frac\lambda2\|w\|^2$$
$$\nabla J=X^\top(Xw-y)/n+\lambda w$$
$$\hat w=(X^\top X+n\lambda I)^{-1}X^\top y$$

Hessian은 $X^\top X/n+\lambda I$이며 고윳값은 $\mu_i+\lambda$이다. 양의 정규화는 양의 정부호성을 보장하고 conditioning을 개선한다.

$$\kappa_2(H)=\frac{\mu_{max}+\lambda}{\mu_{min}+\lambda}$$

| λ | 최대 고윳값 100, 최소 0.01인 원래 Hessian의 정규화 후 condition number |
|---:|---:|
| 0 | 10000 |
| 0.1 | 910 |
| 1 | 100 |
| 10 | 10.99 |

SVD $X=U\Sigma V^\top$에서:

$$\hat w=V\operatorname{diag}\left(\frac{s_i}{s_i^2+n\lambda}\right)U^\top y$$
$$r_i=\frac{s_i^2}{s_i^2+n\lambda}$$

작은 특이값 방향일수록 더 강하게 축소된다. 실제 구현에서는 역행렬을 직접 계산하지 않는다.

## 04. Lasso — L1
$$J(w)=\frac{\|y-Xw\|^2}{2n}+\lambda\|w\|_1$$

0에서 절댓값의 subgradient는 [-1,1]이다. 잔차 $r=y-Xw$에 대해 최적점에서 $w_j=0$이면 $|x_j^\top r/n|\le\lambda$이며, 0이 아니면 $x_j^\top r/n=\lambda\operatorname{sign}(w_j)$이다. 작은 신호가 정확히 0이 되는 이유다.

직교 정규화 설계 $X^\top X/n=I$에서 $a=X^\top y/n$이라 하면 Ridge는 $a_j/(1+\lambda)$, Lasso는 $\operatorname{sign}(a_j)\max(|a_j|-\lambda,0)$이다. L1 제약은 마름모, L2는 원이며 L1의 축 위 꼭짓점에서 최적해가 발생하기 쉽다.

| a | Ridge λ=0.5 | Lasso λ=0.5 |
|---:|---:|---:|
| -2 | -1.333 | -1.5 |
| -0.3 | -0.2 | 0 |
| 0.4 | 0.267 | 0 |
| 3 | 2 | 2.5 |

## 05. Elastic Net
$$J(w)=\frac{\|y-Xw\|^2}{2n}+\lambda[\alpha\|w\|_1+(1-\alpha)\|w\|_2^2/2]$$

α=0은 Ridge, α=1은 Lasso. 상관된 변수를 함께 유지하는 grouping effect를 기대할 수 있다. 동일한 두 열에서 양의 L2 패널티는 동일 계수를 선호한다. Lasso는 동일 열의 계수 배분이 유일하지 않을 수 있다.

## 06. Bayesian 관점과 가정
Gaussian likelihood에서 Gaussian prior는 L2, 독립 Laplace prior는 L1에 대응하는 MAP 추정이다. 잡음 분산 σ², Gaussian prior 분산 τ²이면 위 평균 손실의 λ=σ²/(nτ²). MAP은 posterior 평균과 다르며 Lasso의 0 계수가 posterior에서 정확히 0일 확률을 뜻하지 않는다. 예측 관계가 선형에 가깝고 feature scale이 비교 가능해야 한다. Ridge는 넓게 분포한 신호, Lasso는 희소 신호, Elastic Net은 상관된 희소 신호에 유리할 수 있다. 절편은 보통 제외하고 표준화는 training fold에서만 fit한다.

## 07. 최적화 및 연구 수준
Ridge는 Cholesky, QR/SVD 또는 iterative solver를 사용한다. Lasso는 coordinate descent 또는 proximal gradient를 사용한다.
$$w^{t+1}=S_{\eta\lambda}(w^t-\eta\nabla\mathcal L(w^t))$$
$S_t(a)=\operatorname{sign}(a)\max(|a|-t,0)$.
Dense gradient는 O(nd), coordinate sweep도 잔차 캐시 사용 시 O(nd), 반복 횟수는 conditioning 등에 의존한다. Ridge의 effective degrees of freedom은 $\sum_i s_i^2/(s_i^2+n\lambda)$이다. Lasso의 예측 성공이 진짜 변수 복원을 보장하지 않는다. Support recovery에는 sparsity, 충분한 신호 크기 및 설계 행렬 조건(예: irrepresentable condition)이 필요할 수 있다.

## 08. Model Evaluation
$$MAE=\frac1n\sum|y_i-\hat y_i|$$
$$RMSE=\sqrt{\frac1n\sum(y_i-\hat y_i)^2}$$
$$R^2=1-\frac{\sum(y_i-\hat y_i)^2}{\sum(y_i-\bar y)^2}$$
MAE는 전형적 절대 오차, RMSE는 큰 오류에 민감, R²는 평균 기준 대비 개선(테스트에서 음수 가능). 동일 분할에서 평균 예측, OLS, Ridge, Lasso, Elastic Net을 비교한다. λ는 로그 스케일로 탐색하고 Elastic Net은 α도 선택한다. IID는 K-fold, 서버 반복 관측은 group split, 시간 데이터는 chronological split. 전처리는 fold 내부에서 학습한다. Nested CV 또는 독립 test로 선택 편향을 통제한다. 잔차의 시간/부하별 패턴, train-validation gap, coefficient stability 및 nonzero count를 확인한다. paired bootstrap으로 오차 차이의 불확실성을 평가하되 의존성에 맞는 단위를 사용한다. 선택된 Lasso 계수에 일반 OLS p-value를 그대로 적용하지 않는다.

## 09. 모델 선택 및 Fine-tuning 연결
| 상황 | 선택 |
|---|---|
| 다중공선성, 넓게 분포한 신호 | Ridge |
| 소수 feature가 유효 | Lasso |
| 상관 feature 그룹과 희소성 | Elastic Net |
| 이상치 | Huber 등 robust loss |
| 비선형 상호작용 | GAM, boosting |

λ 탐색은 hyperparameter tuning이지 pretrained fine-tuning이 아니다. Neural Network에서 L2 penalty는 SGD의 coupled weight decay와 연결되지만 Adam에서는 AdamW의 decoupled weight decay와 동일하지 않다. LoRA의 저랭크 제약도 L1 sparsity와 다른 구조다.

## 10. Production ML / AI Infrastructure
가상 사례: CPU, 요청량, 메모리, 네트워크 지표로 서버 비용을 예측한다. 상관 지표가 많으면 Ridge를 baseline으로, feature 수집 비용이 크면 Lasso/Elastic Net을 비교한다. d=10000 FP32 weight는 40 KB, 500 nonzero는 값 2 KB + int32 index 2 KB(메타데이터 제외). Dense inference O(d), 실제 sparse 구현은 O(s)이지만 불규칙 접근과 전처리 때문에 속도 개선은 보장되지 않는다. p95/p99 latency, throughput, memory, cost/request, feature retrieval 비용과 drift를 동일 환경에서 측정한다. 모델·scaler·feature schema·λ를 함께 버전 관리하고 배포 전후 동일 테스트로 regression을 확인한다. 수치는 가상 계산이며 벤치마크 결과가 아니다.

## 11. Active Recall
1. Ridge가 다중공선성에 강한 이유는?
<details><summary>답변</summary>
Hessian 고윳값에 λ가 추가되어 작은 고윳값 방향의 불안정성이 감소한다. SVD shrinkage factor는 작은 특이값 방향을 강하게 억제한다.
</details>

2. Lasso는 왜 정확히 0인 계수를 만드는가?
<details><summary>답변</summary>
0에서 L1 subgradient가 구간 [-1,1]이므로 잔차와 feature의 상관 절댓값이 λ 이하이면 0이 최적 조건을 만족한다. Ridge에는 이러한 구간이 없다.
</details>

3. 정규화 강도를 어떻게 선택하고 배포 효과를 검증하는가?
<details><summary>답변</summary>
동일 분할에서 baseline과 비교하고 fold 내부 전처리 및 CV로 λ를 선택한다. 독립 테스트에서 RMSE/MAE, 잔차, 불확실성을 평가하고 운영 환경에서 latency, throughput, 비용을 측정한다.
</details>

## 12. References
- [Hoerl & Kennard (1970), Ridge Regression](https://doi.org/10.1080/00401706.1970.10488634)
- [Tibshirani (1996), Regression Shrinkage and Selection via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
- [Zou & Hastie (2005), Regularization and Variable Selection via the Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x)
- [ISL, Chapter 6](https://www.statlearning.com/)
- [Scikit-learn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)
- [Loshchilov & Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)

다음 회차: Decision Trees — entropy, Gini impurity, information gain.
