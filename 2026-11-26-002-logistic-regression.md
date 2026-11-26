# Daily ML Review #002 — Logistic Regression

2026-11-26 · Classification · 10–15분

## 1. 등장 배경과 존재 이유
19세기 Verhulst의 인구 성장 모델에서 Logistic Function이 발전했고, Cox(1958)는 이진 반응의 회귀 분석을 발전시켰다. Linear Regression은 연속 조건부 평균을, Logistic Regression은 $P(Y=1\mid X=x)$를 추정한다. 스팸, 고객 이탈, 신용 위험, 장애 예측에 활용된다. Linear Probability Model은 확률 범위를 벗어날 수 있다.

| 비교 | Linear Regression | Logistic Regression |
|---|---|---|
| Target | 연속형 | 이진 범주형 |
| 출력 | 실수 | 0~1 |
| 분포 | Gaussian (대표적) | Bernoulli |
| Link | Identity | Logit |
| Loss | MSE | BCE |
| Closed-form | 조건부 존재 | 일반적으로 없음 |

## 2. 데이터 특성과 가정
입력과 확률 자체가 아니라 Log-Odds가 선형이다. 조건부 Bernoulli 분포, 관측의 조건부 독립성, 적절한 모형 명세, 완전한 다중공선성 및 완전분리 부재가 고전적인 추론에 중요하다. 정규성이나 등분산성은 요구하지 않는다. $\operatorname{Var}(Y\mid X)=p(1-p)$.

고차원 희소 데이터에는 정규화가 유용하며, 비선형 상호작용에는 feature engineering, 불균형에는 적절한 평가와 threshold 조정이 필요하다.

## 3. Odds와 Sigmoid
$$z=w^\top x+b=\log\frac{p}{1-p}$$
$$\frac{p}{1-p}=e^z\Rightarrow p=e^z(1-p)\Rightarrow p=\sigma(z)=\frac1{1+e^{-z}}$$

| p | Odds | Log-Odds |
|---:|---:|---:|
| .1 | 1/9 | -2.197 |
| .2 | 1/4 | -1.386 |
| .5 | 1 | 0 |
| .8 | 4 | 1.386 |
| .9 | 9 | 2.197 |

다른 변수가 고정되면 feature 한 단위 증가에 따른 odds 배수는 $e^{w_j}$이다. $w_j=.7$이면 약 2.014배이며 확률이 두 배라는 뜻은 아니다. Sigmoid는 z=0에서 .5이며 양끝에서 0과 1에 접근한다.

## 4. Binary Cross-Entropy (BCE)
어제의 Gaussian MLE → OLS와 같은 원리를 Bernoulli에 적용한다.
$$P(Y_i=y_i\mid x_i)=p_i^{y_i}(1-p_i)^{1-y_i}$$
$$L(w)=\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$$
$$J(w)=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$$

| p (실제 y=1) | BCE |
|---:|---:|
| .99 | .0101 |
| .90 | .1054 |
| .50 | .6931 |
| .10 | 2.3026 |
| .01 | 4.6052 |

실제 y=0이면 손실은 $-\log(1-p)$이다. 자신 있게 틀린 예측에 큰 페널티를 부과한다. BCE는 strictly proper scoring rule이며 기대 손실을 최소화하는 확률은 실제 조건부 확률이다.

## 5. 학습 및 최적화
$$\sigma'(z)=p(1-p)$$
$$\frac{\partial L}{\partial z}=\left(-\frac yp+\frac{1-y}{1-p}\right)p(1-p)=p-y$$
$$\nabla J=\frac1nX^\top(p-y),\quad w_{t+1}=w_t-\eta\nabla J$$
Linear Regression의 gradient $X^\top(Xw-y)/n$과 유사하다. 이 구조는 MLP와 Transformer 출력 계층에도 연결된다.
$$H=\frac1nX^\top RX,\quad R=\operatorname{diag}(p_i(1-p_i))$$
Hessian은 positive semidefinite이고 목적 함수는 convex하다. 유한한 최적해 존재까지 보장하지는 않는다.

| Solver | 비용/특성 | 적용 |
|---|---|---|
| Batch GD | O(nd)/step | 기본 구현 |
| SGD | O(d)/sample | 온라인·대규모 |
| L-BFGS | 제한된 Hessian 근사 | 일반 중소 규모 |
| Newton | O(nd²+d³)/step | 적은 feature |
| SAGA | 분산 감소 | 희소 데이터, L1/L2 |

Newton update: $w_{t+1}=w_t-H^{-1}\nabla J$. 역행렬을 직접 구하지 말고 선형 시스템을 풀며, IRLS로도 표현할 수 있다.

## 6. Complete Separation
두 클래스를 선형 경계로 완벽하게 분리하면 절편을 포함한 파라미터를 양의 상수 c배 해도 경계는 같고 확률은 0 또는 1로 접근한다. $J(cw)\to0$이지만 유한한 최적해가 없을 수 있다. 계수 폭증, 수렴 실패, 큰 표준오차가 나타난다. L2 또는 Firth bias reduction을 고려한다.
$$\ell^*(w)=\ell(w)+\frac12\log|I(w)|$$
$I(w)$는 Fisher Information이다. Firth 방법은 일반적인 분리 문제에서 유한한 추정치를 얻는 데 활용된다.

## 7. Model Evaluation
확률 품질, 순위 품질, 의사결정 품질을 구분한다.

| Metric | 정의 | 선택 기준 및 한계 |
|---|---|---|
| Accuracy | $(TP+TN)/N$ | 균형 데이터; 불균형에 취약 |
| Precision | $TP/(TP+FP)$ | false positive 비용 |
| Recall | $TP/(TP+FN)$ | false negative 비용 |
| F1 | $2PR/(P+R)$ | precision/recall 균형; TN 무시 |
| ROC-AUC | $P(s_+>s_-)+0.5P(s_+=s_-)$ | 순위 품질; calibration 무관 |
| Average Precision | $\sum_k(R_k-R_{k-1})P_k$ | 희귀 양성; prevalence 영향 |
| Log Loss | BCE | 확률 품질; 극단 오답에 민감 |
| Brier Score | $\frac1n\sum_i(p_i-y_i)^2$ | 확률 품질; calibration과 discrimination 모두 반영 |

가상 장애 데이터 1,000건, 양성 20건. 항상 정상 예측하면 accuracy 98%, recall 0%. 모델이 TP=16, FP=40, FN=4, TN=940이면 accuracy 95.6%, precision 28.6%, recall 80%, F1 42.1%. Accuracy가 낮아져도 장애 탐지 목적에는 더 적합할 수 있다.

Threshold는 모델 파라미터가 아니라 운영 의사결정이다. 보정된 확률, FP/FN 비용만 존재한다면 $t=C_{FP}/(C_{FP}+C_{FN})$. FN 비용이 FP의 9배라면 t=.1. Threshold 감소는 recall을 높이거나 유지하지만 precision은 반드시 단조적이지 않다.

Calibration: 예측 .8인 사례의 약 80%가 양성이어야 한다. Reliability diagram, Brier, log loss를 확인하고 별도 validation에서 Platt scaling 또는 isotonic regression을 학습한다. AUC가 높아도 확률이 잘 보정된 것은 아니다.

검증: IID는 stratified split/CV, 동일 고객·서버는 group split, 시간 데이터는 chronological split. Scaling·imputation·resampling은 train fold에서만 fit. Validation에서 C, threshold, calibration을 선택하고 test는 마지막에 사용한다. Majority baseline 및 prevalence 확률 baseline과 비교한다. Bootstrap CI는 독립 표본 기준이며 그룹/시계열은 구조를 반영한다. 오류를 클래스·서버·시간대별로 분석한다.

## 8. 모델 개선 및 수치 안정성
$$J_\lambda(w)=J(w)+\frac\lambda2\|w\|_2^2$$
L2는 계수 폭증과 variance를 줄이고 L1은 희소성을 유도한다. 일반적으로 절편은 제외한다. scikit-learn의 C는 정규화 강도의 역방향 파라미터다. Class weighting은 비용 민감 학습에 유용하지만 원래 모집단의 확률 calibration을 바꿀 수 있다. Polynomial features나 interaction으로 비선형 경계를 표현할 수 있다.

안정적인 BCE with logits:
$$L(z,y)=\max(z,0)-zy+\log(1+e^{-|z|})$$
직접 sigmoid 후 log를 계산하면 overflow/underflow가 발생할 수 있다. PyTorch BCEWithLogitsLoss는 결합된 안정적 계산을 제공한다. 고전 ML의 C/solver 선택은 hyperparameter tuning이며 pretrained model fine-tuning과 다르다. Frozen neural embedding 위에 logistic head를 학습하는 것은 transfer learning의 linear probing이다.

## 9. 한계와 대안
| 상황 | 대안 |
|---|---|
| 복잡한 tabular interaction | Gradient Boosting |
| 비선형이지만 해석 필요 | GAM |
| 다중 클래스 | Multinomial/Softmax Regression |
| 고차원 희소 텍스트 | Regularized Logistic Regression 또는 Linear SVM |
| 완전분리·작은 표본 추론 | Firth 또는 정규화 |

## 10. Production ML / AI Infrastructure
추론은 dense feature 기준 $O(d)$, 파라미터 메모리는 $O(d)$, FP32 가중치 10,000개는 약 40 KB(절편 및 런타임 제외). CPU vectorization이 일반적으로 충분하며 GPU 전송 비용이 이득을 상쇄할 수 있다. p50/p95/p99 latency, throughput, 메모리, 요청당 비용을 실제 환경에서 측정한다. Feature retrieval과 preprocessing이 병목일 수 있다. 장애 예측에서는 시간 기반 검증, 지연된 label, drift, calibration, alert budget, threshold 버전 관리 및 배포 전후 regression test를 고려한다. 실제 수치는 위의 가상 평가 사례 외에는 측정하지 않았다.

## 11. Active Recall
1. 왜 sigmoid와 BCE를 결합하면 gradient가 p-y인가? 어제 Gaussian MLE와 비교하라.
<details><summary>답변</summary>

Bernoulli negative log likelihood가 BCE이며 chain rule에서 sigmoid derivative와 BCE의 분모가 상쇄된다. Gaussian MLE는 squared error를 도출한다.
</details>

2. Convex인데 왜 완전분리에서 수렴하지 않을 수 있는가?
<details><summary>답변</summary>

분리하는 파라미터를 계속 확대하면 loss가 0에 접근하지만 유한한 최적해가 없을 수 있다. L2나 Firth를 고려한다.
</details>

3. AUC가 높고 accuracy가 98%인 장애 예측 모델을 바로 배포해도 되는가?
<details><summary>답변</summary>

아니다. 희귀 양성에서는 majority baseline도 높은 accuracy를 얻는다. AP, recall, precision, calibration, 비용 기반 threshold, 시간 기반 검증 및 운영 지표를 확인해야 한다.
</details>

## 12. References
- [ISL, Chapter 4 — Classification](https://www.statlearning.com/)
- [Cox (1958), The Regression Analysis of Binary Sequences](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x)
- [Firth (1993), Bias Reduction of Maximum Likelihood Estimates](https://doi.org/10.1093/biomet/80.1.27)
- [scikit-learn — Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
- [scikit-learn — Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [PyTorch — BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)

다음 주제: Multinomial Logistic Regression / Softmax와 categorical cross-entropy.
