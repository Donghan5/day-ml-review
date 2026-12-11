# Daily ML Review #017 — Bias–Variance Trade-off & Generalization

2026-12-11 · Model Evaluation & Selection · 10–15분

## 1. 왜 일반화가 필요한가?

학습의 목적은 이미 관측한 데이터를 기억하는 것이 아니라 새로운 데이터에서 낮은 위험(Risk)을 달성하는 것이다. 통계적 학습 이론(Statistical Learning Theory)은 이를 모집단 위험과 경험 위험의 차이로 설명한다.

$$R(f)=\mathbb E_{(X,Y)\sim P}[\ell(Y,f(X))],\qquad \hat R_D(f)=\frac1n\sum_{i=1}^n\ell(y_i,f(x_i))$$

학습 데이터에서 손실이 작아도 모집단 위험이 작다는 보장은 없다. 일반화 격차(Generalization Gap)는 $R(f_D)-\hat R_D(f_D)$다. 학습 데이터로 모델을 선택했기 때문에 학습 손실은 낙관적일 수 있다. 독립적이고 동일한 분포의 테스트 데이터는 모집단 위험을 추정하는 데 도움이 되지만, 운영 분포가 달라지면 이 추정도 무너진다.

## 2. Bias–Variance Decomposition

회귀에서 $Y=f^*(X)+\epsilon$, $f^*(x)=\mathbb E[Y\mid X=x]$, $\mathbb E[\epsilon\mid X=x]=0$, $\operatorname{Var}(\epsilon\mid X=x)=\sigma^2(x)$라 하자. 학습 데이터셋 $D$와 독립적인 새 관측값을 사용하고, 예측기의 2차 모멘트가 유한하다고 가정한다. Gaussian noise나 등분산성은 필수 조건이 아니다.

고정된 입력 $x$에서 여러 학습 데이터셋으로 훈련한 예측기의 평균을 $\mu(x)=\mathbb E_D[\hat f_D(x)]$라 하면,

$$\boxed{\mathbb E_{D,Y\mid x}[(Y-\hat f_D(x))^2]= (f^*(x)-\mu(x))^2+\mathbb E_D[(\hat f_D(x)-\mu(x))^2]+\sigma^2(x)}$$

각 항은 Bias²(편향 제곱), Variance(분산), Irreducible Error(불가약 오차)다. 전체 위험은 이 식을 입력 분포에 대해 평균한 값이다.

유도: $Y-\hat f_D=\epsilon+(f^*-\mu)+(\mu-\hat f_D)$로 분해한다. 제곱 후 기댓값을 취하면 중심화된 항의 평균이 0이고 새 관측 노이즈가 학습 데이터와 조건부 독립이므로 교차항이 사라진다.

Bias는 평균 예측이 정답 함수에서 얼마나 벗어나는지, Variance는 학습 데이터가 달라질 때 예측이 얼마나 흔들리는지를 뜻한다. 여기서 Bias는 사회적 편향이나 신경망의 bias parameter와 다른 개념이다.

| 가상 모델 | Bias² | Variance | Noise | Expected MSE |
|---|---:|---:|---:|---:|
| 단순 선형 모델 | 4.0 | 0.2 | 1.0 | 5.2 |
| 적절한 복잡도 | 0.8 | 0.7 | 1.0 | 2.5 |
| 불안정한 고차 모델 | 0.1 | 5.0 | 1.0 | 6.1 |

고전적 직관은 복잡도가 커질수록 Bias²가 감소하고 Variance가 증가한다는 것이다. 위 표는 설명용이며 실제로 모든 모델에서 단조 관계가 성립하지는 않는다. 불가약 오차도 현재 입력 정보에 상대적이다. 새로운 유용한 feature가 있으면 줄어들 수 있다.

## 3. Regularization: Ridge의 수학적 의미

선형 회귀를 복습하자. 중심화된 데이터에서 절편을 제외하고 $y=X\beta+\epsilon$, $\operatorname{Cov}(\epsilon\mid X)=\sigma^2I$라 하자. Ridge는 다음을 최소화한다.

$$\|y-Xw\|_2^2+\lambda\|w\|_2^2,\qquad \hat w_\lambda=(X^TX+\lambda I)^{-1}X^Ty$$

$X^TX=V\operatorname{diag}(s_j^2)V^T$로 분해하면 각 고유 방향의 계수 기대값은 참 계수에 $s_j^2/(s_j^2+\lambda)$를 곱한 값이다. 해당 방향의 추정 분산은 $\sigma^2s_j^2/(s_j^2+\lambda)^2$다. 작은 singular value 방향의 노이즈 증폭을 억제하는 대신 편향을 도입한다. 이 식은 고정 설계행렬에 조건부인 계수 분산이며 예측 분산과 동일하지 않다.

정규화 강도 $\lambda$는 validation에서 선택한다. 실제 구현에서는 역행렬을 직접 만들기보다 안정적인 선형 시스템 풀이 또는 SVD를 사용한다. feature scaling은 패널티의 상대적 의미를 바꾸므로 train fold 안에서 적합한다. 희소한 참 계수가 예상되면 Lasso, 상관된 feature가 많으면 Ridge 또는 Elastic Net을 비교한다. 강한 비선형 상호작용에는 tree ensemble도 후보지만 데이터 크기와 운영 비용을 함께 고려한다.

## 4. Model Evaluation — 진단과 선택

| 지표 | 수식 | 선택 이유와 한계 |
|---|---|---|
| MSE | $n^{-1}\sum_i(y_i-\hat y_i)^2$ | 분해와 직접 연결, 이상치에 민감 |
| MAE | $n^{-1}\sum_i|y_i-\hat y_i|$ | 원래 단위, 큰 오류를 MSE만큼 강조하지 않음 |
| NLL | $-n^{-1}\sum_i\log q(y_i\mid x_i)$ | 확률 예측 평가, 과신에 민감 |

MSE의 최적 점예측은 조건부 평균, MAE는 조건부 중앙값이다. 분류에는 위 제곱오차 분해를 그대로 적용하지 말고 NLL, PR-AUC 등 목적에 맞는 지표를 사용한다. 확률 예측은 reliability diagram과 Brier score도 확인한다. 이전 회차의 Cross-Entropy는 고정된 실제 분포에 대해 KL 최소화와 연결되지만, train NLL 최소화만으로 test NLL이 낮아지지는 않는다.

가상의 학습 곡선 진단(동일한 MSE 단위):

| 학습 표본 | 단순 모델 train / val | 복잡 모델 train / val |
|---:|---:|---:|
| 100 | 4.0 / 5.8 | 0.2 / 8.0 |
| 1,000 | 4.5 / 5.2 | 0.7 / 3.8 |
| 10,000 | 4.8 / 5.0 | 1.2 / 1.8 |

단순 모델의 높은 손실과 작은 격차는 underfitting의 단서다. 복잡 모델은 표본 증가로 격차가 줄어든다. 단, 격차만으로 Bias와 Variance를 정확히 추정할 수 없다. 반복 학습과 독립 평가, 노이즈 수준, 분포 이동을 함께 조사해야 한다.

검증 절차: 평균 예측 baseline과 선형/Ridge baseline을 먼저 설정한다. 독립 표본은 K-fold, 동일 사용자·장비의 반복 관측은 GroupKFold, 시계열은 미래를 보지 않는 rolling split을 사용한다. 전처리·feature selection은 각 train fold 내부에서 수행한다. 하이퍼파라미터를 많이 탐색하면 nested CV의 inner fold에서 선택하고 outer fold에서 평가한다. 최종 holdout은 선택 과정에서 사용하지 않는다.

통계적 불확실성: 같은 테스트 표본에 대한 모델별 손실 차이 $d_i$를 계산하고 paired bootstrap으로 평균 차이의 95% 구간을 추정한다. 사용자·시간 상관이 있으면 cluster/block bootstrap을 고려한다. 이는 고정된 학습 모델의 평가 불확실성을 주로 반영하며 재학습 변동까지 보려면 학습 자체를 반복한다. CV fold 점수를 독립 표본으로 취급한 단순 신뢰구간은 부정확할 수 있다.

오류 분석: 큰 잔차를 시간대·서비스·부하별로 분리하고 train/validation 분포 차이, 중복 레코드, 미래 정보가 들어간 feature를 확인한다. 과적합이면 정규화·데이터 추가·early stopping을, 과소적합이면 표현력·feature 개선을 검토한다. 이는 hyperparameter tuning이며 사전학습 가중치를 업데이트하는 fine-tuning과 다르다. 이번 주제는 특정 pretrained 모델이 아니므로 PEFT 등은 별도 회차로 남긴다.

## 5. Research Level — Double Descent

고전적인 U자형 test error 곡선은 과매개변수화(Overparameterization) 영역에서 항상 성립하지 않는다. Belkin et al. (2019)은 모델이 학습 데이터를 보간할 수 있는 interpolation threshold 부근에서 위험이 증가한 뒤, 더 큰 모델에서 다시 감소할 수 있음을 보여주었다.

최소 노름 선형 회귀의 예: $X\in\mathbb R^{n\times d}$, $d>n$, full row rank라면

$$\hat w=X^T(XX^T)^{-1}y$$

이는 $Xw=y$를 만족하는 최소 L2 노름 해다. 초기값 0에서 적절한 step size의 full-batch gradient descent를 수행하면 이 해로 수렴한다. 목적함수에 명시적 패널티가 없어도 최적화가 특정 해를 선택하는 implicit bias의 예다.

보간 경계에서 작은 singular value가 노이즈를 증폭할 수 있다. 더 넓은 모델에서 최소 노름 해의 분산이 줄어드는 조건도 있지만, 신호 방향과 feature covariance, 노이즈에 따라 편향이 증가할 수도 있다. Benign Overfitting은 특정 스펙트럼 조건에서 보간하면서도 좋은 예측 위험을 달성하는 현상이다. 파라미터를 늘리면 언제나 성능이 좋아진다는 법칙은 아니다. 명시적 정규화는 보간 경계의 위험 급증을 완화할 수 있다.

## 6. Production ML / AI Infrastructure

사례: 서비스의 다음 5분 CPU 사용량을 예측하여 autoscaling에 활용한다. 실제 운영에서는 단순 persistence baseline(현재 값을 그대로 예측), Ridge, 비선형 모델을 시간 순서 검증으로 비교한다. 미래 CPU 사용량이나 사후 집계값을 feature에 넣으면 누수다. 부하 패턴이 바뀌면 모델 복잡도와 무관하게 일반화가 악화될 수 있다.

| 운영 항목 | 측정 및 판단 |
|---|---|
| Latency | 동일 요청 분포에서 end-to-end p95/p99, feature 조회 포함 |
| Throughput | 동일 동시성과 latency SLO에서 requests/sec |
| Memory | peak RSS/VRAM, batch 및 모델 크기 포함 |
| Cost | 학습 GPU 시간, 추론 비용/1,000건, 과잉·부족 프로비저닝 비용 |
| Quality | 시간별 MSE/MAE, 부하 구간별 잔차, baseline 대비 개선 |

가상 비교: Ridge MAE 4.2%p, p99 3ms, 20MB; 비선형 모델 MAE 3.8%p, p99 18ms, 150MB. SLO가 10ms라면 Ridge가 현재 후보 중 적합하다. 수치는 측정값이 아니라 의사결정 예시다. 정확도 차이의 불확실성과 실제 autoscaling 비용도 검증해야 한다.

Prometheus에는 요청 수, latency histogram, 오류율, feature 결측률, 예측 잔차 집계를 노출하고 Grafana에서 시간대별로 비교한다. 정답이 5분 후 도착하므로 prediction ID와 event time으로 지연된 라벨을 연결한다. 사용자 ID나 요청 ID를 metric label로 넣지 않아 cardinality 폭증을 방지한다. 모델·데이터·feature 버전을 기록하고 shadow/canary 배포에서 품질 및 시스템 회귀를 확인한 후 승격한다. Drift 경보는 재학습 검토의 신호이지 자동 승격의 근거가 아니다.

## 7. Active Recall

1. Ridge가 편향을 증가시키면서도 test MSE를 줄일 수 있는 이유는?

<details><summary>답변</summary>
작은 singular value 방향의 계수 분산을 줄인다. 분산 감소량이 편향 제곱 증가량보다 크면 기대 예측 MSE가 감소한다.
</details>

2. 학습 손실과 검증 손실이 모두 높고 격차가 작다면 무엇을 확인해야 하는가?

<details><summary>답변</summary>
Underfitting 가능성을 먼저 보되 노이즈 수준, feature 품질, 최적화 실패, 분포 차이도 확인한다. 더 복잡한 모델이나 feature 개선을 baseline과 비교한다.
</details>

3. Double Descent가 고전적 Bias–Variance 분해를 반박하는가?

<details><summary>답변</summary>
아니다. 제곱오차 분해는 가정 아래 여전히 성립한다. 복잡도에 따른 각 항의 단조 변화라는 고전적 직관이 과매개변수화 영역에서 성립하지 않을 수 있다는 뜻이다.
</details>

## 8. References

- [An Introduction to Statistical Learning — Chapter 2](https://www.statlearning.com/): 일반화, 편향과 분산.
- [Belkin et al., Reconciling modern machine-learning practice and the classical bias–variance trade-off (2019)](https://doi.org/10.1073/pnas.1903070116): Double Descent.
- [Bartlett et al., Benign overfitting in linear regression (2020)](https://doi.org/10.1073/pnas.1907378117): 과매개변수화와 공분산 스펙트럼.
- [scikit-learn — Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html): 검증 설계.
- [scikit-learn — Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html): 데이터 누수 방지.

다음 회차 #018: Cross-validation & Model Selection — nested CV, 선택 편향, 시간·그룹 분할.

작성 기준: 이전 #016의 예고를 따라 주제를 선정했다. 표의 수치는 교육용 가상 값이며 참고 링크는 실시간 접속 검증하지 않았다. 외부 저장소는 수정하지 않았다.
