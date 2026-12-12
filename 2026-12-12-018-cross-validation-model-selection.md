# Daily ML Review #018 — Cross-validation & Model Selection
2026-12-12 · 10~15분

## 1. 왜 교차 검증인가?
#017의 Bias–Variance 복습: 학습 오차는 모집단 위험을 낙관적으로 추정할 수 있다. #014의 MLE와 #016의 Cross-Entropy 역시 학습 목적함수를 정의할 뿐, 새로운 데이터에서의 성능을 보장하지 않는다. 교차 검증(Cross-validation, CV)은 제한된 데이터를 반복적으로 학습과 평가에 배분하여 학습 알고리즘의 일반화 위험을 추정한다. Stone(1974)은 예측 평가와 모델 선택의 체계적 방법으로 이를 정립했다.

학습 알고리즘 $A_\lambda$와 데이터 $D$에 대해 목표는
$$R_m(\lambda)=\mathbb E_{D_m,Z}[\ell(Z,A_\lambda(D_m))]$$
이다. 여기서 $Z$는 독립적인 새 관측값이다. 고정된 모델 하나의 위험과 학습 절차 전체의 기대 위험은 다르다.

## 2. K-Fold의 수학
데이터를 서로 겹치지 않는 $K$개 집합 $I_k$로 분할한다.
$$\widehat R_{CV}(\lambda)=\frac1n\sum_{k=1}^K\sum_{i\in I_k}\ell(y_i,\hat f_{\lambda,-k}(x_i))$$
각 모델은 자신의 검증 표본을 보지 않는다. IID(독립 동일 분포)이고 분할이 데이터와 독립적이면 이 추정량의 기대값은 각 fold 학습 크기에 해당하는 위험의 가중 평균이다. 전체 데이터로 재학습한 모델의 위험과 정확히 같지는 않다.

| Fold | A | B | C | D | E |
|---|---|---|---|---|---|
| 1 | 검증 | 학습 | 학습 | 학습 | 학습 |
| 2 | 학습 | 검증 | 학습 | 학습 | 학습 |
| 3 | 학습 | 학습 | 검증 | 학습 | 학습 |
| 4 | 학습 | 학습 | 학습 | 검증 | 학습 |
| 5 | 학습 | 학습 | 학습 | 학습 | 검증 |

1,000개 표본에서 5-fold는 매번 800개로 학습한다. LOOCV(Leave-One-Out)는 999개로 학습하지만 1,000번 적합해야 한다. 학습 크기 편향은 작아질 수 있으나 분산이 항상 작아지는 것은 아니다. 학습 집합이 겹쳐 평가 오차가 상관되기 때문이다.

## 3. 데이터 생성 구조에 맞는 분할
| 구조 | 방법 | 주의점 |
|---|---|---|
| IID | Shuffled K-Fold | 재현 가능한 seed |
| 희귀 양성 | Stratified K-Fold | 각 fold에 충분한 양성 |
| 사용자/장비 반복 관측 | GroupKFold | 동일 그룹 분리 |
| 시간 의존 | Walk-forward | 미래 데이터 금지 |
| 중첩된 미래 라벨 | Purged split + gap | 라벨 관측 종료 시점 확인 |

시간 예측에서 학습 라벨이 검증 시작 이후에 확정된다면 학습에서 제외한다. 무작위 분할은 미래의 패턴을 학습에 노출할 수 있다. 그룹 분할은 신규 사용자 일반화를 평가하며 기존 사용자 예측과는 다른 목표다. 검증 설계는 실제 배포 시나리오를 모사해야 한다.

## 4. 모델 선택 자체의 과적합
$$\hat\lambda=\arg\min_{\lambda\in\Lambda}\widehat R_{CV}(\lambda)$$
각 후보의 추정 오차가 평균적으로 0이어도 최솟값을 고르면 낙관적 편향(Selection Bias)이 생긴다.
$$\mathbb E[\min_j\widehat R_j]\leq\min_j\mathbb E[\widehat R_j]$$
모든 후보의 참 위험이 같고 평가 노이즈가 독립적인 정규분포 $N(0,\sigma^2)$라면 후보 수 $M$이 커질 때 선택 편향의 크기는 선도항으로 $\sigma\sqrt{2\log M}$에 접근한다. 실제 후보들은 상관되므로 이는 설명용 근사다.

Nested CV는 Outer Train 안에서만 Inner CV를 수행해 후보를 선택하고, 선택한 모델을 Outer Train 전체에 재학습한 뒤 Outer Test에서 평가한다. 모든 outer fold를 반복한다. 이 점수는 선택 절차의 성능이지 최종 모델 하나의 정확한 위험은 아니다. 최종적으로 전체 개발 데이터에서 동일한 선택 절차를 실행하고, 별도 holdout이 있으면 한 번 평가한다.

## 5. Hyperparameter Optimization
| 방법 | 적합한 상황 | 한계 |
|---|---|---|
| Grid Search | 소수의 중요한 파라미터 | 차원에 따라 조합 폭증 |
| Random Search | 일부 차원만 중요 | 좋은 탐색 범위 필요 |
| Bayesian Optimization | 비싼 학습 | surrogate와 탐색 비용 |
| Successive Halving | 중간 성능이 최종 성능을 예측 | 느리게 수렴하는 후보 탈락 |

Random Search는 중요하지 않은 차원의 조합을 반복하는 낭비를 줄인다(Bergstra & Bengio, 2012). Bayesian Optimization은 관측 점수로 목적함수의 surrogate를 갱신하고 acquisition function으로 다음 후보를 선택한다. 탐색 예산도 선택 절차의 일부이므로 비교 시 통제한다. 이는 고전 ML의 hyperparameter tuning이며 사전학습 가중치를 업데이트하는 fine-tuning과 다르다.

## 6. Model Evaluation
이진 장애 예측을 예로 들자. 양성 비율 1%라면 항상 정상이라고 예측해도 accuracy는 99%다.

$$Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN}$$
$$F_1=\frac{2PR}{P+R}$$
$$NLL=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$$
$$Brier=\frac1n\sum_i(p_i-y_i)^2$$

PR-AUC 또는 Average Precision(AP)은 희귀 장애의 순위 품질을 평가한다. AP는 recall 증가량으로 precision을 가중 평균한 값이며 사다리꼴 PR-AUC와 다를 수 있다. 양성 비율에 의존하므로 서로 다른 모집단 비교에 주의한다. F1은 TN과 실제 오류 비용을 반영하지 않는다. NLL은 과도한 확신을 강하게 벌하고 Brier는 확률 오차를 제곱으로 측정한다. Calibration은 예측 확률 0.2인 사례 중 실제 양성이 약 20%인지 reliability diagram으로 확인한다. 보정기와 threshold 역시 inner validation에서 선택한다.

비용이 일정하고 확률이 잘 보정되어 있으며 올바른 판단 비용이 0이면 양성 판단의 기대 비용은 $C_{FP}(1-p)$, 음성 판단은 $C_{FN}p$다. 따라서
$$t^*=\frac{C_{FP}}{C_{FP}+C_{FN}}$$
이다. FP 비용 1, FN 비용 9라면 threshold는 0.1이다. 운영 경보 용량 제한이 있으면 별도의 제약 최적화가 필요하다.

Baseline은 양성 비율 기반 상수 확률, 규칙 기반 경보, Logistic Regression으로 설정한다. PCA, scaling, imputation, feature selection, oversampling은 각 학습 fold 내부에서만 적합한다. 학습 점수와 검증 점수 차이, 서비스별 FN, 부하별 FP를 분석하고 규제 강도, feature, 데이터 품질을 개선한다.

## 7. 연구 심화: CV 불확실성
$$\operatorname{Var}(\bar L)=\frac1{K^2}\left(\sum_k\operatorname{Var}(L_k)+2\sum_{i<j}\operatorname{Cov}(L_i,L_j)\right)$$
fold 학습 집합이 겹치므로 표준편차를 단순히 $\sqrt K$로 나눈 값을 신뢰구간으로 쓰는 것은 일반적으로 정당하지 않다. Bengio & Grandvalet(2004)은 K-fold CV 분산의 보편적인 불편 추정량이 존재하지 않음을 보였다. 반복 CV는 분할 민감도를 보여주지만 독립 표본을 새로 얻는 것은 아니다.

독립 holdout에서 두 고정 모델의 표본별 손실 차이 $d_i=\ell_A(i)-\ell_B(i)$를 계산하고 paired bootstrap으로 평균 차이의 불확실성을 추정할 수 있다. 그룹/시간 상관이 있으면 cluster/block bootstrap을 고려한다. 학습 자체의 변동까지 평가하려면 재학습도 반복해야 한다.

## 8. Production ML / AI Infrastructure
실제 적용 유형: Kubernetes 서비스 장애 예측. 아래 수치는 교육용 가상 예시다. 최근 10분의 CPU, queue length, error rate로 다음 5분 장애를 예측한다. 동일 서비스의 시간 순서를 보존하고 라벨 확정 지연을 고려한다.

| 후보 | AP | p99 latency | RSS | 처리량(req/s) | 비용/1000건 |
|---|---:|---:|---:|---:|---:|
| 규칙 | 0.18 | 1ms | 15MB | 5000 | 0.002€ |
| Logistic | 0.35 | 3ms | 40MB | 3000 | 0.004€ |
| Boosting | 0.41 | 14ms | 180MB | 800 | 0.012€ |

동일 하드웨어와 동시성에서 측정했다고 가정한다. p99 SLO가 10ms라면 Logistic이 적격 후보 중 AP가 가장 높다. 실제로는 feature 조회 포함 end-to-end latency, 부하별 throughput, peak RSS, 비용 및 오류 비용을 함께 측정해야 한다.

5 outer folds × 4 inner folds × 30 후보 = 600번 학습이며 outer 재학습 5번과 최종 탐색/재학습은 별도다. 한 학습에 GPU 10분이라면 inner 탐색만 100 GPU-hours다. 병렬 실행은 wall-clock을 줄여도 총 GPU-hours를 자동으로 줄이지 않는다. Kubernetes Job으로 fold/trial을 분리하고 CPU/GPU/memory requests와 동시성 한도를 설정한다. 데이터 버전, split manifest, seed, 코드 SHA, 환경, metric을 기록한다. 캐시는 fold와 데이터 버전을 키에 포함해 누수를 방지한다.

배포 승격 조건은 baseline 대비 품질 개선, 허용 가능한 불확실성, latency SLO, 메모리/비용 상한, 주요 slice 회귀 없음이다. Shadow/Canary로 확인하고 Mimir/Grafana 등으로 운영 지표를 관측한다. 라벨 지연 후 실제 품질을 평가하고 drift만으로 자동 승격하지 않는다.

## 9. Active Recall
1. 왜 100개 후보 중 가장 낮은 CV loss를 선택하면 그 점수가 낙관적인가?

<details><summary>답변</summary>

평가 노이즈가 작은 방향으로 우연히 발생한 후보를 선택하기 때문이다. Nested CV는 선택에 쓰이지 않은 outer test로 절차를 평가한다.

</details>

2. 시간 순서 분할만으로 미래 정보 누수를 완전히 방지할 수 있는가?

<details><summary>답변</summary>

아니다. 학습 라벨의 관측 종료 시점, rolling feature의 계산 범위, 전처리 적합 범위도 확인해야 한다.

</details>

3. 5-fold 점수의 표준편차를 sqrt(5)로 나눈 값이 왜 일반적으로 정확한 표준오차가 아닌가?

<details><summary>답변</summary>

학습 집합이 겹쳐 fold 점수 간 공분산이 존재한다. 독립 holdout의 paired bootstrap 등 목적에 맞는 불확실성 추정이 필요하다.

</details>

## 10. References
- [ISL, Chapter 5: Resampling Methods](https://www.statlearning.com/)
- [Stone (1974), Cross-validatory choice and assessment of statistical predictions](https://doi.org/10.1111/j.2517-6161.1974.tb00994.x)
- [Cawley & Talbot (2010), On Over-fitting in Model Selection](https://www.jmlr.org/papers/v11/cawley10a.html)
- [Bengio & Grandvalet (2004), No Unbiased Estimator of the Variance of K-Fold Cross-Validation](https://www.jmlr.org/papers/v5/grandvalet04a.html)
- [Bergstra & Bengio (2012), Random Search for Hyper-Parameter Optimization](https://www.jmlr.org/papers/v13/bergstra12a.html)
- [scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)

다음 회차: #019 — Probability Calibration & Decision Thresholds.
