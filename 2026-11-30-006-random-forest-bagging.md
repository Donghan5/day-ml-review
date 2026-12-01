# Daily ML Review #006 — Random Forest & Bagging

2026-11-30 · 학습 시간 10~15분

## 1. 등장 배경과 핵심 아이디어

Decision Tree는 비선형 관계와 feature interaction을 잘 포착하지만, 데이터가 조금 바뀌면 루트 분기부터 달라지는 높은 분산(Variance)이 문제다. Breiman의 Bagging(1996)은 복원추출한 데이터로 여러 모델을 학습해 평균을 내는 방법이고, Random Forest(2001)는 여기에 분기마다 무작위 feature 후보를 선택하는 전략을 더한다. 목적은 개별 트리의 정확도만 높이는 것이 아니라 트리 사이의 오류 상관관계를 낮추는 것이다.

## 2. 학습 알고리즘과 데이터 가정

표본 n개, feature d개, 트리 B개를 가정한다. 각 트리는 n개의 표본을 복원추출(Bootstrap Sampling)하여 학습한다. 각 노드에서 d개 중 m개 feature를 무작위로 선택하고 그 후보 안에서 Gini 또는 MSE 감소가 최대인 분기를 찾는다. 이를 반복하여 트리를 성장시킨다. 전역 목적 함수를 gradient로 최적화하는 방식은 아니다.

회귀에서는 $\hat f(x)=B^{-1}\sum_{b=1}^B T_b(x)$, 분류에서는 $\hat p_k(x)=B^{-1}\sum_b p_{bk}(x)$를 사용하고 최대 확률 클래스를 선택할 수 있다. 확률 평균과 hard voting은 반드시 같은 결과를 내지는 않는다.

| 데이터 특성 | 판단 |
|---|---|
| 비선형 tabular data, 상호작용 | 적합 |
| 상관된 feature, 잡음 | 강건할 수 있으나 중요도 해석 주의 |
| 매끄러운 선형 관계, 외삽 | 선형 모델이 더 효율적일 수 있음 |
| 고차원 희소 데이터 | 선형 모델과 비교 필요 |

정규성이나 선형성을 요구하지 않으며 보통 scaling도 필요 없다. 다만 일반적인 bootstrap과 검증은 독립적이고 동일한 분포의 표본(i.i.d.)을 전제로 해석한다. 시간·그룹 의존성이 있으면 별도 검증 설계가 필요하다. 결측값과 범주형 처리 방식은 구현에 따라 다르다.

## 3. 분산 감소의 수학

고정 입력 x에서 각 트리 예측의 분산이 $\sigma_T^2$, 서로 다른 트리의 쌍별 상관계수가 $\rho$라고 가정하면,

$$
\operatorname{Var}(\bar T)=\frac{1}{B^2}[B\sigma_T^2+B(B-1)\rho\sigma_T^2]=\sigma_T^2\left(\rho+\frac{1-\rho}{B}\right).
$$

| B | rho=0 | rho=0.1 | rho=0.5 |
|---:|---:|---:|---:|
| 1 | 1 | 1 | 1 |
| 10 | .1 | .19 | .55 |
| 100 | .01 | .109 | .505 |
| 1000 | .001 | .1009 | .5005 |

표는 개별 트리 분산으로 정규화한 이론값이다. 트리 수를 늘려도 양의 상관관계가 만드는 분산 하한은 남는다. feature subsampling은 강한 feature가 모든 트리를 지배하는 현상을 완화한다. 그러나 m이 너무 작으면 개별 트리의 예측력이 떨어질 수 있다. 이 식은 동일 분산·동일 상관을 가정한 설명 모델이며 실제 forest의 bias나 전체 테스트 오차를 직접 보장하지 않는다.

## 4. Bootstrap과 OOB 평가

특정 표본이 한 번도 선택되지 않을 확률은

$$P(\text{OOB})=(1-1/n)^n\to e^{-1}\approx0.368.$$

따라서 한 트리에는 평균 약 63.2%의 서로 다른 원본 표본이 포함되고, 나머지는 Out-of-Bag(OOB) 표본이다. B=100이면 각 표본은 평균 약 36.8개의 자신을 보지 않은 트리로 평가된다. 각 표본 i에 대해 OOB 트리 집합을 $S_i$라 하면 회귀 OOB 예측은 $\hat y_i^{OOB}=|S_i|^{-1}\sum_{b\in S_i}T_b(x_i)$이다. OOB 트리가 없는 표본은 별도 처리해야 한다.

OOB는 효율적인 내부 검증이지만 시간 누수, 그룹 누수, 전체 데이터로 학습한 전처리, 반복적인 모델 선택 편향을 해결하지 않는다. 최종 독립 test set을 대체하지 않는 것이 좋다.

## 5. 연구 심화: strength, correlation, 중요도

Breiman(2001)은 분류 margin을 $mg(X,Y)=P_\Theta(h(X,\Theta)=Y)-\max_{j\ne Y}P_\Theta(h(X,\Theta)=j)$로 정의한다. 이는 무한 forest의 hard-vote 관점이다. 일반화 오류는 margin이 음수인 확률이며, 논문은 양의 평균 margin(strength) s와 적절히 정의된 평균 상관 $\bar\rho$에 대해 $PE^*\le \bar\rho(1-s^2)/s^2$라는 상한을 제시한다. 이 상관은 앞의 회귀 분산 식의 상관과 동일한 정의가 아니다. 핵심은 개별 모델의 강도와 다양성을 동시에 고려해야 한다는 점이다.

MDI(Mean Decrease in Impurity)는 feature별 가중 불순도 감소를 합산하지만 분할 후보가 많은 변수에 편향될 수 있다. Permutation Importance는 검증 데이터에서 feature를 섞기 전후의 점수 차이를 측정한다. 상관된 feature가 서로 대체하면 중요도가 낮게 나타날 수 있고, 어느 방법도 인과성을 증명하지 않는다.

## 6. Model Evaluation

장애 탐지처럼 양성 비율이 낮은 분류에서는 Accuracy만으로 평가하지 않는다.

| 지표 | 수식 및 선택 기준 | 한계 |
|---|---|---|
| Recall | $TP/(TP+FN)$, 장애 누락 | 오탐 무시 |
| Precision | $TP/(TP+FP)$, 경보 신뢰도 | 누락 무시 |
| AP | $\sum_k(R_k-R_{mathrm{prev}})P_k$, 희소 양성의 순위 품질 | 발생률에 민감 |
| Brier | $n^{-1}\sum_i(p_i-y_i)^2$, 확률 품질 | calibration만 측정하지 않음 |
| RMSE | $\sqrt{n^{-1}\sum_i(y_i-\hat y_i)^2}$, 회귀 | 큰 오차에 민감 |

가상 독립 테스트: 장애 100건, 정상 900건. 단일 트리 TP=65, FP=80; forest TP=82, FP=45. 각각 Recall 65%, 82%; Precision 44.8%, 64.6%; F1 0.531, 0.722; Accuracy 88.5%, 93.7%. 항상 정상인 baseline은 Accuracy 90%, Recall 0%다. 이 수치는 실제 실험 결과가 아니다.

동일 split에서 majority, Logistic Regression, 단일 CART, forest를 비교한다. 서버 장애 예측은 미래 시점 test set을 보존하고, 새로운 서버 일반화가 목표라면 그룹 분할도 적용한다. 장애 이후 로그나 미래 집계값은 누수다. 전처리·threshold·calibration은 학습/검증 내부에서 결정한다. 서버 또는 시간 블록 단위 paired bootstrap으로 성능 차이의 신뢰구간을 추정할 수 있다. 오류는 부하 구간, 서버 유형, 장애 종류별로 분석한다.

확률 평균이 자동으로 calibrated probability를 보장하지 않는다. Reliability diagram, Brier, log loss를 확인하고 독립 검증 데이터에서 sigmoid 또는 isotonic calibration을 비교한다. 작은 calibration 데이터에서는 isotonic이 과적합할 수 있다.

## 7. 모델 개선과 대안

| 설정 | 효과 및 trade-off |
|---|---|
| n_estimators | Monte Carlo 변동 감소, 메모리·추론 비용 증가 |
| max_features | 다양성 증가 가능, 너무 작으면 bias 증가 |
| max_depth / min_samples_leaf | 복잡도 및 작은 잎의 불안정성 제어 |
| class_weight | 희소 클래스 강조, 확률 보정 재검토 |
| max_samples | 학습 비용과 다양성 조절 |

OOB 또는 CV 성능이 안정되는 트리 수를 찾고, 깊이와 feature 수를 조정한다. 이는 hyperparameter tuning이지 pretrained model fine-tuning이 아니다. 선형 관계와 외삽에는 Ridge, 단순 설명에는 얕은 CART, 복잡한 tabular 예측에서 더 높은 성능이 필요하면 Gradient Boosting을 비교한다. Forest는 독립적으로 트리를 학습하지만 Boosting은 앞선 모델의 오류를 순차적으로 보완한다.

## 8. Production ML & AI Infrastructure

트리 B개, 평균 경로 길이 h라면 순차 추론은 $O(Bh)$, 저장 공간은 전체 노드 수에 비례한다. 트리 학습은 병렬화하기 쉽지만 데이터 복제, 메모리 대역폭, worker scheduling 비용이 발생한다. 추론 역시 병렬화할 수 있으나 작은 요청에서는 스레드 오버헤드가 더 클 수 있다. 불규칙한 노드 접근은 CPU cache miss와 branch misprediction을 유발한다.

가상 용량 계산: 트리당 2047노드, 노드당 32 bytes, 경로 길이 10 가정.

| 트리 수 | 모델 저장량 (MiB) | 요청당 비교 횟수 |
|---:|---:|---:|
| 100 | 6.25 | 1000 |
| 500 | 31.23 | 5000 |
| 1000 | 62.47 | 10000 |

실제 노드 구조, 클래스별 통계, 런타임 메모리는 제외한 추정이다. 비교 횟수는 latency 자체가 아니다. 배포 시 동일 하드웨어와 batch/concurrency 조건에서 p50/p95/p99 latency, throughput, RSS, CPU 사용량, 요청당 비용을 측정한다. 여러 worker가 모델을 복제하는지도 확인한다. 장애 예측에서는 feature 수집 시간이 모델 추론보다 길 수 있다. 모델·feature schema·threshold·calibration·학습 데이터 버전을 기록하고 배포 전후 회귀 테스트와 drift 모니터링을 수행한다.

## 9. Active Recall

### Q1. 트리 수를 무한히 늘려도 분산이 0이 되지 않을 수 있는 이유는?
<details><summary>답변</summary>
동일 분산과 상관을 가정하면 평균 분산은 sigma²[rho+(1-rho)/B]이며 양의 상관에 따른 하한 rho sigma²가 남는다. feature subsampling은 이 상관을 줄이려는 방법이다.
</details>

### Q2. OOB 평가가 약 36.8%라는 수치는 어디에서 나오며, 시간 데이터에서도 신뢰할 수 있는가?
<details><summary>답변</summary>
특정 표본이 n번 모두 선택되지 않을 확률 (1-1/n)^n의 극한이다. 시간 의존성이 있으면 미래 관측이 학습에 포함될 수 있으므로 시간순 검증이 필요하다.
</details>

### Q3. 어제의 pruning과 오늘의 bagging은 어떻게 다른가? 배포 비용은 어떻게 비교하는가?
<details><summary>답변</summary>
Pruning은 개별 트리 복잡도를 제한하고 bagging은 여러 트리의 평균으로 분산을 낮춘다. 동일 test set의 AP, recall, calibration과 실제 p99 latency, throughput, RSS 및 비용을 비교한다.
</details>

## 10. References

- [Breiman (1996), Bagging Predictors](https://doi.org/10.1007/BF00058655)
- [Breiman (2001), Random Forests](https://doi.org/10.1023/A:1010933404324)
- [An Introduction to Statistical Learning, Chapter 8](https://www.statlearning.com/)
- [Scikit-learn: Ensembles](https://scikit-learn.org/stable/modules/ensemble.html)
- [Scikit-learn: Permutation Importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
- [Scikit-learn: Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html)

다음 회차: Gradient Boosting — Functional Gradient Descent, residual fitting, shrinkage.
