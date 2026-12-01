# Daily ML Review #005 — Decision Trees
2026-11-29 · 10–15분

## 1. 배경과 데이터
ID3(Quinlan, 1986)는 정보 이득으로 분류 규칙을 학습했고, CART(Breiman 등, 1984)는 이진 분할을 통해 분류와 회귀를 통합했다. 선형 모델과 달리 트리는 입력 공간을 재귀적으로 분할하고 각 영역에서 상수 예측을 한다. 조건부 평균이나 log-odds의 선형성을 가정하지 않으며, 비선형 관계와 변수 간 상호작용이 있는 표형 데이터에 적합하다. 다만 축에 평행한 경계가 기본이며, 독립 표본 가정은 일반적인 검증과 통계적 해석에 중요하다. 범주형 변수와 결측값 지원은 구현마다 다르다. 단조 스케일 변환은 이상적인 순서 기반 분할을 유지하므로 표준화는 보통 필요 없다.

## 2. 수학적 구조
영역 $R_m$과 잎 예측값 $c_m$에 대해

$$f(x)=\sum_{m=1}^M c_m\mathbf 1(x\in R_m).$$

회귀의 제곱오차 최적 잎 값은 평균, 절대오차 최적 잎 값은 중앙값이다. 분류에서는 잎의 클래스 빈도를 확률로 사용하고 동일 오류 비용이라면 최빈 클래스를 예측한다.

노드의 클래스 비율을 $p_k$라 하면

$$H(p)=-\sum_k p_k\log_2 p_k,\qquad G(p)=1-\sum_k p_k^2.$$

$0\log 0=0$으로 정의한다. Entropy는 불확실성, Gini는 해당 분포에서 독립적으로 뽑은 두 클래스가 다를 확률이다. 이진 균등 분포에서 각각 1 bit와 0.5, 순수 노드에서는 0이다.

분할 후보 $(j,t)$는 $x_j\le t$와 그 여집합을 만든다. 불순도 감소량은

$$\Delta I=I(P)-\frac{n_L}{n_P}I(L)-\frac{n_R}{n_P}I(R).$$

가상 서버 장애 데이터 100건(장애 20, 정상 80)을 분할해 보자.

| 노드 | 장애 | 정상 | Gini |
|---|---:|---:|---:|
| 부모 | 20 | 80 | 0.32 |
| 높은 오류율 | 15 | 5 | 0.375 |
| 낮은 오류율 | 5 | 75 | 0.1171875 |

가중 자식 Gini는 0.16875, 감소량은 0.15125다. Entropy는 부모 약 0.7219 bit, 가중 자식 약 0.4321 bit, 정보 이득 약 0.2898 bit다. 높은 오류율 노드의 불순도가 부모보다 높더라도 전체 가중 불순도는 감소한다.

## 3. 학습과 최적화
CART는 각 노드에서 가능한 변수와 임계값을 비교하고 가장 큰 불순도 감소를 선택하는 탐욕적 최적화(Greedy Optimization)를 수행한다. 전체 트리의 전역 최적해를 보장하지 않는다. XOR처럼 각 변수의 단독 분할 이득이 0이어도 두 단계 분할은 완벽할 수 있다. 양의 이득만 허용하는 알고리즘은 이를 놓칠 수 있다. 회귀에서는 분할 후 잔차 제곱합을 최소화한다. 정렬 기반 구현의 단일 노드 후보 탐색은 대략 $O(dn\log n)$이며 정렬 후 누적 통계로 후보를 선형 순회할 수 있다. 전체 학습 비용은 깊이, 정렬 재사용, 구현에 의존한다.

## 4. 정규화와 연구 심화
최대 깊이(max_depth), 최소 잎 표본(min_samples_leaf), 최소 불순도 감소는 사전 가지치기(Pre-pruning)다. CART의 비용 복잡도 가지치기(Cost-complexity Pruning)는

$$R_\alpha(T)=R(T)+\alpha|\mathrm{Leaves}(T)|.$$

$R(T)$는 잎의 가중 경험적 손실이다. 하위 트리 $T_t$를 잎 하나로 바꾸는 유효 패널티는

$$g(t)=\frac{R(t)-R(T_t)}{|\mathrm{Leaves}(T_t)|-1}.$$

가장 작은 값을 가진 가지부터 제거하는 weakest-link pruning으로 후보 트리 경로를 만들고 검증 데이터에서 alpha를 선택한다. 이전 회차 Lasso가 계수 복잡도를 제어했다면 여기서는 잎 개수를 제어한다. 깊은 트리는 높은 분산을 보이기 쉽다.

Entropy 기반 분할의 정보 이득은 노드 내부에서 클래스 Y와 분할 지표 B 사이의 경험적 상호정보량 $I(Y;B)=H(Y)-H(Y|B)$이다. 후보가 많을수록 우연히 큰 이득을 얻을 가능성이 커지므로 훈련 이득 자체를 일반화 증거로 보면 안 된다. 고유 ID 같은 변수를 제거하고 최소 잎 크기와 독립 검증을 사용한다. 트리의 변수 중요도(MDI)는 후보 분할이 많은 변수에 편향될 수 있으며, 검증 데이터의 permutation importance도 상관 변수에서는 해석에 주의해야 한다.

## 5. Model Evaluation
| 지표 | 수식 | 선택 근거와 한계 |
|---|---|---|
| Recall | $TP/(TP+FN)$ | 장애 누락 평가, 오탐 미반영 |
| Precision | $TP/(TP+FP)$ | 경보 신뢰도, 누락 미반영 |
| F1 | $2PR/(P+R)$ | 두 지표 균형, 비용 차이 미반영 |
| AP | $\sum_k(R_k-R_{k-1})P_k$ | 희소 장애 순위 평가, 발생률에 민감 |
| Brier | $n^{-1}\sum_i(p_i-y_i)^2$ | 확률 품질, 구분 능력도 반영 |
| RMSE | $\sqrt{n^{-1}\sum_i(y_i-\hat y_i)^2}$ | 회귀 큰 오류에 민감 |

가상 분할의 두 잎을 0.5 기준으로 분류하면 TP=15, FP=5, FN=5, TN=75: Accuracy 90%, Precision 75%, Recall 75%, F1 0.75. 다수 클래스 baseline은 Accuracy 80%, Recall 0%. 이는 훈련 예시일 뿐 테스트 성능이 아니다. 잎의 확률은 0.75와 0.0625이며 작은 잎에서는 불안정하다. 별도 검증 데이터에서 calibration과 threshold를 선택한다. Laplace smoothing $(n_k+1)/(n_{leaf}+K)$도 비교할 수 있다.

서버 장애 예측은 시간순 분할, 필요하면 서버 그룹 분할을 적용한다. 미래 로그나 장애 이후 수집된 정보를 feature로 사용하지 않는다. 전처리와 pruning 선택은 훈련/검증 내부에서만 수행하고 테스트는 마지막에 사용한다. Logistic Regression과 동일 분할에서 AP, Recall, Brier를 비교한다. 깊이에 따른 train-validation gap, 부하 구간별 오류, 희소 클래스의 잎 표본 수를 확인한다. 모델 차이는 시간 블록 또는 서버 단위 paired bootstrap으로 불확실성을 추정할 수 있다.

## 6. 모델 개선과 선택
| 상황 | 선택 |
|---|---|
| 선형 log-odds, 안정적인 확률 | Logistic Regression |
| 설명 가능한 소수의 분기 규칙 | 얕은 Decision Tree |
| 단일 트리의 높은 분산 | Random Forest |
| 복잡한 표형 데이터 예측 | Gradient Boosting |
| 대각선 경계 또는 매끄러운 외삽 | 선형 모델, GAM 등 |

트리는 훈련 범위 밖 회귀에서 상수 잎 예측을 하므로 선형 추세를 외삽하기 어렵다. 깊이와 pruning 조절은 hyperparameter tuning이지 pretrained fine-tuning이 아니다. 단일 트리의 불안정성을 줄이는 Bagging은 다음 회차에서 다룬다.

## 7. Production ML & AI Infrastructure
추론은 루트에서 잎까지 비교를 반복하므로 깊이 h에서 $O(h)$, 저장 공간은 노드 수 N에 대해 $O(N)$이다. 완전 이진 트리 깊이 10(루트 깊이 0)의 최대 노드는 2047개다. 노드당 32바이트라는 가상 저장 구조에서는 65,504바이트(약 64 KiB)이며 실제 라이브러리의 메모리와는 다르다. 트리 추론은 분기 예측 실패와 불규칙 메모리 접근 때문에 FLOPs만으로 latency를 판단하기 어렵다. 얕은 트리는 CPU 추론에 적합할 수 있지만 실제 p50/p95/p99 latency, throughput, RSS, 요청당 비용을 동일 하드웨어와 배치 조건에서 측정해야 한다. 서버 장애 탐지에서는 feature 수집 지연과 경보 비용도 포함한다. 모델과 feature schema, 결측 처리, threshold를 버전 관리하고 배포 전후 고정 테스트셋과 운영 drift, recall, calibration을 확인한다.

## 8. Active Recall
### Q1. Gini와 Entropy는 무엇을 측정하며 왜 자식 노드에 표본 수 가중치를 적용하는가?
<details><summary>답변</summary>
Gini는 독립적인 두 클래스 표본이 다를 확률이고 Entropy는 평균 정보량이다. 가중치를 적용해야 임의의 부모 표본이 분할 후 경험하는 평균 불확실성을 계산할 수 있다.
</details>

### Q2. Lasso와 CART pruning의 공통점과 차이는?
<details><summary>답변</summary>
둘 다 경험적 손실에 복잡도 패널티를 더한다. Lasso는 계수의 L1 norm을, CART는 잎 개수를 제어한다. 트리 구조 탐색은 일반적으로 비볼록 조합 최적화이며 Lasso의 볼록 문제와 다르다.
</details>

### Q3. 장애 탐지 트리의 훈련 정확도가 100%라면 어떻게 검증할 것인가?
<details><summary>답변</summary>
시간순 독립 검증에서 Logistic Regression 및 다수 클래스 baseline과 비교하고 AP, Recall, Brier, 오류 구간을 확인한다. 깊이와 최소 잎 크기 및 pruning을 조정하고 미래 정보 누수를 검사한다. 최종 테스트 및 실제 운영 latency와 경보 비용도 확인한다.
</details>

## 9. References
- [Quinlan (1986), Induction of Decision Trees](https://doi.org/10.1007/BF00116251)
- [Breiman et al. (1984), Classification and Regression Trees](https://doi.org/10.1201/9781315139470)
- [An Introduction to Statistical Learning, Chapter 8](https://www.statlearning.com/)
- [Scikit-learn: Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [Scikit-learn: Cost Complexity Pruning](https://scikit-learn.org/stable/auto_examples/tree/plot_cost_complexity_pruning.html)
- [Strobl et al. (2007), Bias in Random Forest Variable Importance Measures](https://doi.org/10.1186/1471-2105-8-25)

다음 회차: Random Forest — Bagging, Bootstrap, OOB Error, 트리 간 상관관계와 분산 감소.
