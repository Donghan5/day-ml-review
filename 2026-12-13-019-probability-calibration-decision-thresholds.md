# Daily ML Review #019 — Probability Calibration & Decision Thresholds

2026-12-13 | Model Evaluation | 학습 시간 10~15분

## 1. 왜 확률 보정이 필요한가?

분류기가 장애 확률을 0.9라고 출력한다고 해서 실제 장애 발생률이 90%라는 보장은 없다. 분류 정확도와 확률의 신뢰성은 서로 다른 문제다. 확률 보정(Probability Calibration)은 예측 확률을 관측 빈도와 일치시키는 작업이다. 신용 위험, 의료 위험 예측, 장애 경보처럼 확률을 의사결정에 사용하는 분야에서 특히 중요하다. Platt(1999)는 SVM 점수를 확률로 변환하는 방법을 제시했고, Guo et al.(2017)은 현대 신경망의 과신 문제와 Temperature Scaling의 효과를 연구했다.

간격 반복: #002 Logistic Regression의 sigmoid는 확률 범위를 보장하지만 보정까지 보장하지 않는다. #016 Cross-Entropy는 확률 분포의 품질을 평가하며, #018 Cross-validation은 보정기를 독립 데이터로 평가해야 하는 이유를 설명한다.

## 2. 수학적 정의와 데이터 가정

이진 라벨 $Y\in\{0,1\}$, 예측 확률 $P=f(X)$에 대해 완전한 보정은 다음을 의미한다.

$$
\mathbb E[Y\mid P]=P \quad \text{almost surely}.
$$

예측값 0.8인 표본이 충분히 많다면 그중 약 80%가 양성이어야 한다. 이는 개별 예측의 정답을 보장하지 않는다. 모든 표본에 전체 양성 비율만 출력하는 모델도 보정될 수 있지만 구별 능력(Discrimination)은 없다.

보정 데이터는 운영 환경의 클래스 비율과 조건부 분포를 대표해야 한다. 독립 표본 가정이 깨지는 서버 로그나 반복 사용자 데이터는 그룹 또는 시간 단위로 분할한다. 전체 집단에서 보정되어도 특정 서비스나 하위 집단에서는 오보정될 수 있다.

## 3. Reliability Diagram과 Model Evaluation

다음은 각 구간에 100개씩 존재하는 가상 데이터다.

| 평균 예측 확률 | 실제 양성 비율 | 절대 차이 |
|---:|---:|---:|
| 0.10 | 0.05 | 0.05 |
| 0.30 | 0.20 | 0.10 |
| 0.50 | 0.40 | 0.10 |
| 0.70 | 0.55 | 0.15 |
| 0.90 | 0.70 | 0.20 |

Reliability Diagram은 가로축에 평균 예측 확률, 세로축에 실제 양성 비율을 놓는다. 이상적인 모델은 대각선 위에 있으며, 이 사례는 모든 구간에서 양성 확률을 과대 추정한다.

### ECE (Expected Calibration Error)

$$
ECE=\sum_{b=1}^{B}\frac{n_b}{n}|\bar y_b-\bar p_b|.
$$

위 예제의 ECE는 0.12다. 단, 구간 경계와 개수에 민감하고 구간 내부의 오차 상쇄를 놓칠 수 있다. 표본이 적으면 관측 빈도의 노이즈도 커진다. 다중 클래스에서는 최대 확률과 정답 여부를 비교하는 top-label ECE만으로 클래스별 보정을 판단할 수 없다.

### Brier Score와 NLL

$$
BS=\frac1n\sum_i(p_i-y_i)^2
$$

$$
NLL=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)].
$$

두 지표는 엄밀한 적정 점수 규칙(Strictly Proper Scoring Rules)이다. 실제 조건부 확률이 $q$일 때 Brier의 기대값은 $(p-q)^2+q(1-q)$이므로 $p=q$에서 최소다. NLL 역시 실제 분포와 예측 분포 사이의 KL divergence를 최소화한다. NLL은 틀린 예측에 확률 1을 부여하면 무한대로 발산하므로 안정적인 logit 기반 계산이 중요하다.

| 지표 | 평가 대상 | 한계 |
|---|---|---|
| ECE | 구간별 보정 오차 | 구간 및 표본 수 의존 |
| Brier | 확률 제곱 오차 | 보정과 구별 능력이 함께 반영됨 |
| NLL | 확률 분포 품질 | 극단적인 오답에 민감 |
| ROC-AUC | 양성 점수가 음성보다 높은 순위 확률(동점은 절반) | 확률의 정확성 미반영 |
| AP | Recall 증가량으로 가중한 Precision | 양성 비율 의존 |

## 4. 보정기 학습과 최적화

기본 모델을 고정하고 독립적인 calibration set에서 점수와 라벨을 이용해 보정 함수를 학습한다. 이는 사전학습 모델의 가중치를 업데이트하는 fine-tuning이 아니다.

### Platt Scaling

$$
p'=\sigma(az+b),\qquad \sigma(u)=\frac1{1+e^{-u}}.
$$

원래 점수 $z$에 기울기와 절편을 학습하고 NLL을 최소화한다. 두 파라미터뿐이라 데이터가 적을 때 유용하다. $a>0$이면 순위가 유지되지만 sigmoid 형태로 표현할 수 없는 오보정은 남는다. 완전 분리 상황에서는 규제나 목표값 평활화를 고려한다.

### Temperature Scaling

다중 클래스 logit $z_k$에 양의 스칼라 $T$를 적용한다.

$$
p_k'=\frac{\exp(z_k/T)}{\sum_j\exp(z_j/T)},\qquad T^*=\arg\min_{T>0}NLL(T).
$$

$T>1$이면 분포가 평평해지고 $T<1$이면 날카로워진다. 클래스 순서와 argmax는 유지되므로 top-1 accuracy는 변하지 않는다. 단, 다중 클래스에서 서로 다른 표본의 특정 클래스 확률 순위까지 보존된다는 보장은 없다. 이진 logit 4의 확률은 T=1에서 0.982, T=2에서 0.881, T=4에서 0.731이다. 하나의 온도로 모든 클래스의 편향을 수정할 수는 없다.

### Isotonic Regression

$$
\min_{g:\,\text{nondecreasing}}\sum_i(y_i-g(z_i))^2.
$$

단조 비감소 함수로 확률을 보정한다. PAVA(Pool Adjacent Violators Algorithm)는 단조성을 위반하는 인접 블록을 합쳐 평균을 계산한다. 유연하지만 작은 데이터에서 과적합하기 쉽고 계단형 출력으로 동점이 발생할 수 있다.

| 방법 | 선택 기준 | 추론 비용 |
|---|---|---|
| Platt | 이진 분류, 작은 보정 데이터 | O(1) |
| Temperature | 신경망의 전반적 과신 | O(K), K는 클래스 수 |
| Isotonic | 충분한 데이터, 비선형 단조 오보정 | O(log B), B는 저장된 경계 수 |

## 5. 연구 심화: 보정과 정보의 분해

Murphy의 Brier 분해에서 예측값이 이산적이고 그룹별로 동일하다면

$$
BS=REL-RES+UNC
$$

$$
REL=\sum_b w_b(p_b-o_b)^2,\quad RES=\sum_b w_b(o_b-\bar y)^2,\quad UNC=\bar y(1-\bar y).
$$

REL은 보정 오차, RES는 해상도(Resolution), UNC는 데이터 자체의 불확실성이다. 연속 예측을 임의 구간으로 묶으면 이 식은 구간 평균으로 대체한 예측의 분해이며 원래 Brier와 정확히 같지 않을 수 있다. 상수 확률 모델은 REL을 0으로 만들 수 있지만 RES도 0이다. 좋은 모델은 보정과 해상도를 함께 확보해야 한다.

분포 변화(Distribution Shift)에서는 기존 보정이 유지되지 않을 수 있다. 순수 label shift, 즉 $p(x\mid y)$가 일정하고 양성 사전확률만 $\pi_s$에서 $\pi_t$로 바뀐다면, 원래 확률이 정확한 사후확률이라는 가정 아래

$$
\operatorname{logit}(p_t)=\operatorname{logit}(p_s)+\operatorname{logit}(\pi_t)-\operatorname{logit}(\pi_s).
$$

예를 들어 기존 양성률 1%, 새 양성률 5%, 기존 예측 0.2라면 새 확률은 약 0.566이다. 조건부 분포 자체가 변하면 이 보정은 보장되지 않는다.

## 6. Decision Threshold: 확률을 행동으로 바꾸기

정답 행동의 비용을 0으로 두고 오탐 비용 $C_{FP}$, 미탐 비용 $C_{FN}$이 일정하다면 경보의 기대 비용은 $C_{FP}(1-p)$, 경보하지 않는 비용은 $C_{FN}p$다.

$$
t^*=\frac{C_{FP}}{C_{FP}+C_{FN}}.
$$

미탐 비용이 오탐의 19배라면 threshold는 0.05다. 이 식은 정확한 사후확률과 비용 가정에 의존한다. 운영팀의 경보 처리 용량이 제한되면 top-k 또는 용량 제약 최적화가 더 적절할 수 있다. 보정과 임계값 선택은 별개의 작업이다.

## 7. 검증 설계와 모델 개선

Train → Calibration → Threshold selection → Final test 순으로 분리한다. 데이터가 부족하면 개발 집합에서 cross-fitting으로 out-of-fold 점수를 만들고, 최종 평가 집합은 독립적으로 유지한다. 최종 재학습으로 점수 분포가 변할 수 있으므로 실제 배포 모델에 맞춰 보정기를 적합하거나 검증한다.

비교 baseline은 원본 모델과 상수 양성률 모델이다. 보정 전후 NLL, Brier, ECE, AP 및 운영 비용을 같은 test set에서 비교한다. 서비스별 reliability diagram과 false negative를 확인하고, 독립 표본이면 paired bootstrap, 시간 의존성이 있으면 block bootstrap으로 차이의 불확실성을 추정한다. 보정 구간의 양성 수가 적으면 Wilson interval 등으로 빈도 불확실성을 표시한다.

과적합 방지를 위해 작은 보정 데이터에서는 Platt 또는 Temperature Scaling부터 시작한다. 보정으로 순위 품질이 개선되지 않는다면 feature, 라벨 품질, 기본 모델의 규제 강도 및 hyperparameter tuning을 검토한다. 사전학습 신경망을 fine-tuning했다면 logit 분포가 달라질 수 있으므로 보정기를 다시 평가한다.

## 8. Production ML / AI Infrastructure

실제 적용 분야: Kubernetes 서비스 장애 위험 경보. 아래는 교육용 가상 벤치마크이며 실측이 아니다.

| 지표 | 원본 | Platt 보정 |
|---|---:|---:|
| ROC-AUC | 0.88 | 0.88 |
| NLL | 0.19 | 0.15 |
| Brier | 0.052 | 0.044 |
| ECE | 0.09 | 0.025 |
| p99 latency | 3.00 ms | 3.02 ms |
| Throughput | 3000 req/s | 2980 req/s |

순위가 동일해도 확률 품질이 좋아질 수 있다. Platt의 FP32 파라미터 두 개는 8바이트이지만 실제 프로세스 메모리와 직렬화 비용은 별도다. CPU 연산, 네트워크, feature 조회를 포함한 end-to-end latency와 동일 부하에서의 처리량을 측정해야 한다. 인스턴스 시간당 비용이 0.36유로이고 지속 처리량이 3000 req/s라면 순수 인스턴스 비용은 백만 요청당 약 0.033유로다. 유휴 시간, 저장소, 네트워크 비용은 제외된다.

배포 흐름: Feature → Base model logits → Calibrator → Decision policy → Alert. 모델, 보정기, threshold, 데이터 버전을 하나의 배포 manifest로 관리한다. Mimir/Grafana에는 확률 구간별 예측 수, 확률 합계, 라벨 도착 후 양성 수, 경보량, p99 latency를 집계한다. 라벨 지연과 누락을 별도로 추적하고 동일한 예측 시점의 라벨을 연결해야 한다. 입력 drift만으로 calibration drift를 확정할 수 없다. 새 보정기는 shadow 평가 후 승격하며 기본 모델 변경 없이 보정기만 롤백할 수 있게 설계한다.

## 9. Active Recall

1. ROC-AUC가 그대로인데 NLL이 개선될 수 있는 이유는?

<details><summary>답변</summary>

ROC-AUC는 순위에 의존하지만 NLL은 확률값 자체에 의존한다. 엄격히 증가하는 이진 보정 함수는 순위를 유지하면서 실제 빈도에 가까운 확률을 만들 수 있다.

</details>

2. Temperature Scaling에서 T를 증가시키면 어떤 변화가 발생하는가?

<details><summary>답변</summary>

Logit 차이가 작아져 softmax 분포가 균등분포 방향으로 이동한다. 양의 T는 클래스 순서를 유지하므로 argmax는 동일하다. 다만 최적 T는 독립 보정 데이터에서 NLL로 결정해야 한다.

</details>

3. 운영 환경에서 양성률이 바뀌면 기존 threshold를 그대로 사용해도 되는가?

<details><summary>답변</summary>

정확한 사후확률과 동일한 비용 구조가 유지되면 비용 기반 threshold 자체는 유지할 수 있다. 그러나 양성률 변화로 기존 확률이 오보정될 수 있으므로 확률 보정과 비용 및 경보 용량을 다시 검증해야 한다.

</details>

## 10. References

- [Guo et al. (2017), On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
- [Niculescu-Mizil & Caruana (2005), Predicting Good Probabilities with Supervised Learning](https://doi.org/10.1145/1102351.1102430)
- [Murphy (1973), A New Vector Partition of the Probability Score](https://doi.org/10.1175/1520-0450(1973)012%3C0595:ANVPOT%3E2.0.CO;2)
- [scikit-learn — Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [Gneiting & Raftery (2007), Strictly Proper Scoring Rules](https://doi.org/10.1198/016214506000001437)

다음 회차 제안: #020 Multilayer Perceptron & Universal Approximation.
