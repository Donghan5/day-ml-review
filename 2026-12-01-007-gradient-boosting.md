# Daily ML Review #007 — Gradient Boosting
2026-12-01 · 10~15분 · Ensemble Learning

## 1. 등장 배경과 데이터
Random Forest는 독립적인 트리를 평균하여 분산을 줄인다. Gradient Boosting은 현재 모델이 놓친 패턴을 다음 모델이 학습하는 순차적 가법 모델이다. Friedman(2001)은 이를 함수 공간의 경사하강법으로 정식화했다. 비선형 tabular data, 임계값, feature interaction에 적합하며 정규분포나 선형성을 요구하지 않는다. 다만 학습과 운영 분포의 관계, 표본 의존성, 손실 함수의 적합성은 중요하다. 매끄러운 외삽이나 고차원 희소 데이터에서는 선형 모델도 비교해야 한다.

## 2. Functional Gradient Descent
경험적 위험 $R(F)=\sum_i L(y_i,F(x_i))$를 최소화한다. 초기 상수는 $F_0=\arg\min_c\sum_i L(y_i,c)$이다. 단계 m에서 pseudo-residual을 계산한다.

$$r_{im}=-\left.\frac{\partial L(y_i,z)}{\partial z}\right|_{z=F_{m-1}(x_i)}$$

트리 $h_m$을 이 값에 적합시키고 $\gamma_m=\arg\min_\gamma\sum_i L(y_i,F_{m-1}(x_i)+\gamma h_m(x_i))$를 구한다. 업데이트는 다음과 같다.

$$F_m(x)=F_{m-1}(x)+\eta\gamma_m h_m(x)$$

실제 tree boosting에서는 잎마다 별도의 최적 업데이트를 구할 수 있다. 함수 공간에서 각 학습 표본의 예측값을 좌표처럼 생각하면 음의 gradient는 손실을 줄이는 방향이다. 트리는 그 방향을 새로운 입력에도 적용 가능한 함수로 근사한다. 전역 최적 트리 구조를 보장하지는 않는다.

## 3. 제곱오차와 계산 예시
$L=\frac12(y-F)^2$이면 $r=y-F$이다. 초기 평균 20, 관측값 [10,20,30], 학습률 0.5, 트리가 잔차를 정확히 적합한다고 가정한다.

| 단계 | 예측 | 잔차 | MSE |
|---|---|---|---:|
| 0 | 20,20,20 | -10,0,10 | 66.667 |
| 1 | 15,20,25 | -5,0,5 | 16.667 |
| 2 | 12.5,20,27.5 | -2.5,0,2.5 | 4.167 |

이 예시에서 잔차는 매 단계 절반으로 감소한다. 실제 검증 오차도 감소한다는 보장은 없다. 일반적인 손실에서는 잔차 자체가 아니라 음의 gradient를 적합한다.

## 4. 이진 분류와 Logistic Loss
$F$를 logit으로 두고 $p=\sigma(F)$, $L=-y\log p-(1-y)\log(1-p)$로 정의하면 $\partial L/\partial F=p-y$, $\partial^2 L/\partial F^2=p(1-p)$이다. 따라서 pseudo-residual은 $y-p$이다. 실제 장애인데 확률 0.1을 예측했다면 +0.9, 정상인데 0.8을 예측했다면 -0.8이다. 트리는 확률이 아닌 logit 업데이트를 학습한다. 초기 logit은 클래스 발생률 $\pi$에 대해 $\log(\pi/(1-\pi))$이다(두 클래스가 모두 존재할 때).

## 5. 연구 심화: XGBoost의 2차 근사
Chen & Guestrin(2016)은 정규화된 트리 목적 함수를 사용한다. $g_i$와 $h_i$를 현재 예측에 대한 손실의 1차 및 2차 미분이라 하자. 잎 j의 출력 $w_j$, 표본 집합 $I_j$, 잎 수 T에 대해 $G_j=\sum_{i\in I_j}g_i$, $H_j=\sum_{i\in I_j}h_i$이다.

$$\tilde R=\sum_j[G_jw_j+\tfrac12(H_j+\lambda)w_j^2]+\gamma T$$

미분을 0으로 두면 $w_j^*=-G_j/(H_j+\lambda)$이다(분모 양수). 분할 이득은

$$Gain=\tfrac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma$$

예를 들어 $G_L=-4,G_R=4,H_L=H_R=2,\lambda=1,\gamma=0.5$이면 잎 출력은 각각 4/3, -4/3이고 gain은 약 4.833이다. Hessian은 국소 곡률을 반영하며 lambda는 잎 출력, gamma는 구조 복잡도를 제한한다. 이 식은 L1 패널티를 제외한 형태다. 2차 근사는 원래 손실의 전역 최적화를 보장하지 않는다.

## 6. 모델 개선 및 대안
| 설정 | 역할 |
|---|---|
| learning_rate | 업데이트 축소(shrinkage); 작으면 더 많은 트리가 필요할 수 있음 |
| n_estimators | boosting 단계 수; early stopping과 함께 선택 |
| max_depth / num_leaves | interaction과 구조 복잡도 제어 |
| subsample / colsample | 무작위화로 과적합 완화 가능 |
| lambda / gamma (XGBoost) | 잎 가중치와 분할 정규화 |

Random Forest는 병렬 학습과 안정적인 baseline에 유리하고, boosting은 복잡한 tabular 관계에서 강력하지만 잡음과 튜닝에 민감할 수 있다. LightGBM은 histogram 기반 분할과 leaf-wise 성장으로 효율을 높이지만 작은 데이터에서 잎 수 제한이 중요하다. CatBoost는 범주형 데이터와 ordered boosting을 고려할 때 비교할 만하다. 이는 hyperparameter tuning이지 pretrained model fine-tuning이 아니다.

## 7. Model Evaluation
서버 장애를 다음 30분 안에 예측한다고 가정한다. 실제 사례에 적용 가능한 설계이며 아래 숫자는 가상이다. 장애 100건, 정상 900건인 독립 test set에서 다음 결과를 얻었다고 하자.

| 모델 | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0 | 0 | 100 | 900 | 정의 불가 | 0 | 0 |
| Random Forest | 82 | 45 | 18 | 855 | .646 | .82 | .722 |
| Gradient Boosting | 88 | 35 | 12 | 865 | .715 | .88 | .789 |

$P=TP/(TP+FP)$, $R=TP/(TP+FN)$, $F1=2TP/(2TP+FP+FN)$이다. F1은 오류 비용을 직접 반영하지 않는다. AP는 $\sum_k(R_k-R_{k-1})P_k$로 순위 품질을 평가하며 발생률에 민감하다. Log Loss는 확신한 오답을 강하게 벌하고 Brier Score $n^{-1}\sum_i(p_i-y_i)^2$는 확률 품질을 평가하지만 calibration만 분리해 측정하지는 않는다. 회귀에서는 RMSE와 MAE를 비교한다.

시간순 train/validation/test 분할을 사용하고 30분 예측 구간이 경계를 넘어 누수되지 않도록 한다. 신규 서버 일반화가 목적이면 group holdout도 적용한다. Logistic Regression, 단일 트리, Random Forest를 동일 split으로 비교한다. Validation에서 early stopping과 threshold를 선택하고 test는 마지막에 사용한다. 서버/시간 블록 단위 paired bootstrap으로 성능 차이의 불확실성을 추정한다. 장애 유형과 부하 구간별 FN/FP를 분석하고 reliability diagram으로 calibration을 확인한다. 필요하면 독립 검증 데이터에서 sigmoid 또는 isotonic calibration을 적용한다.

오탐 비용 1, 누락 비용 10이라는 가정에서 RF 비용은 225, boosting은 155이다. 잘 보정된 확률과 일정한 비용이라면 최적 임계값은 $C_{FP}/(C_{FP}+C_{FN})=1/11$이다. 실제 운영에서는 경보 용량과 비용 변동도 고려한다.

## 8. Production ML / AI Infrastructure
B개 트리의 평균 경로 길이 h라면 추론 work는 $O(Bh)$, 저장 공간은 전체 노드 수에 비례한다. 500개 깊이 6의 완전 이진 트리, 노드당 32 bytes 가정 시 63,500개 노드, 약 1.94 MiB, 요청당 최대 3,000회 비교다. 실제 RSS와 직렬화 크기는 다르다. 학습 단계는 이전 예측에 의존해 순차적이지만 단계 내부 histogram 계산은 병렬화 가능하다. 학습 완료 후 추론 트리는 독립 평가 후 합산할 수 있다. Histogram은 연속값을 bin으로 양자화해 후보 탐색과 메모리 비용을 줄이는 대신 분할 정밀도를 제한한다. GPU는 대규모 학습에서 유리할 수 있으나 작은 온라인 요청은 CPU가 더 효율적일 수 있다.

동일 하드웨어와 동시성에서 p50/p95/p99 latency, throughput, RSS, CPU/GPU 사용량, 요청당 비용을 측정한다. Feature retrieval도 포함한 end-to-end latency를 별도 측정한다. 모델·feature schema·binning/전처리·threshold·calibration을 버전 관리하고 배포 전후 동일 golden dataset으로 회귀 테스트한다. 운영 중 입력 drift와 지연된 실제 장애 라벨로 recall 및 calibration을 추적한다.

## 9. Active Recall
<details><summary>Q1. 제곱오차와 logistic loss의 pseudo-residual은 왜 다른가?</summary>
제곱오차의 음의 미분은 y-F이고 logistic loss의 logit에 대한 음의 미분은 y-p이다. 두 경우 모두 손실을 줄이는 방향이지만 후자는 logit 공간에서 업데이트한다.
</details>
<details><summary>Q2. Random Forest와 boosting의 병렬화 및 일반화 차이는?</summary>
RF는 독립 트리 평균으로 분산을 줄이고 학습을 병렬화한다. Boosting은 이전 모델의 gradient에 의존하므로 단계 간 학습이 순차적이며 shrinkage와 early stopping이 중요하다. 추론은 두 모델 모두 트리별 병렬화가 가능하다.
</details>
<details><summary>Q3. XGBoost에서 lambda와 gamma의 역할은?</summary>
lambda는 잎 출력의 L2 패널티로 최적 가중치의 분모를 증가시키며 gamma는 잎 추가 비용으로 분할을 억제한다. 둘 다 일반화와 모델 크기에 영향을 준다.
</details>

## 10. References
- [Friedman (2001), Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451)
- [Chen & Guestrin (2016), XGBoost](https://arxiv.org/abs/1603.02754)
- [Ke et al. (2017), LightGBM](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- [Scikit-learn — Gradient Boosting](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting)
- [XGBoost — Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)

다음 회차: XGBoost & LightGBM — histogram, split finding, sparsity, leaf-wise growth.
