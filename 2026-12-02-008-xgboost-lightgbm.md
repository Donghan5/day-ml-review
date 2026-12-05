# Daily ML Review #008 — XGBoost & LightGBM

2026-12-02 · 학습 시간 10~15분

## 1. 등장 배경: 같은 목적 함수, 다른 시스템

어제 Gradient Boosting에서 함수 공간의 최적화와 2차 Taylor 근사를 배웠다. 오늘의 질문은 **동일한 Gradient 통계를 이용하면서 어떻게 학습 비용을 줄이는가?**이다. XGBoost(2016)는 정규화된 트리 부스팅과 희소 데이터 처리, 캐시 친화적 설계를 결합했고, LightGBM(2017)은 histogram, GOSS, EFB 등을 통해 대규모 학습의 효율을 높였다. 두 라이브러리 모두 발전해 왔으므로 원본 논문의 특징과 현재 구현의 기본값을 구분해야 한다.

## 2. 수학적 복습과 데이터 가정

각 표본의 현재 예측에 대한 손실의 1차 미분을 $g_i$, 2차 미분을 $h_i$라고 하자. XGBoost의 L2 정규화된 근사 목적 함수에서 노드의 통계는 $G=\sum_i g_i$, $H=\sum_i h_i$이고 최적 잎 가중치는 $w^*=-G/(H+\lambda)$이다. 분할 이득은 다음과 같다.

$$
\mathrm{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma
$$

핵심은 분할 후보마다 개별 표본의 손실을 다시 계산하지 않고 Gradient와 Hessian의 합을 이용한다는 점이다. LightGBM도 유사한 2차 통계를 이용한다. 위 식은 XGBoost의 L1 패널티를 제외한 형태이며 구현별 이득의 스케일은 다를 수 있다.

비선형 표형 데이터(tabular data), 임계값 효과, 상호작용, 서로 다른 단위의 특성에 적합하다. 입력의 정규성이나 선형성을 요구하지 않지만 학습·운영 분포의 유사성과 적절한 손실 함수가 중요하다. 시간·그룹 의존성이 있으면 검증에 반영해야 한다. 트리 모델은 학습 범위 밖 외삽에 취약하며 고차원 희소 텍스트에서는 선형 모델도 강력한 대안이다.

## 3. Exact Split vs Histogram Split

Exact split은 정렬된 특성값 사이의 후보 경계를 탐색한다. Histogram split은 연속값을 K개의 구간(bin)으로 양자화하고 각 구간에 Gradient/Hessian 합을 저장한다.

| Bin | G | H | 누적 G | 누적 H |
|---|---:|---:|---:|---:|
| 1 | -3 | 2 | -3 | 2 |
| 2 | -1 | 2 | -4 | 4 |
| 3 | 2 | 2 | -2 | 6 |
| 4 | 2 | 2 | 0 | 8 |

$\lambda=1,\gamma=0$이면 bin 2 뒤의 분할 이득은 $\frac12(16/5+16/5)=3.2$이다. bin 1 뒤는 $\frac12(9/3+9/7)\approx2.143$이다. 이 예에서는 bin 2 뒤가 최적이다. 후보 경계가 줄어드는 대신 bin 내부의 최적 경계를 놓칠 수 있다.

노드에 n개 표본, d개 특성이 있고 각 특성에 최대 K개 bin이 있다면 단순한 dense 구현의 histogram 구축은 $O(nd)$, 구축 이후 분할 후보 스캔은 $O(dK)$이다. 이는 전체 학습 복잡도가 아니다. 초기 bin 생성, 노드 수, 데이터 분할, 희소성 및 병렬화가 추가 비용을 결정한다.

Histogram subtraction: 부모 histogram에서 한 자식 histogram을 빼면 다른 자식 histogram을 얻는다. 작은 자식만 직접 구축하면 큰 자식의 표본을 다시 읽지 않아도 된다.

## 4. Tree Growth: Level-wise vs Leaf-wise

| 전략 | 선택 기준 | 장점 | 한계 |
|---|---|---|---|
| Depth-wise | 얕은 깊이의 노드 우선 | 깊이 제어, 균형 잡힌 성장 경향 | 낮은 이득의 노드도 탐색 가능 |
| Leaf-wise | 현재 가장 큰 분할 이득 | 동일 잎 수에서 손실 감소에 유리할 수 있음 | 깊고 불균형한 경로, 과적합 가능 |

예를 들어 왼쪽 잎의 gain이 8, 오른쪽이 2이고 왼쪽을 분할한 뒤 새 잎의 gain이 6이라면 leaf-wise는 다시 왼쪽 하위 잎을 선택할 수 있다. Depth-wise는 더 얕은 오른쪽 후보를 우선한다. XGBoost는 `depthwise`와 `lossguide`를 지원하며 LightGBM은 leaf-wise 성장을 사용한다. 동일한 `max_depth`만으로 두 모델의 복잡도를 공정하게 맞출 수 없다. 잎 수와 실제 노드 수도 비교해야 한다.

## 5. 논문 심화: GOSS와 EFB

Gradient-based One-Side Sampling(GOSS)은 큰 절댓값 Gradient를 가진 표본을 모두 유지하고 작은 Gradient 집합에서 일부를 무작위 추출한다. 전체 N개 중 상위 aN개와 나머지에서 bN개를 선택한다면 작은 Gradient 표본의 가중치는 $(1-a)/b$이다. 예를 들어 a=0.2, b=0.1이면 전체 30%를 사용하고 작은 Gradient 표본에는 8배 가중치를 적용한다. 이는 작은 Gradient 집합의 합을 기대값에서 복원하는 역확률 가중치이며 비선형 분할 이득 자체가 불편 추정량이라는 뜻은 아니다. 큰 Gradient가 잡음이나 잘못된 라벨에서 비롯될 수도 있다. GOSS는 LightGBM에서 선택 가능한 전략이지 항상 기본 적용되는 것은 아니다.

Exclusive Feature Bundling(EFB)은 동시에 nonzero가 되는 일이 드문 희소 특성들을 서로 겹치지 않는 bin 범위로 묶는다. 예를 들어 상호 배타적인 one-hot 특성 A, B의 활성 bin을 각각 1, 2로 인코딩하면 0(둘 다 비활성), 1(A), 2(B)로 표현할 수 있다. 충돌이 많으면 정보 손실 위험이 커진다. 논문은 번들링을 그래프 색칠 문제와 연결하고 탐욕적 근사 알고리즘을 사용한다.

XGBoost의 sparsity-aware split은 결측 또는 희소 항목을 어느 자식으로 보낼지 학습한다. 실제 0과 결측값의 의미는 데이터 표현 및 라이브러리 설정에 따라 다르므로 학습과 서빙에서 일치시켜야 한다.

## 6. AI Infrastructure: 메모리와 병렬화

100만 행, 100개 dense 특성을 float32로 저장하면 원시 값만 400 MB이다. 특성당 최대 256개 코드로 uint8 표현이 가능하다고 가정하면 100 MB이다. 실제 라이브러리는 결측 코드, 메타데이터, 인덱스, 압축 및 작업 버퍼 때문에 이 수치와 다르다.

Gradient/Hessian을 각각 float64로 저장하는 가상의 histogram은 100 × 256 × 16 = 409,600 bytes(400 KiB)이다. 활성 노드 및 스레드별 버퍼가 늘면 메모리도 증가한다. 작은 bin 수는 캐시 지역성(cache locality)과 메모리 대역폭에 유리할 수 있지만 분할 정밀도를 떨어뜨린다.

Boosting 단계 간에는 의존성이 있으나 단계 내부의 histogram 구축과 집계는 병렬화할 수 있다. 분산 학습에서 worker별 histogram을 합치는 collective communication은 병목이 될 수 있다. GPU 역시 데이터 크기, 전송 비용, bin 수, 메모리 용량에 따라 이점이 달라진다.

추론 작업량은 트리 수 B, 평균 경로 길이 h에 대해 O(Bh)이다. Leaf-wise의 긴 경로는 tail latency에 영향을 줄 수 있다. 작은 요청에서는 스레드 동기화 비용이 병렬화 이득보다 클 수 있다.

## 7. Model Evaluation: 서버 장애 예측

다음 30분의 장애 여부를 예측하는 가상의 사례다. 시간순 train/validation/test 분할을 사용하고 라벨 관측 구간이 경계를 넘지 않도록 purge한다. 신규 서버 일반화가 목적이면 서버 단위 holdout도 적용한다. bin 생성과 전처리는 학습 데이터에서만 적합한다.

| 모델 | AP | Recall | p99 추론 | Peak 학습 RAM |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.48 | 0.70 | 0.2 ms | 0.5 GB |
| Random Forest | 0.67 | 0.82 | 4.5 ms | 3.0 GB |
| XGBoost | 0.76 | 0.88 | 2.8 ms | 2.4 GB |
| LightGBM | 0.75 | 0.87 | 2.1 ms | 1.6 GB |

위 숫자는 설명용 가상 값이며 실제 벤치마크가 아니다. Recall은 동일한 precision 목표에서 validation으로 선택한 threshold를 test에 적용했다고 가정한다. 실제 precision도 보고해야 한다.

- $AP=\sum_k(R_k-R_{k-1})P_k$: 희소 장애의 순위 품질. 발생률에 민감하다.
- $Recall=TP/(TP+FN)$: 장애 누락 비율의 보완 지표. 오탐 비용은 반영하지 않는다.
- $Brier=\frac1n\sum_i(p_i-y_i)^2$: 확률 예측 품질. calibration만 분리하지는 않는다.

Majority baseline은 장애 recall이 0이다. 동일 분할, 동일 탐색 시간 예산으로 모델을 비교하고 서버 또는 시간 블록 단위 paired bootstrap으로 AP 차이의 불확실성을 추정한다. 0.01 차이만으로 우열을 확정하지 않는다. 오류는 장애 종류·서버 유형·부하별로 분석한다. Reliability diagram과 Brier score로 확률 보정을 확인하고 필요하면 독립 검증 데이터에서 sigmoid/isotonic calibration을 수행한다.

운영 평가는 동일 하드웨어, batch size, concurrency에서 p50/p95/p99, throughput, RSS, peak training RAM, 학습 시간 및 요청당 비용을 측정한다. 예를 들어 단독 인스턴스가 시간당 0.12유로이고 실제 지속 처리량이 200 requests/s이면 컴퓨팅 비용은 100만 요청당 약 0.167유로이다(유휴 시간과 기타 서비스 비용 제외). Feature retrieval을 포함한 end-to-end 지연도 별도로 측정한다.

## 8. 모델 개선 및 선택

`max_bin`은 분할 정밀도와 histogram 비용을, `num_leaves`/`max_depth`는 표현력과 복잡도를, `min_data_in_leaf` 또는 `min_child_weight`는 작은 잎의 성장을 제어한다. 후자의 두 파라미터는 각각 표본 수(구현상 근사 가능)와 Hessian 합을 제한하므로 동일하지 않다. Learning rate와 early stopping을 함께 조정하고 필요하면 row/feature subsampling 및 L1/L2 정규화를 적용한다. 이는 hyperparameter tuning이지 pretrained model fine-tuning이 아니다.

대규모 표형 데이터에서는 LightGBM, 희소 데이터 및 다양한 성장 정책을 비교할 때 XGBoost, 범주형 특성이 많은 경우 CatBoost를 후보로 둔다. 선형 관계나 외삽이 중요하면 regularized linear model을 비교한다. 어떤 라이브러리도 항상 우월하지 않다.

배포 시 모델, feature schema, 결측 처리, 라이브러리 버전, threshold와 calibration을 함께 버전 관리한다. Golden dataset에서 변환 전후 예측 오차와 latency 회귀를 확인하고 운영 중 drift와 지연 라벨을 모니터링한다.

## 9. Active Recall

1. Histogram 방식은 어떤 연산을 줄이며 왜 전체 학습 복잡도를 O(dK)라고 할 수 없는가?

<details><summary>답변</summary>
후보 경계 스캔을 dK 수준으로 제한하지만 표본별 histogram 구축, bin 생성, 노드 분할 및 통신 비용은 남는다.
</details>

2. GOSS에서 a=0.2, b=0.1일 때 작은 Gradient 표본의 가중치가 8인 이유는? Random Forest의 bootstrap과 목적이 어떻게 다른가?

<details><summary>답변</summary>
작은 Gradient 집합의 선택 확률은 0.1/0.8이므로 역확률은 8이다. GOSS는 분할 통계를 효율적으로 근사하고 bootstrap은 모델 다양성과 분산 감소에 기여한다.
</details>

3. AP가 0.01 높은 XGBoost와 더 빠른 LightGBM 중 어떻게 선택할 것인가?

<details><summary>답변</summary>
동일 검증 조건에서 paired bootstrap으로 차이의 불확실성을 확인하고 실제 오류 비용, calibration, p99 SLO, throughput, 메모리 및 비용을 비교한다. Test set으로 반복 튜닝하지 않는다.
</details>

## 10. References

- [Chen & Guestrin (2016), XGBoost](https://arxiv.org/abs/1603.02754) — Section 3–4: split finding, sparsity, system design.
- [Ke et al. (2017), LightGBM](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) — Section 3–4: GOSS, EFB.
- [XGBoost Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html)
- [LightGBM Features](https://lightgbm.readthedocs.io/en/stable/Features.html)
- [LightGBM Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

다음 회차: K-Means Clustering — 거리 기반 비지도 학습, Lloyd 알고리즘과 목적 함수, 초기화 및 평가.
