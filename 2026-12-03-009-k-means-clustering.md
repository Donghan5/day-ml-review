# Daily ML Review #009 — K-Means Clustering

2026-12-03 · Unsupervised Learning · 10~15분

## 1. 등장 배경과 사용 이유

정답 없이 데이터의 구조를 발견하려면 무엇을 최적화해야 할까? K-Means는 가까운 관측치를 같은 그룹으로 묶고 각 그룹을 평균 벡터로 대표한다. Lloyd의 1957년 연구(1982년 출판)는 신호 양자화에서, MacQueen의 1967년 연구는 다변량 데이터 분류에서 이 원리를 발전시켰다. 오늘날 고객 세분화, 이미지 색상 압축, 서버 워크로드 유형 탐색, 벡터 검색 인덱스에 활용된다. 군집은 실제 의미상의 클래스와 반드시 일치하지 않는다.

## 2. 데이터 특성과 가정

입력은 수치 벡터 $x_i\in\mathbb R^d$이다. 유클리드 거리로 유사성을 정의할 수 있고, 군집이 비교적 조밀하며 비슷한 크기와 분산을 가질 때 유리하다. 이는 확률분포에 대한 필수 가정이 아니라 좋은 결과를 얻기 위한 기하학적 조건이다. 정규분포는 필수가 아니다.

| 특성 | 대응 |
|---|---|
| 단위가 다른 feature | 표준화 또는 도메인 가중치 |
| 이상치 | Robust scaling, K-Medoids 비교 |
| 비구형 군집 | DBSCAN 또는 Spectral Clustering |
| 고차원 임베딩 | 거리 집중 현상 점검, PCA 또는 spherical K-Means 비교 |
| 범주형 변수 | K-Modes 등 별도 거리/목적 함수 고려 |

표준화도 모델 설계 결정이다. 중요한 feature의 분산을 무조건 제거하면 의미 있는 구조를 잃을 수 있다.

## 3. 목적 함수와 평균의 의미

군집 수 $K$, 할당 $z_i$, 중심 $\mu_k$에 대해 군집 내 제곱합(Within-cluster Sum of Squares, WCSS)을 최소화한다.

$$J=\sum_{i=1}^{n}\|x_i-\mu_{z_i}\|_2^2$$

할당을 고정하면 군집 $C_k$의 중심에 대한 미분은

$$\nabla_{\mu_k}J=2\sum_{i\in C_k}(\mu_k-x_i)=0$$

따라서 비어 있지 않은 군집의 최적 중심은

$$\mu_k=\frac{1}{|C_k|}\sum_{i\in C_k}x_i$$

Linear Regression 복습: 제곱오차를 최소화하는 상수는 평균이다. K-Means는 같은 원리를 각 군집에 적용한다. 차이는 군집 할당 자체도 미지수라는 점이다. 절대거리의 합을 최소화하면 일반적으로 평균이 아닌 중앙값 계열의 해를 얻는다.

## 4. Lloyd's Algorithm — 교대 최적화

초기 중심 선택 → 최근접 중심에 할당 → 군집 평균으로 중심 갱신 → 수렴까지 반복.

$$z_i\leftarrow\arg\min_k\|x_i-\mu_k\|^2$$

$$\mu_k\leftarrow\operatorname{mean}(C_k)$$

예시: 1차원 데이터 [1,2,3,8,9,10], K=2, 초기 중심 (1,3). 동률인 2는 첫 군집에 할당한다.

| 단계 | 군집 1 | 군집 2 | 갱신 중심 | 갱신 후 WCSS |
|---|---|---|---|---:|
| 1 | 1,2 | 3,8,9,10 | 1.5,7.5 | 29.5 |
| 2 | 1,2,3 | 8,9,10 | 2,9 | 4 |
| 3 | 동일 | 동일 | 2,9 | 4 |

각 단계는 목적 함수를 증가시키지 않는다. 그러나 공동 최적화는 비볼록(non-convex)이므로 전역 최적해를 보장하지 않는다. 빈 군집은 재초기화 등의 정책이 필요하다. 동률 처리와 종료 허용오차도 구현에 영향을 준다.

두 중심 사이의 경계는 $\|x-\mu_a\|^2=\|x-\mu_b\|^2$이며, 전개하면 $2(\mu_b-\mu_a)^Tx=\|\mu_b\|^2-\|\mu_a\|^2$이다. 즉 초평면이다. 여러 중심이 만드는 Voronoi partition은 볼록한 셀로 구성된다. 이것이 초승달 모양 군집에 취약한 이유다.

## 5. 논문 심화 — K-Means++와 확률적 해석

K-Means++ (Arthur & Vassilvitskii, 2007)는 첫 중심을 균등 무작위로 선택하고, 이후에는 기존 중심까지의 최소 거리 $D(x)$에 따라 다음 중심을 뽑는다.

$$P(x_i)=\frac{D(x_i)^2}{\sum_jD(x_j)^2}$$

거리 1,2,3인 세 후보의 선택 확률은 각각 1/14, 4/14, 9/14이다. 멀리 떨어진 영역을 초기 중심으로 포함할 가능성을 높인다. 원본 알고리즘의 초기 목적 함수는 최적값 대비 기대값에서 $8(\ln K+2)$배 이하라는 보장이 있다. 이는 개별 실행의 전역 최적 보장이 아니다. 여러 seed로 재시작하는 것이 여전히 유용하다.

Gaussian Mixture Model(GMM)과의 관계: 동일한 구형 공분산 $\sigma^2 I$와 동일한 혼합 가중치를 가정하면 사후 할당 확률은

$$p(z=k\mid x)=\frac{\exp(-\|x-\mu_k\|^2/(2\sigma^2))}{\sum_j\exp(-\|x-\mu_j\|^2/(2\sigma^2))}$$

$\sigma^2\to0$이면 최근접 중심에 확률이 집중된다(동률 제외). K-Means는 이런 제한된 GMM의 hard-assignment 극한과 연결된다. 일반적인 GMM의 EM은 soft assignment와 공분산 추정을 사용하므로 동일한 알고리즘은 아니다.

## 6. Model Evaluation

정답이 없는 경우 단일 지표로 의미 있는 군집을 증명할 수 없다.

| 지표 | 수식 및 직관 | 한계 |
|---|---|---|
| Inertia | $J=\sum_i\|x_i-\mu_{z_i}\|^2$ | 최적값은 K 증가에 따라 비증가; 스케일 의존 |
| Silhouette | $s_i=(b_i-a_i)/\max(a_i,b_i)$ | 구형 군집 선호, 전체 계산 비용 큼 |
| Davies–Bouldin | $DB=K^{-1}\sum_i\max_{j\ne i}(S_i+S_j)/\|\mu_i-\mu_j\|$ | 중심과 산포 기반; 낮을수록 좋음 |

Silhouette에서 $a_i$는 같은 군집의 다른 표본까지 평균 거리, $b_i$는 다른 군집별 평균 거리 중 최솟값이다. 예를 들어 a=2, b=5이면 0.6이다. 음수는 다른 군집에 더 가까운 경향을 뜻한다. 단일 표본 군집은 통상 0으로 처리한다. DB의 $S_i$는 군집 내 중심까지 평균 거리다.

가상의 서버 워크로드 데이터에서 동일한 검증 표본을 평가한 결과:

| K | 평균 제곱거리 | Silhouette |
|---:|---:|---:|
| 2 | 3.8 | 0.42 |
| 3 | 2.1 | 0.61 |
| 4 | 1.8 | 0.48 |
| 5 | 1.6 | 0.40 |

K=3이 유력하지만 실제 운영상 구분 가능한 워크로드인지 확인해야 한다. 위 수치는 실측이 아니다. Elbow method는 보조적인 휴리스틱이다.

검증: 과거 서버 관측치로 scaler와 중심을 적합하고 미래 관측치는 고정 중심에 할당한다. 새 서버 일반화가 목적이면 서버 단위 holdout을 사용한다. K=1 평균 벡터를 distortion baseline으로, 무작위 초기화와 K-Means++를 동일 K에서 비교하고 GMM/DBSCAN도 목적에 맞게 평가한다. K=1에는 Silhouette를 적용할 수 없다.

과적합과 누수: K가 너무 크면 잡음까지 분리한다. 전체 데이터로 scaler/PCA를 먼저 학습하면 누수가 발생한다. seed 및 서버/시간 블록 재표본화로 안정성을 확인하고 공통 검증 표본의 할당을 Adjusted Rand Index(ARI)로 비교한다. ARI는 군집 번호 순열에 불변이다. 실제 라벨이 있으면 외부 검증에도 사용할 수 있다. 중심까지 거리 분포, 작은 군집, 이상치, 시간대별 할당 변화를 분석한다. K-Means는 확률 모델이 아니므로 일반적인 확률 calibration은 적용되지 않는다.

## 7. 개선과 대안 선택

K, 초기화 횟수, 거리 및 feature 표현을 검증 데이터에서 선택한다. Mini-batch K-Means는 일부 표본으로 중심을 갱신하여 학습 비용을 줄이지만 목적 함수의 단조 감소가 보장되지 않는다. Spherical K-Means는 정규화된 벡터와 cosine 유사도에 적합하다. GMM은 겹치는 타원형 군집과 soft assignment, DBSCAN은 비구형 밀도 군집과 noise 처리, K-Medoids는 실제 관측치를 대표점으로 사용해야 할 때 비교한다. 이는 hyperparameter tuning이며 pretrained model fine-tuning이 아니다. 임베딩 모델을 별도로 적응시키는 경우에는 그 모델의 전후 평가가 필요하다.

## 8. Production ML / AI Infrastructure

Lloyd 알고리즘의 dense 학습 비용은 대략 $O(TnKd)$, 추론은 표본당 $O(Kd)$이다. T는 반복 횟수다. 중심 저장은 $O(Kd)$이며 전체 거리 행렬을 만들면 추가 $O(nK)$ 메모리가 필요하다.

거리 계산은 행렬 곱으로 변환할 수 있다.

$$\|x-\mu\|^2=\|x\|^2+\|\mu\|^2-2x^T\mu$$

배치 GEMM으로 SIMD/GPU를 활용하고 거리 행렬을 블록 단위로 계산하면 peak memory를 제한할 수 있다. 큰 값의 뺄셈에서 수치 오차가 발생할 수 있다.

| 예시: n=100만, d=128, K=256, FP32 | 메모리 |
|---|---:|
| 입력 행렬 | 512 MB |
| 중심 행렬 | 128 KiB |
| 전체 거리 행렬 | 1.024 GB |
| 배치 4096의 거리 행렬 | 4 MiB |

분산 학습에서는 각 worker가 로컬 할당 후 군집별 벡터 합과 개수를 계산하고 All-Reduce로 합산한다. 중심은 전체 합/전체 개수다. 통신 payload는 반복당 worker 기준 O(Kd) 규모이며 실제 전송량은 collective 구현에 따라 달라진다. 데이터 이동과 동기화가 병목이 될 수 있다.

실제 사례: 벡터 검색의 IVF(Inverted File Index)는 K-Means 중심을 이용해 벡터를 여러 리스트로 분할한다. 검색 시 가까운 일부 리스트만 탐색한다. K와 탐색 리스트 수 nprobe는 recall@k, latency, 메모리의 trade-off를 만든다. 정확한 brute-force 검색을 기준으로 recall@k=|검색 결과와 정확한 top-k의 교집합|/k를 측정한다.

운영 평가는 동일 하드웨어에서 p50/p95/p99 latency, throughput, peak RAM/VRAM, 재학습 시간 및 요청당 비용을 측정한다. 시간당 인스턴스 비용 c, 지속 처리량 q라면 백만 요청의 순수 컴퓨팅 비용은 $10^6c/(3600q)$이다. 예를 들어 0.12유로/시간, 200 req/s이면 약 0.167유로다(유휴 시간 등 제외). scaler, 중심, feature schema, seed, 모델 버전을 함께 관리한다. 재학습 후 군집 번호가 바뀔 수 있으므로 중심 매칭과 공통 데이터의 ARI를 이용해 회귀 테스트한다. 군집 비율과 거리 분포 drift를 모니터링한다.

## 9. Active Recall

**Q1. 왜 K-Means의 중심은 평균이며, Lloyd 알고리즘이 전역 최적해를 보장하지 않는가?**

<details><summary>답변</summary>
고정 할당에서 제곱거리 합의 미분을 0으로 놓으면 평균이 된다. 할당과 중심의 공동 문제는 비볼록이며 초기화에 따라 다른 국소해에 수렴한다.
</details>

**Q2. Inertia가 감소하는데 Silhouette가 감소할 수 있는 이유는?**

<details><summary>답변</summary>
K 증가로 군집 내부 거리는 줄어도 자연스러운 군집이 분할되어 군집 간 분리도가 나빠질 수 있다. 두 지표는 서로 다른 성질을 측정한다.
</details>

**Q3. 분산 K-Means에서 전체 데이터를 매 반복 전송할 필요가 없는 이유는?**

<details><summary>답변</summary>
고정 할당의 최적 중심은 군집별 합과 개수만으로 계산할 수 있다. 각 worker의 충분한 집계 통계를 합산하면 된다. 이는 이전 Histogram Boosting의 Gradient/Hessian 집계와 유사한 시스템 설계 원리다.
</details>

## 10. References

- [Lloyd (1982), Least Squares Quantization in PCM](https://doi.org/10.1109/TIT.1982.1056489)
- [Arthur & Vassilvitskii (2007), K-Means++](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
- [Scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [Scikit-learn: MiniBatchKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html)
- [Faiss: Indexes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

다음 회차: Gaussian Mixture Model & Expectation-Maximization.
