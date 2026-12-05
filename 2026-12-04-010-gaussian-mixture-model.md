# Daily ML Review #010 — Gaussian Mixture Model & EM
2026-12-04 · 10~15분 · Probabilistic Clustering

## 1. 왜 GMM인가?
어제 K-Means는 가장 가까운 평균에 데이터를 할당했다. 그러나 서버의 CPU 사용률과 네트워크 사용량이 상관되어 있거나 군집의 분산이 다르면 거리만으로는 부족하다. Gaussian Mixture Model(GMM)은 여러 정규분포의 가중합으로 전체 데이터의 확률밀도를 모델링한다. 군집 소속의 불확실성과 데이터 생성 분포를 동시에 추정할 수 있다. 음성 인식, 이미지 분할, 워크로드 분석, 이상 탐지에 활용된다. 각 성분이 반드시 현실의 클래스인 것은 아니다.

## 2. 수학적 모델과 가정

$$
p(x\mid\theta)=\sum_{k=1}^K\pi_k\mathcal N(x\mid\mu_k,\Sigma_k),\quad \pi_k\ge0,\quad\sum_k\pi_k=1
$$

$$
\mathcal N(x\mid\mu,\Sigma)=\frac{\exp[-\frac12(x-\mu)^T\Sigma^{-1}(x-\mu)]}{(2\pi)^{d/2}|\Sigma|^{1/2}}
$$

혼합 가중치 $\pi_k$는 성분의 사전확률, $\mu_k$는 평균, $\Sigma_k$는 양의 정부호 공분산이다. 지수부는 Mahalanobis distance의 제곱을 사용하고 행렬식은 분포의 부피를 반영한다. 공분산의 고유벡터는 타원의 방향, 고유값은 각 방향의 분산이다. 관측치가 독립·동일분포(i.i.d.)이고 성분별 분포를 Gaussian으로 근사할 수 있다고 가정한다. 전체 분포가 Gaussian일 필요는 없다. 시계열 의존성, 두꺼운 꼬리, 비연속적 범주형 변수에는 별도 모델이 필요할 수 있다.

잠재 변수(Latent Variable) $z_i$를 도입하면 먼저 범주분포에서 성분을 뽑고, 그 성분의 Gaussian에서 관측치를 생성하는 모델이 된다.

## 3. Maximum Likelihood와 EM

$$
\ell(\theta)=\sum_i\log\sum_k\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)
$$

로그 내부의 합 때문에 성분별 파라미터를 독립적으로 최적화할 수 없다. Expectation-Maximization(EM)은 잠재 변수의 사후분포와 파라미터를 번갈아 갱신한다.

**E-step:** Responsibility(책임도)는 현재 파라미터에서 성분 k가 관측치 i를 생성했을 사후확률이다.

$$
r_{ik}=\frac{\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\Sigma_j)}
$$

**M-step:** $N_k=\sum_i r_{ik}$라 두면, 기대 완전데이터 로그우도를 최대화하는 갱신은 다음과 같다.

$$
\pi_k=\frac{N_k}{n},\quad\mu_k=\frac{\sum_i r_{ik}x_i}{N_k}
$$

$$
\Sigma_k=\frac{\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^T}{N_k}
$$

이는 가중 평균과 가중 공분산이다. K-Means의 0 또는 1 할당을 연속적인 책임도로 확장한 셈이다. 동일한 구형 공분산과 동일한 혼합 가중치에서 분산을 0으로 보내면 동률을 제외하고 최근접 중심에 책임도가 집중된다.

예시: 1차원 평균 0과 4, 분산 1, 가중치 각각 0.5일 때 x=1의 첫 성분 책임도는 $1/(1+e^{-4})\approx0.982$이다. x=2에서는 0.5다. 경계 근처의 불확실성을 보존한다.

## 4. 연구 심화: Jensen 부등식과 ELBO
임의의 성분 확률분포 $q_i(k)$에 대해 다음 분해가 성립한다.

$$
\ell(\theta)=\mathcal L(q,\theta)+\sum_i D_{KL}(q_i\Vert p_\theta(z_i\mid x_i))
$$

$$
\mathcal L(q,\theta)=\sum_{i,k}q_i(k)\log\frac{p_\theta(x_i,z_i=k)}{q_i(k)}
$$

Jensen 부등식 또는 KL divergence의 비음수성으로 ELBO(Evidence Lower Bound)는 로그우도 이하이다. E-step은 q를 현재 posterior로 설정하여 KL을 0으로 만들고, M-step은 q를 고정한 채 ELBO를 최대화한다. 따라서 정확한 EM에서는

$$
\ell(\theta^{t+1})\ge\mathcal L(q^t,\theta^{t+1})\ge\mathcal L(q^t,\theta^t)=\ell(\theta^t)
$$

이것은 단조 개선이지 전역 최적해 보장이 아니다. 더구나 제약 없는 GMM은 한 성분의 평균을 관측치에 놓고 공분산을 0으로 수축시키면 우도가 무한대로 발산할 수 있다. 공분산 정규화 $\Sigma_k+\epsilon I$, 최소 성분 크기, 여러 초기화가 중요하다. 정규화된 갱신은 원래의 비정규화 우도에 대한 정확한 EM 보장을 그대로 갖는다고 가정하면 안 된다. ELBO는 이후 Variational Inference와 VAE에서도 다시 등장한다.

## 5. Model Evaluation
검증 로그우도는 학습에 사용하지 않은 표본의 평균 로그밀도 $n_v^{-1}\sum_i\log p_\theta(x_i)$다. 높을수록 좋지만 밀도 추정 품질이 실제 군집 의미나 이상 탐지 성능을 보장하지 않는다. 동일한 전처리와 데이터에서 비교한다.

$$
AIC=2p-2\ell,\qquad BIC=p\log n-2\ell
$$

여기서 p는 자유 파라미터 수, 로그우도는 학습 데이터 기준이다. 두 지표는 낮을수록 좋다. AIC는 예측적 적합도, BIC는 복잡도에 더 강한 벌점을 주는 경향이 있다. 혼합모델은 성분 중복 및 경계 파라미터 때문에 일반적인 BIC의 정규성 가정을 위반할 수 있어 절대적 선택 기준이 아니다.

| 후보 (가상 n=1000, d=2, full covariance) | p | 학습 로그우도 | BIC | 검증 평균 로그우도 |
|---|---:|---:|---:|---:|
| K=1 | 5 | -3200 | 6434.5 | -3.25 |
| K=2 | 11 | -2800 | 5676.0 | -2.85 |
| K=3 | 17 | -2785 | 5687.4 | -2.87 |

K=2가 유력하다. Full covariance의 자유도는 $p=(K-1)+Kd+Kd(d+1)/2$이다. 예시는 실제 벤치마크가 아니다.

검증 설계: 시간 순서 또는 서버 그룹 단위로 train/validation/test를 나누고 scaler는 train에서만 적합한다. K=1 Gaussian을 밀도 baseline으로, K-Means를 군집화 baseline으로 비교한다. K-Means 자체에는 정규화된 확률밀도가 없으므로 로그우도를 직접 비교하지 않는다. K와 covariance type을 validation에서 선택한 뒤 test는 최종 평가에만 사용한다. 여러 seed와 블록 bootstrap으로 안정성과 지표의 불확실성을 확인한다. 공통 표본의 hard assignment는 ARI로 비교할 수 있다. 성분 번호는 순열에 따라 바뀐다.

오류 분석: 작은 혼합 가중치, 공분산 최소 고유값, 낮은 검증 로그우도, 군집별 잔차와 posterior entropy $H_i=-\sum_k r_{ik}\log r_{ik}$를 확인한다. 책임도는 모델 가정 아래의 posterior이지 현실 클래스에 대해 검증된 calibration이 아니다. 실제 라벨과 성분의 의미가 정렬된 경우에만 reliability diagram이나 Brier score를 적용한다. 이상 탐지라면 라벨이 있을 때 PR-AUC와 운영 임계값의 precision/recall을 평가한다.

## 6. 모델 개선과 대안
| 공분산 유형 | 자유도 (공분산만) | 특징 |
|---|---:|---|
| Spherical | K | 성분별 구형 |
| Diagonal | Kd | 축 정렬 타원 |
| Tied | d(d+1)/2 | 공유 공분산 |
| Full | Kd(d+1)/2 | 성분별 임의 방향 타원 |

표본이 부족하거나 차원이 높다면 diagonal/tied covariance, PCA, shrinkage를 고려한다. 초기화는 K-Means++ 기반 또는 여러 seed를 활용한다. 비구형 밀도 군집은 DBSCAN/HDBSCAN, 두꺼운 꼬리는 Student-t mixture, 시간 의존성이 중요하면 HMM을 검토한다. K, covariance type, regularization은 hyperparameter tuning이며 pretrained model fine-tuning이 아니다.

## 7. Production ML / AI Infrastructure
Full covariance의 Cholesky 분해를 성분별로 캐시하면 역행렬을 직접 계산하지 않고 triangular solve로 Mahalanobis distance를 계산할 수 있다. 로그밀도 합산에는 log-sum-exp를 사용하여 underflow를 방지한다.

$$
\log\sum_k e^{a_k}=m+\log\sum_k e^{a_k-m},\quad m=\max_k a_k
$$

| 연산 | Full | Diagonal |
|---|---|---|
| 단일 표본 추론 | O(Kd²) | O(Kd) |
| EM 반복 (dense) | O(nKd²+Kd³) | O(nKd) |
| 공분산 저장 | O(Kd²) | O(Kd) |

K=32, d=768, FP32의 full 공분산을 dense로 저장하면 72 MiB, diagonal은 96 KiB다. 평균·가중치·분해 캐시·작업 버퍼는 제외했다. 책임도 행렬도 O(nK) 메모리를 사용하므로 배치 단위 계산이 유용하다.

분산 EM에서는 worker별로 $\sum_i r_{ik}$, $\sum_i r_{ik}x_i$, $\sum_i r_{ik}x_ix_i^T$를 집계하고 All-Reduce한다. Full covariance는 반복당 O(Kd²) 규모의 집계 데이터가 필요하다. 어제 K-Means의 O(Kd) 집계보다 크다. 실제 통신량은 collective 구현에 의존하며 raw second moment의 차감은 수치 오차를 일으킬 수 있어 안정적인 중심화 통계 병합을 고려한다.

서버 워크로드 예시: CPU·메모리·네트워크 지표를 입력하고 posterior로 워크로드 유형을 추정한다. 낮은 최대 책임도는 애매한 소속을, 낮은 로그밀도는 학습 분포에서 드문 관측치를 나타낸다. 둘은 다르다. 배포 전후 동일한 데이터에서 로그우도, ARI, p95/p99 latency, throughput, peak RAM/VRAM, 재학습 시간, 비용을 비교한다. 예를 들어 시간당 €0.20, 지속 1000 requests/s라면 백만 요청의 순수 계산 비용은 약 €0.056이다. 실제 측정값은 아니다. scaler와 covariance type, 파라미터, feature schema를 버전 관리하고 로그밀도 및 성분 비율 drift를 모니터링한다.

## 8. Active Recall

**Q1. K-Means와 GMM의 결정 경계가 다른 이유는?**
<details><summary>답변</summary>
K-Means는 유클리드 제곱거리 차이가 선형이므로 초평면 경계를 갖는다. GMM은 서로 다른 공분산의 역행렬과 행렬식, 혼합 가중치를 반영하며 일반적으로 이차 경계를 갖는다. 공분산을 공유하면 선형 경계가 된다.
</details>

**Q2. EM의 로그우도 단조 증가가 전역 최적해를 의미하지 않는 이유는?**
<details><summary>답변</summary>
E-step은 ELBO를 현재 우도에 맞추고 M-step은 하한을 개선하지만 목적 함수는 비볼록이다. 초기화에 따라 국소해에 도달하거나 제약 없는 공분산 붕괴로 우도가 발산할 수 있다.
</details>

**Q3. Full covariance 대신 diagonal을 선택하면 어떤 시스템·통계적 trade-off가 발생하는가?**
<details><summary>답변</summary>
추론과 통신, 저장 비용이 차원에 대해 제곱에서 선형으로 줄고 추정 파라미터 수도 감소한다. 대신 feature 간 상관관계와 회전된 타원형 군집을 직접 표현하지 못한다.
</details>

## 9. References
- [Dempster, Laird & Rubin (1977), Maximum Likelihood from Incomplete Data via the EM Algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)
- [Bishop, Pattern Recognition and Machine Learning, Chapter 9](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)
- [Scikit-learn: Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html)
- [Scikit-learn: GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)

다음 회차: DBSCAN — 밀도 기반 군집화. 오늘의 수치 예시는 설명용이며 실제 실험을 수행하지 않았다. 외부 저장소는 수정하지 않았다.
