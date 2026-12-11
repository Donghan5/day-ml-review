# Daily ML Review #015 — MAP & Bayesian Estimation

2026-12-09 · Probability & Statistics · 학습 시간 10~15분

> 복원본: 당시 Markdown 파일이 생성되지 않아 해당 날짜의 채팅 뉴스레터를 기반으로 재구성했다. 인터랙티브 도식은 정적 설명으로 대체하고 Active Recall 문항과 답변을 추가했다.

## 01. 등장 배경과 존재 이유

어제는 Maximum Likelihood Estimation(MLE)을 통해 Linear Regression의 MSE, Logistic Regression의 BCE, Transformer의 Cross-Entropy를 유도했다. 오늘은 사전 지식(Prior Knowledge)을 추가한다. Ridge의 L2, Lasso의 L1, 데이터가 부족할 때의 불확실성, MLE와 MAP 및 Bayesian Inference의 차이를 이해하는 것이 목표다.

MLE는 관측 데이터를 가장 잘 설명하는 파라미터를 찾는다.

$$\hat\theta_{\mathrm{MLE}}=\arg\max_\theta p(D\mid\theta)$$

서버 배포 직후 요청 3건이 모두 실패하면 MLE 실패율은 100%다. 관측 데이터에 적합한 값이지만 표본이 작다. 이전 버전의 실패율이 1%이고 새로운 서버에도 적용할 근거가 있다면 이를 사전정보로 활용할 수 있다.

| 접근 | 의미 |
|---|---|
| Frequentist | 파라미터는 고정되어 있지만 알 수 없는 값 |
| Bayesian | 파라미터에 대한 불확실성을 확률분포로 표현 |
| MLE | 관측 데이터의 우도 최대화 |
| MAP | 사후분포의 최빈값 추정 |
| Full Bayesian | 사후분포 전체를 활용한 추론 |

Thomas Bayes와 Pierre-Simon Laplace의 연구에서 발전한 베이지안 통계는 현대 ML의 정규화, 확률적 모델링, 불확실성 추정 및 Bayesian Optimization에 연결된다.

## 02. Mathematical Foundations — Bayes' Theorem

$$p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}$$

| 구성 요소 | 의미 |
|---|---|
| Prior | 관측 이전의 파라미터 분포 |
| Likelihood | 파라미터가 주어졌을 때 관측 데이터의 우도 |
| Evidence | 데이터의 주변확률 또는 밀도 |
| Posterior | 관측 이후의 파라미터 분포 |

연속형 파라미터에 대한 Evidence는 다음과 같다.

$$p(D)=\int p(D\mid\theta)p(\theta)d\theta$$

MAP(Maximum A Posteriori Estimation)는 사후밀도를 최대화한다. Evidence가 파라미터에 의존하지 않으므로 최적화에서 제외할 수 있다.

$$\hat\theta_{\mathrm{MAP}}=\arg\max_\theta[\log p(D\mid\theta)+\log p(\theta)]$$

$$\mathcal L_{\mathrm{MAP}}=-\log p(D\mid\theta)-\log p(\theta)$$

첫 항은 데이터 설명 능력, 두 번째 항은 사전 가정과의 부합 정도를 나타낸다. 적절한 Prior를 가정하면 일반적인 정규화 목적함수를 MAP로 해석할 수 있다. 연속형 MAP는 파라미터의 좌표화에 의존할 수 있으므로 사후분포 전체와 동일하지 않다.

## 03. Beta-Bernoulli Model

### 데이터 가정 및 Conjugate Prior

성공과 실패를 나타내는 이진 관측이 공통 확률 p에 조건부 독립이라고 가정한다.

$$X_i\mid p\sim\operatorname{Bernoulli}(p),\qquad p\sim\operatorname{Beta}(\alpha,\beta)$$

$$f(p)=\frac{p^{\alpha-1}(1-p)^{\beta-1}}{B(\alpha,\beta)}$$

Beta(1,1)은 균등, Beta(5,5)는 0.5 부근에 집중하며 Beta(2,5)는 낮은 확률에 더 많은 질량을 부여한다. 밀도는 확률 자체와 다르다.

성공 s회, 실패 f회일 때:

$$p(D\mid p)\propto p^s(1-p)^f$$

$$p(p\mid D)\propto p^{\alpha+s-1}(1-p)^{\beta+f-1}$$

$$p\mid D\sim\operatorname{Beta}(\alpha+s,\beta+f)$$

Prior와 Posterior가 같은 분포 계열에 속하므로 Conjugate Prior라고 한다. 복잡한 수치 적분 없이 업데이트가 가능하다.

### MLE vs MAP vs Posterior Mean

성공 7회, 실패 3회, Beta(5,5) Prior를 사용하면 Posterior는 Beta(12,8)이다.

| 방법 | 결과 |
|---|---:|
| MLE: s/(s+f) | 0.700 |
| MAP: (α+s−1)/(α+β+s+f−2) | 0.611 |
| Posterior Mean: (α+s)/(α+β+s+f) | 0.600 |

MAP 공식은 Posterior의 두 형상 파라미터가 모두 1보다 큰 경우다. Posterior Beta(a,b)의 분산은 ab/[(a+b)²(a+b+1)]이다. 이 예시의 표준편차는 약 0.107이다.

대칭 Prior의 강도가 증가하면 추정은 0.5 쪽으로 이동하고, 데이터 수가 증가하면 일반적인 조건에서 Prior의 상대적인 영향이 줄어든다. 이를 Shrinkage 관점에서 이해할 수 있다.

## 04. Gaussian Prior → Ridge Regression

중심화된 선형회귀에서 독립적이며 일정한 분산을 가진 Gaussian Noise를 가정한다.

$$y=Xw+\epsilon,\qquad \epsilon\sim\mathcal N(0,\sigma^2I)$$

$$-\log p(y\mid X,w)=\frac{1}{2\sigma^2}\|y-Xw\|_2^2+C$$

Gaussian Prior를 추가한다.

$$w\sim\mathcal N(0,\tau^2I)$$

$$-\log p(w)=\frac{1}{2\tau^2}\|w\|_2^2+C'$$

양의 상수로 목적함수를 재조정하면:

$$\mathcal L_{\mathrm{Ridge}}=\|y-Xw\|_2^2+\lambda\|w\|_2^2,\qquad \lambda=\frac{\sigma^2}{\tau^2}$$

| 변화 | 효과 |
|---|---|
| 관측 Noise 분산 증가 | 정규화 강화 |
| Prior 분산 감소 | 정규화 강화 |
| Prior 분산 증가 | 정규화 완화 |

평균 손실과 합계 손실의 정의에 따라 λ의 스케일이 달라진다. 절편은 보통 정규화에서 제외한다.

Gradient를 0으로 두면:

$$\nabla_w\mathcal L=-2X^T(y-Xw)+2\lambda w$$

$$(X^TX+\lambda I)w=X^Ty$$

$$\hat w=(X^TX+\lambda I)^{-1}X^Ty$$

실제 구현에서는 역행렬을 직접 만들기보다 선형 시스템 풀이를 사용한다.

## 05. SVD와 Ridge — 간격 반복

12월 7일의 SVD를 복습하자.

$$X=U\operatorname{diag}(s_i)V^T$$

$$\hat w_{\mathrm{Ridge}}=V\operatorname{diag}\left(\frac{s_i}{s_i^2+\lambda}\right)U^Ty$$

OLS Pseudoinverse는 양의 특이값 방향에서 1/s_i를 사용한다. 작은 특이값에 의한 Noise 증폭을 Ridge가 억제한다.

| Singular value | OLS filter | Ridge filter (λ=1) |
|---:|---:|---:|
| 0.1 | 10 | 0.099 |
| 1 | 1 | 0.5 |
| 10 | 0.1 | 0.099 |

$$\kappa_2(X^TX+\lambda I)=\frac{s_{\max}^2+\lambda}{s_{\min}^2+\lambda}$$

여기서 최소 특이값 제곱은 X^TX의 최소 고유값을 뜻하며 Rank Deficiency가 있으면 0이다. 정규화는 단순히 가중치를 줄이는 것이 아니라 불안정한 방향에서 Noise가 증폭되는 것을 억제하는 Spectral Filter다.

## 06. Laplace Prior → Lasso Regression

$$p(w_j)=\frac{1}{2b}\exp(-|w_j|/b)$$

독립적인 가중치 Prior를 가정하면:

$$-\log p(w)=\frac1b\sum_j|w_j|+C$$

$$\mathcal L_{\mathrm{Lasso}}=\|y-Xw\|_2^2+\lambda\|w\|_1,\qquad\lambda=2\sigma^2/b$$

Gaussian Prior는 매끄러운 형태이고 Laplace Prior는 0에서 뾰족하며 꼬리가 상대적으로 두껍다. L1 제약 영역은 마름모, L2 제약 영역은 원으로 나타낼 수 있다. L1에서는 꼭짓점이 최적해가 되는 경우 일부 계수가 정확히 0이 된다.

$$\partial|w|=\begin{cases}1&w>0\\[-1,1]&w=0\\-1&w<0\end{cases}$$

0에서 Subgradient가 구간을 형성해 일정 범위의 데이터 손실 Gradient를 상쇄한다.

### Soft Thresholding

$$\min_w\frac12(w-z)^2+\lambda|w|$$

$$w^*=\operatorname{sign}(z)\max(|z|-\lambda,0)$$

L2 비교 목적함수 ½(w−z)²+λw²/2의 해는 z/(1+λ)다.

| z (λ=1) | L1 | L2 |
|---:|---:|---:|
| 0.5 | 0 | 0.25 |
| 2 | 1 | 1 |
| -3 | -2 | -1.5 |

Lasso의 Sparsity는 Feature Selection에 활용할 수 있지만 강하게 상관된 Feature에서는 선택이 불안정할 수 있다. Elastic Net은 L1과 L2를 결합한다.

## 07. Learning & Optimization

| 방법 | 계산 방식 | 특징 |
|---|---|---|
| Ridge MAP | Linear Solver | 닫힌 형태의 해 |
| Lasso MAP | Coordinate Descent | Sparse Solution |
| L1 MAP | Proximal Gradient | 비매끄러운 목적함수 |
| Neural Network MAP | SGD, Adam | 비볼록 최적화 |
| Conjugate Bayesian | Analytical Update | 정확한 Posterior |
| MCMC | Sampling | 분포 근사 |
| Variational Inference | Optimization | 계산 효율적 근사 |

일반 SGD에서는 적절한 계수 아래 L2와 Weight Decay가 같은 갱신을 제공한다.

$$w_{t+1}=(1-\eta\lambda)w_t-\eta\nabla\mathcal L(w_t)$$

Adam의 Adaptive Learning Rate에서는 결합된 L2와 Decoupled Weight Decay가 다르다. AdamW의 Weight Decay를 무조건 Gaussian Prior 기반 MAP와 동일시하면 안 된다.

## 08. Research Level — Full Bayesian Inference

MAP는 Posterior에서 하나의 값만 선택한다. Full Bayesian Inference는 다음과 같이 파라미터 불확실성을 적분한다.

$$p(y_*\mid x_*,D)=\int p(y_*\mid x_*,\theta)p(\theta\mid D)d\theta$$

### Bayesian Linear Regression

Gaussian Prior와 Gaussian Likelihood, 알려진 양의 Noise 분산을 가정하면:

$$p(w\mid X,y)=\mathcal N(\mu_N,\Sigma_N)$$

$$\Sigma_N=(\sigma^{-2}X^TX+\tau^{-2}I)^{-1}$$

$$\mu_N=\sigma^{-2}\Sigma_NX^Ty$$

Posterior Mean과 MAP는 동일하며 Ridge 해와 연결된다.

$$y_*\mid x_*,D\sim\mathcal N(x_*^T\mu_N,\;\sigma^2+x_*^T\Sigma_Nx_*)$$

- Aleatoric Uncertainty: 데이터 자체의 Noise, 위 식의 σ².
- Epistemic Uncertainty: 파라미터 지식 부족, 위 식의 x_*^TΣ_Nx_*. 관련 데이터 추가로 감소할 수 있다.

### Variational Inference (VI)

복잡한 Posterior를 계산 가능한 q_φ로 근사한다.

$$q_\phi^*=\arg\min_{q_\phi}D_{KL}(q_\phi(\theta)\|p(\theta\mid D))$$

$$\mathrm{ELBO}=\mathbb E_q[\log p(D\mid\theta)]-D_{KL}(q_\phi(\theta)\|p(\theta))$$

Evidence를 직접 계산하지 않고 ELBO를 최대화할 수 있다. VAE에서는 데이터별 잠재변수의 Posterior 근사에 같은 원리가 등장한다.

| 특성 | MCMC | VI |
|---|---|---|
| 접근 | Sampling | Optimization |
| 정확성 | 적절한 조건에서 점근적 정확성 | 근사 분포에 의존 |
| 비용 | 일반적으로 높음 | 확장하기 쉬운 경우가 많음 |
| 불확실성 | 수렴 시 복잡한 분포 표현 | 분산 과소추정 가능 |

## 09. Model Evaluation

점 예측과 예측분포는 구분해서 평가한다.

$$MSE=\frac1n\sum_i(y_i-\hat y_i)^2,\quad MAE=\frac1n\sum_i|y_i-\hat y_i|,\quad RMSE=\sqrt{MSE}$$

MSE는 조건부 평균, MAE는 조건부 중앙값과 연결되지만 확률분포의 정확성을 보장하지 않는다.

### Negative Log Predictive Density (NLPD)

$$NLPD=-\frac1n\sum_i\log p(y_i\mid x_i,D_{\mathrm{train}})$$

Gaussian 예측분포에서는:

$$NLPD_i=\frac12\log(2\pi v_i)+\frac{(y_i-\mu_i)^2}{2v_i}$$

분산을 너무 작게 설정하면 큰 잔차에 대한 페널티가 커지고 너무 크게 설정하면 로그 분산 항의 비용이 증가한다.

### Coverage & Interval Width

$$PICP=\frac1n\sum_i\mathbf1[L_i\le y_i\le U_i],\qquad MPIW=\frac1n\sum_i(U_i-L_i)$$

95% Prediction Interval은 Coverage와 폭을 함께 평가해야 한다. 무한히 넓은 구간으로 높은 Coverage만 달성하는 것은 유용하지 않다.

### CRPS

$$CRPS(F,y)=\int_{-\infty}^{\infty}(F(z)-\mathbf1[y\le z])^2dz$$

예측 CDF와 관측값의 계단형 CDF를 비교하는 Proper Scoring Rule이다. 원래 데이터 단위로 해석 가능하며 NLPD보다 극단적인 저밀도 관측에 덜 민감하지만 그룹별 Calibration 문제를 숨길 수 있다.

### Baseline comparison

| 모델 | RMSE ↓ | NLPD ↓ | 95% Coverage | 평균 구간 폭 |
|---|---:|---:|---:|---:|
| OLS + Gaussian Residual | 12.4 | 4.10 | 81% | 32 |
| Ridge + Gaussian Residual | 10.8 | 3.82 | 88% | 35 |
| Bayesian Linear Regression | 10.8 | 3.60 | 94% | 39 |

설명용 가상 수치다. 동일한 점 예측이라도 파라미터 불확실성을 반영하면 예측분포 품질이 개선될 수 있다.

### Validation, Leakage & Error Analysis

Train/Validation/Test로 분할하고 Prior 및 Posterior를 Train에서 적합한다. Empirical Bayes의 Hyperparameter 역시 Training Set 내부에서 추정한다. Validation에서 설정을 선택하고 독립 Test에서 최종 평가한다. 시계열에는 Temporal Split, 반복 사용자 및 서버 관측에는 Group Split을 고려한다.

Posterior Predictive Check는 학습 모델에서 복제 데이터를 생성해 실제 데이터의 통계량과 비교하는 진단이며 독립 Test 평가를 대체하지 않는다. 그룹별 잔차·Coverage·NLPD를 분석하고 적절한 Bootstrap으로 평가 불확실성을 추정한다. MCMC에서는 ESS, R-hat, Divergence를 확인한다.

## 10. 한계와 개선 방법

| 상황 | 개선 |
|---|---|
| Prior 민감성 | Prior Sensitivity Analysis |
| 고차원 파라미터 | VI, 구조화된 근사 |
| 강한 Feature Correlation | Ridge, Elastic Net |
| 희소한 계수 필요 | Lasso, Sparsity Prior |
| Heavy-tailed Noise | Student-t Likelihood |
| 그룹별 데이터 부족 | Hierarchical Bayesian Model |
| 복잡한 Posterior | MCMC, 다중 모드 근사 |

잘못된 Prior는 편향을 증가시킬 수 있다. 특히 데이터 부족이나 Distribution Shift가 있을 때 사전정보의 타당성을 검증해야 한다.

λ, Prior 분산 및 형상 파라미터 선택은 Hyperparameter Tuning이다. 사전학습 신경망을 새로운 데이터에 적응시키는 Fine-tuning과는 다르다.

Fine-tuning 중 사전학습 가중치 θ₀ 주변의 Gaussian Prior에 대응하는 정규화를 적용할 수 있다.

$$\mathcal R(\theta)=\lambda\|\theta-\theta_0\|_2^2$$

그러나 Catastrophic Forgetting을 완전히 방지하지는 않는다. 기존 능력과 목표 작업 성능을 학습 전후에 독립적으로 비교해야 한다. Full Fine-tuning과 PEFT는 별도 회차에서 다룬다.

## 11. MLOps & AI Infrastructure

### 서비스 장애율 추정

이전 장애율 1%를 근거로 Beta(1,99)를 설정하고 신규 요청 3건이 모두 실패했다고 가정한다.

$$p_{\mathrm{failure}}\mid D\sim\operatorname{Beta}(4,99)$$

| 추정 | 실패율 |
|---|---:|
| Prior Mean | 1% |
| MLE | 100% |
| Posterior Mean | 3.88% |

강한 Prior가 신규 배포의 장애를 과소평가할 수 있다. Canary Deployment에서는 Posterior Mean 외에 SLO 초과 확률을 확인할 수 있다.

$$P(p_{\mathrm{failure}}>p_{\mathrm{SLO}}\mid D)$$

연속 실패, 치명적 오류, 서비스 중단에 대한 Hard Safety Gate는 별도로 유지한다. 동일 장애에 의해 요청들이 종속적이면 Beta-Bernoulli의 조건부 독립성 가정이 깨진다.

### Serving Cost

MAP 모델은 일반적으로 단일 Forward Pass를 이용하지만 샘플 기반 Bayesian Serving은 여러 모델 예측을 집계한다.

$$p(y\mid x,D)\approx\frac1S\sum_{s=1}^S p(y\mid x,\theta_s)$$

독립 Posterior Sample의 Monte Carlo 표준오차는 유한 분산 조건에서 O(S^{-1/2})로 감소한다. 단일 Forward 5ms를 가정하면 S=16의 순차 Latency는 80ms이고 4개씩 완전히 병렬 실행할 수 있는 이상적 조건에서는 20ms다. 실제 스케줄링과 메모리 병목은 별도 측정한다. 모든 Bayesian Model이 샘플링을 요구하는 것은 아니며 Bayesian Linear Regression은 해석적 예측분포를 계산할 수 있다.

### Memory Complexity

| Posterior 표현 | 저장 복잡도 |
|---|---|
| MAP | O(d) |
| Diagonal Gaussian | O(d) |
| Full Covariance Gaussian | O(d²) |
| Rank-r + Diagonal | O(dr+d) |
| S개의 파라미터 샘플 | O(Sd) |

100만 파라미터의 Dense FP32 공분산만 4TB(십진 단위)가 필요하다. Diagonal 및 Low-rank Approximation이 중요한 이유다.

### Production Monitoring

| 영역 | 주요 지표 |
|---|---|
| Predictive Quality | RMSE, NLPD, CRPS |
| Uncertainty | Coverage, Interval Width |
| Reliability | Calibration, Drift |
| Serving | p50/p95/p99 Latency |
| Capacity | Requests/sec, Tokens/sec |
| Resource | Peak RAM, VRAM |
| Economics | Cost per Request |

동일한 하드웨어·동시성·Batch 조건으로 비교한다. Prior 설정, Posterior 근사 방식, Sampling 설정, Calibration 데이터 및 모델 버전을 관리한다. 배포 시 샘플 수가 바뀌면 출력 품질도 달라질 수 있으므로 Regression Test를 수행한다.

## 12. 핵심 정리

| 개념 | 핵심 역할 |
|---|---|
| MLE | Likelihood 최대화 |
| MAP | Likelihood와 Prior 결합 |
| Full Bayesian | 파라미터 불확실성을 고려한 추론 |
| Gaussian Prior | L2 / Ridge |
| Laplace Prior | L1 / Lasso |
| SVD | 정규화의 Spectral Filtering 해석 |
| VI | ELBO 기반 Posterior 근사 |

Regularization은 단순히 Overfitting 방지를 위한 페널티가 아니라, 적절한 확률모델 아래에서 파라미터에 대한 사전 가정을 반영하는 방법이다.

## 13. Active Recall

1. Gaussian Likelihood와 Gaussian Prior에서 Ridge의 λ가 어떻게 유도되며, 작은 특이값 방향의 추정에 어떤 영향을 주는가?

<details>
<summary>답변</summary>

Negative Log-Likelihood는 RSS/(2σ²), Negative Log-Prior는 ||w||²/(2τ²)이다. 2σ²를 곱하면 λ=σ²/τ²가 된다. Ridge의 Spectral Filter s/(s²+λ)는 작은 특이값 방향에서 OLS의 1/s에 의한 Noise 증폭을 억제한다.

</details>

2. Laplace Prior는 왜 L1을 유도하며 일부 계수를 정확히 0으로 만드는가?

<details>
<summary>답변</summary>

Laplace 밀도의 음의 로그는 절댓값에 비례한다. L1의 0에서의 Subgradient는 [-1,1]이므로 일정 범위의 데이터 손실 Gradient를 상쇄한다. Soft Thresholding에서는 |z|≤λ이면 해가 0이다.

</details>

3. MAP와 Full Bayesian Prediction의 차이는 무엇이며 95% Coverage만으로 좋은 모델을 판단할 수 없는 이유는?

<details>
<summary>답변</summary>

MAP는 단일 Posterior Mode를 선택하지만 Full Bayesian Prediction은 가능한 파라미터들에 대해 적분한다. Coverage만 평가하면 매우 넓은 예측구간으로 점수를 높일 수 있다. Interval Width, NLPD, CRPS와 그룹별 Calibration을 함께 측정해야 하며, 추론 시 Sampling 비용도 검증해야 한다.

</details>

## 14. Academic References

- [Murphy — Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html)
- [Stanford CS229 — Lecture Notes](https://cs229.stanford.edu/main_notes.pdf)
- [Tibshirani (1996) — Regression Shrinkage and Selection via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
- [Blei et al. (2017) — Variational Inference: A Review for Statisticians](https://arxiv.org/abs/1601.00670)
- [Loshchilov & Hutter (2019) — Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
- [Stan — Posterior Predictive Checks](https://mc-stan.org/docs/stan-users-guide/posterior-predictive-checks.html)

다음 회차: #016 Entropy, Cross-Entropy & KL Divergence. 정보량, 분포 비교, Mutual Information, Knowledge Distillation, Perplexity 및 AI Infrastructure를 연결한다.

수치와 운영 비용은 설명용이며 실제 벤치마크가 아니다. 참고 링크의 실시간 접속 검증은 수행하지 않았다.
