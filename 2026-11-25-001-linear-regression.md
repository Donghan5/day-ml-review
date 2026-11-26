# Daily ML Review #001 — Linear Regression

- 날짜: 2026-11-25
- 분야: Classical Machine Learning / Supervised Learning / Regression
- 학습 시간: 10~15분

> 핵심 목표: 왜 오차를 제곱하는지, 어떤 통계적 가정에서 모델이 정당화되는지, 어떤 조건에서 최적의 추정량이 되는지 이해한다. `ft_linear_regression` 구현 경험을 바탕으로 수학적 근거, 모델 선택 및 연산 최적화에 집중한다.

## 1. 등장 배경과 존재 이유 (Historical Background & Motivation)

최소제곱법(Least Squares)은 19세기 초 Legendre와 Gauss가 천체의 궤도 등을 추정하는 과정에서 발전시켰다. 오차가 존재하는 여러 관측값으로부터 가장 타당한 관계를 추정할 필요가 있었다.

현대의 Linear Regression은 입력 $X$가 주어졌을 때 연속적인 출력 $Y$의 조건부 평균(Conditional Mean)을 추정한다.

$$
\mathbb E[Y\mid X=x]\approx w^\top x+b
$$

학습 비용이 낮고 해석하기 쉬우며 수학적 성질이 잘 알려져 있다. 복잡한 모델을 평가하기 위한 기준 모델(Baseline Model)로도 유용하다.

## 2. 적합한 데이터 (Data Characteristics)

산점도가 직선처럼 보이는 것만으로 판단하지 않는다. 조건부 평균의 형태와 오차의 특성을 함께 살펴본다.

| 데이터 특성 | 적합성 및 고려 사항 |
|---|---|
| 연속형 Target | 기본적으로 적합 |
| 선형적인 조건부 평균 | 적합 |
| 비선형적인 관계 | Feature Transformation 또는 다른 모델 고려 |
| 높은 Feature 간 상관관계 | Multicollinearity 주의 |
| 입력에 따라 오차 분산 변화 | Heteroscedasticity; 가중 최소제곱법 또는 robust standard errors 고려 |
| 많은 이상치 | Robust Regression 고려 |
| 이진 Target | Logistic Regression 고려 |

**Linear Regression의 Linear는 입력 자체가 아니라 파라미터에 대한 선형성을 의미한다.**

$$
y=w_0+w_1x+w_2x^2+\epsilon
$$

그래프는 곡선이지만 파라미터에 대해서는 선형이므로 여전히 선형 회귀 모델이다.

## 3. 수학적 기초 (Mathematical Foundations)

### 모델 정의

단순 선형 회귀(Simple Linear Regression):

$$
y_i=wx_i+b+\epsilon_i
$$

다중 선형 회귀(Multiple Linear Regression):

$$
\mathbf y=X\mathbf w+\boldsymbol\epsilon
$$

절편을 설계 행렬에 포함한다고 가정한다.

| 기호 | 차원 | 의미 |
|---|---|---|
| $X$ | $n\times d$ | Design Matrix |
| $\mathbf w$ | $d\times1$ | Parameter Vector |
| $\mathbf y$ | $n\times1$ | Observations |
| $\boldsymbol\epsilon$ | $n\times1$ | Error Vector |

### 목적 함수 (Objective Function)

Ordinary Least Squares(OLS)는 잔차 제곱합(Residual Sum of Squares)을 최소화한다.

$$
\hat{\mathbf w}=\arg\min_{\mathbf w}\|\mathbf y-X\mathbf w\|_2^2
$$

Gradient Descent에서 자주 사용하는 목적 함수:

$$
J(\mathbf w)=\frac{1}{2n}\|X\mathbf w-\mathbf y\|_2^2
$$

$1/2$는 미분을 간결하게 만들며 최적해를 변경하지 않는다.

$$
\nabla_{\mathbf w}J=\frac{1}{n}X^\top(X\mathbf w-\mathbf y)
$$

Gradient를 0으로 설정하면 Normal Equation을 얻는다.

$$
X^\top X\hat{\mathbf w}=X^\top\mathbf y
$$

$X$가 Full Column Rank라면 Closed-form Solution이 존재한다.

$$
\hat{\mathbf w}=(X^\top X)^{-1}X^\top\mathbf y
$$

실제 코드에서 역행렬을 직접 계산하는 것은 일반적으로 권장되지 않는다.

## 4. 왜 MSE를 사용하는가? — Maximum Likelihood Estimation

오차가 조건부로 독립적이고 동일한 정규분포를 따른다고 가정한다.

$$
\epsilon_i\mid X\sim\mathcal N(0,\sigma^2)
$$

$$
y_i\mid x_i\sim\mathcal N(w^\top x_i,\sigma^2)
$$

Likelihood Function:

$$
L(w)=\prod_{i=1}^n\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(y_i-w^\top x_i)^2}{2\sigma^2}\right)
$$

Negative Log-Likelihood:

$$
-\log L(w)=\frac n2\log(2\pi\sigma^2)+\frac{1}{2\sigma^2}\sum_{i=1}^n(y_i-w^\top x_i)^2
$$

고정된 양의 분산에서 파라미터와 무관한 상수를 제외하면 잔차 제곱합 최소화 문제가 된다. 따라서 Gaussian Error Model에서 MLE와 OLS의 파라미터 추정은 일치한다. MSE를 사용하는 데 Gaussian Noise가 반드시 필요한 것은 아니지만, 이 가정은 MSE에 확률적 해석을 제공한다.

| 오차 또는 출력 분포 | 대응하는 Negative Log-Likelihood (상수 및 스케일 제외) |
|---|---|
| Gaussian | Squared Error |
| Laplace | Absolute Error |
| Bernoulli | Binary Cross-Entropy |
| Categorical | Categorical Cross-Entropy |
| Poisson | Poisson Negative Log-Likelihood |

이 연결은 Logistic Regression, MLP, LLM에서도 반복적으로 등장한다.

## 5. 통계적 가정 (Statistical Assumptions)

| 가정 | 의미 |
|---|---|
| Linearity | 조건부 평균이 파라미터의 선형 결합으로 표현됨 |
| Exogeneity | $\mathbb E[\epsilon\mid X]=0$ |
| Homoscedasticity | 조건부 오차 분산이 일정함 |
| Uncorrelated Errors | 관측값 사이 오차가 조건부로 비상관 |
| Full Column Rank | 완전한 다중공선성이 없음 |
| Normality | 조건부 오차가 정규분포를 따름 |

### Gauss–Markov Theorem

정규성을 제외한 고전적 조건들이 성립하면 OLS는 BLUE(Best Linear Unbiased Estimator)가 된다.

- Best: 선형 불편 추정량 중 최소 분산을 가짐.
- Linear: 관측값의 선형 결합으로 표현됨.
- Unbiased: 추정량의 기댓값이 실제 파라미터와 일치함.
- Estimator: 미지의 파라미터를 추정하는 통계량.

Best는 모든 ML 모델 중 최고의 예측 성능이라는 뜻이 아니다. 정규성은 OLS의 불편성이나 BLUE 성질에 필수적이지 않으며, 고전적인 유한 표본에서 정확한 t-test 및 F-test를 정당화하는 데 사용된다.

## 6. 학습과 최적화 (Optimization)

Gradient Descent:

$$
\mathbf w_{t+1}=\mathbf w_t-\eta\frac1nX^\top(X\mathbf w_t-\mathbf y)
$$

$\eta$는 Learning Rate이다.

### 정적 예제 (기존 인터랙티브 그래프 대체)

가상 관측값:

| x | y |
|---:|---:|
| 0 | 1.4 |
| 1 | 2.1 |
| 2 | 4.2 |
| 3 | 4.6 |
| 4 | 6.9 |
| 5 | 7.2 |
| 6 | 9.1 |
| 7 | 9.5 |
| 8 | 11.8 |
| 9 | 12.5 |

초기 모델 $\hat y=0.7x+2$와 OLS 최적해를 비교할 수 있다. 각 관측값에서 예측값까지의 수직 거리(부호 있는 차이)가 잔차(Residual)이다. OLS는 이 잔차의 제곱합을 최소화한다. 아래 수치는 가상 데이터에 대한 계산 결과이며 실제 프로젝트 벤치마크가 아니다.

| 모델 | Weight | Bias | MSE | MAE |
|---|---:|---:|---:|---:|
| 초기 모델 | 0.7000 | 2.0000 | 5.9360 | 2.0200 |
| OLS 최적해 | 1.2612 | 1.2545 | 0.1692 | 0.3806 |


### Convexity와 Hessian

$$
H=\nabla^2J(\mathbf w)=\frac1nX^\top X
$$

임의의 벡터 $v$에 대해

$$
v^\top Hv=\frac1n\|Xv\|_2^2\geq0
$$

Hessian은 Positive Semi-definite이고 목적 함수는 Convex하다. 모든 Local Minimum은 Global Minimum이다. Full Column Rank라면 Strictly Convex하므로 유일한 최적해가 존재한다. Deep Neural Network의 비볼록 최적화 문제와 비교되는 특성이다.

## 7. Feature Scaling과 수렴 속도

Positive Definite Hessian의 Condition Number:

$$
\kappa(H)=\frac{\lambda_{\max}(H)}{\lambda_{\min}(H)}
$$

Condition Number가 크면 방향별 곡률 차이가 커지고 Gradient Descent가 지그재그로 움직일 수 있다. 고정 Learning Rate에서 이 이차 목적 함수의 수렴 범위는 다음과 같다 (Full Column Rank 가정).

$$
0<\eta<\frac{2}{\lambda_{\max}(H)}
$$

Standardization:

$$
x'=\frac{x-\mu}{\sigma}
$$

Scaling은 Feature 간 크기 차이를 줄여 Conditioning을 개선할 수 있지만, 강한 상관관계까지 제거하지는 않는다.

## 8. 선형대수 관점에서의 OLS

OLS는 관측 벡터 $\mathbf y$를 $X$의 Column Space에 직교 투영(Orthogonal Projection)하는 문제다. 예측 벡터 $\hat{\mathbf y}=X\hat{\mathbf w}$는 Column Space 위에 있으며 잔차 벡터는 그 공간과 직교한다.

$$
X^\top(\mathbf y-X\hat{\mathbf w})=0
$$

이 식은 Normal Equation과 일치한다. Full Column Rank 조건에서 Projection Matrix는 다음과 같다.

$$
P=X(X^\top X)^{-1}X^\top
$$

$$
\hat{\mathbf y}=P\mathbf y
$$

이 개념은 PCA, SVD 및 Dimensionality Reduction의 기반이 된다.

## 9. 구현 및 시스템 관점 (ML Engineering)

| Solver | 계산 복잡도 | 특징 |
|---|---|---|
| Normal Equation | $O(nd^2+d^3)$ | 간단하지만 수치적 안정성 주의 |
| QR Decomposition | $O(nd^2)$ | 안정적인 직접 풀이 |
| SVD | $O(nd^2)$ | Rank-deficient 문제에도 활용 |
| Batch Gradient Descent | $O(nd)$ / step | 반복적 최적화 |
| Mini-batch SGD | $O(Bd)$ / step | 대규모 데이터 및 점진적 학습 |

일반적인 Dense Matrix 및 $n\geq d$ 기준. $B$는 Batch Size이며 반복 방식의 전체 비용은 반복 횟수에 따라 달라진다.

### 역행렬을 직접 계산하지 않는 이유

Full Column Rank인 $X$에서

$$
\kappa_2(X^\top X)=\kappa_2(X)^2
$$

Normal Equation 구성 시 Condition Number가 제곱되어 Floating-point Arithmetic 오차가 증폭될 수 있다. 실제 구현에서는 QR 또는 SVD 기반 Solver가 일반적으로 더 안정적이다. 예: `numpy.linalg.lstsq()`.

### AI Infrastructure 연결

| 최적화 영역 | 기술적 의미 |
|---|---|
| Vectorization | Python Loop 대신 BLAS 기반 연산 |
| Memory Layout | Cache Locality와 메모리 접근 효율 |
| Batch Processing | 메모리 용량에 따른 학습 전략 |
| Precision | FP32와 FP64의 정확도 및 비용 차이 |
| Distributed Training | 데이터 분할 및 Gradient 집계 |

작은 선형 회귀 모델은 GPU나 분산 학습의 데이터 전송 및 통신 오버헤드가 실제 연산 비용보다 클 수 있다. 모델의 연산 특성이 적절한 인프라 선택을 결정한다.

## 10. Model Evaluation — 추가 학습 섹션

예측 오차와 학습 목적 함수, 통계적 추론은 구분해야 한다. OLS의 학습 손실이 낮아도 미관측 데이터에서 좋은 성능을 보장하지 않는다.

잔차를 $e_i=y_i-\hat y_i$로 정의한다.

| Metric | 수식 | 해석 및 선택 기준 |
|---|---|---|
| MAE | $\frac1n\sum_i\lvert e_i\rvert$ | 원래 Target 단위의 평균 절대 오차. 큰 오차에 MSE보다 덜 민감 |
| MSE | $\frac1n\sum_i e_i^2$ | 큰 오차에 더 큰 패널티. Target 단위의 제곱 |
| RMSE | $\sqrt{\frac1n\sum_i e_i^2}$ | 큰 오차에 민감하면서 Target과 동일한 단위 |
| R² | $1-\frac{\sum_i e_i^2}{\sum_i(y_i-\bar y)^2}$ | 평가 데이터의 평균 예측과 비교한 상대적 제곱오차 감소율. 음수가 될 수 있음 |
| Adjusted R² | $1-(1-R^2)\frac{n-1}{n-p-1}$ | 절편 포함 선형 모델의 표본 내 설명력 비교에 Feature 개수 $p$를 반영 ($n>p+1$) |

Target이 일정하면 일반적인 R² 수식의 분모가 0이 된다. Adjusted R² 역시 독립 테스트 성능을 대체하지 않는다.

### 검증 및 모델 선택

- Train/Validation/Test 분리: 학습, 하이퍼파라미터 선택, 최종 평가에 서로 다른 데이터를 사용한다.
- 독립적인 표본이면 K-fold Cross-Validation을 고려한다. 시계열이면 시간 순서를 지키는 검증, 동일 개체의 반복 관측이면 Group Split을 사용한다.
- Baseline: 학습 데이터의 평균으로 예측하는 모델(MSE 기준) 또는 중앙값으로 예측하는 모델(MAE 기준)과 비교한다.
- Data Leakage: 표준화, 결측값 대체, Feature Selection 등을 각 학습 fold 안에서만 적합한다.
- Residual Analysis: 잔차와 예측값의 관계, 이상치, 이분산성, 시간적 패턴을 확인한다. 잔차의 정규성은 예측 정확도 자체와 구분한다.
- Uncertainty: 필요하면 bootstrap 등을 사용해 평가 지표의 신뢰구간을 추정한다. 데이터 간 의존성이 있다면 그 구조를 보존하는 방법을 사용한다.

## 11. 한계와 대안 모델 선택 (Limitations & Model Selection)

| 문제 | 대안 |
|---|---|
| Multicollinearity | Ridge Regression |
| 불필요한 Feature가 많음 | Lasso Regression |
| 이상치에 민감 | Huber Regression |
| 이분산성 | Weighted Least Squares (분산 구조를 적절히 추정할 수 있을 때) |
| 비선형 관계 | Polynomial Regression, GAM |
| 복잡한 Feature Interaction | Random Forest, Gradient Boosting |
| 이진 분류 | Logistic Regression |

Ridge Regression (L2 Regularization):

$$
J(w)=\|\mathbf y-Xw\|_2^2+\lambda\|w\|_2^2
$$

Lasso Regression (L1 Regularization):

$$
J(w)=\|\mathbf y-Xw\|_2^2+\lambda\|w\|_1
$$

일반적으로 절편은 Regularization에서 제외한다. Bias를 일부 도입하는 대신 Variance를 감소시켜 일반화 성능을 개선할 수 있다.

### Model Improvement vs. Fine-tuning

일반적인 OLS는 사전학습 모델의 Fine-tuning 대상이 아니다. Feature Engineering, Ridge/Lasso의 $\lambda$ 선택, Solver 개선, 새로운 데이터로 재학습하는 방법이 더 적합하다. 하이퍼파라미터는 검증 데이터로 선택하고 최종 테스트 데이터는 선택 과정에서 사용하지 않는다. Pretrained Model Fine-tuning과 PEFT는 이후 신경망 및 Transformer 회차에서 심화한다.

## 12. 실제 산업 활용 사례 (Production ML)

| 분야 | 활용 사례 |
|---|---|
| 자동차 산업 | 주행거리, 연식 기반 중고차 가격 추정 |
| Cloud Infrastructure | 요청량에 따른 CPU 사용량 추정 |
| FinOps | 트래픽과 연산량 기반 인프라 비용 예측 |
| Manufacturing | 공정 변수에 따른 생산량 예측 |
| ML Engineering | 복잡한 모델과 비교하기 위한 Baseline |

AI 서비스의 요청 처리 비용을 추정하는 예:

$$
\text{Cost}=w_0+w_1T_{\text{input}}+w_2T_{\text{output}}
$$

실제 자체 호스팅에서는 Batching, GPU Utilization, KV Cache, 동시 요청 수 등에 의해 비용 구조가 비선형적일 수 있지만 초기 Capacity Planning 기준점으로 유용하다.

Production에서는 Residual Distribution, Data Drift, Feature Distribution과 함께 Latency, Throughput, Memory, Cost를 관찰한다. 모델 변경 전후에는 동일한 평가 데이터와 실행 환경에서 품질 및 시스템 비용을 비교한다.

## 13. Active Recall — 면접 대비

### Q1. 왜 Linear Regression에서는 MSE를 사용하는가? Gaussian Noise와 MLE의 관계를 설명하라.

<details>
<summary>모범 답안</summary>

독립적인 Gaussian Error를 가정하면 Negative Log-Likelihood가 파라미터와 무관한 상수 및 잔차 제곱합의 양의 상수배로 구성된다. 따라서 Likelihood 최대화는 잔차 제곱합 최소화와 동일하다.

</details>

### Q2. OLS가 BLUE가 되기 위한 조건은 무엇이며, 오차의 정규분포가 반드시 필요한가?

<details>
<summary>모범 답안</summary>

선형 모델, 조건부 평균이 0인 오차, 등분산성, 비상관 오차, Full Column Rank 등의 고전적 조건이 필요하다. 정규성은 BLUE의 필수 조건이 아니며 고전적인 정확한 유한 표본 통계적 추론에 활용된다.

</details>

### Q3. Normal Equation의 Closed-form Solution이 존재하는데도 QR이나 SVD를 사용하는 이유는 무엇인가?

<details>
<summary>모범 답안</summary>

$X^\top X$를 구성하면 2-norm Condition Number가 제곱되어 수치적 오차가 증폭될 수 있다. QR은 더 안정적인 Least Squares 풀이를 제공하며 SVD는 Rank-deficient 문제와 Pseudoinverse 계산에도 활용할 수 있다.

</details>

## 14. References

- [An Introduction to Statistical Learning](https://www.statlearning.com/) — Chapter 3: Linear Regression. 통계적 가정, 모델 해석, 신뢰구간.
- [Mathematics for Machine Learning](https://mml-book.github.io/) — Chapter 9: Linear Regression. 선형대수, 확률분포, MLE, Bayesian Regression.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/) — Chapter 3: Linear Methods for Regression. Shrinkage, Ridge, Lasso.
- [Scikit-learn — Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)
- [Scikit-learn — Regression Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)
- [NumPy — Least Squares Solver](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)
- [Stanford CS229 — Machine Learning](https://cs229.stanford.edu/)

## 핵심 정리

- Linear Regression은 입력이 아니라 파라미터에 대해 선형인 모델이다.
- Gaussian Error 가정에서 MLE와 OLS의 파라미터 추정 결과는 동일하다.
- OLS는 Gauss–Markov 조건에서 BLUE 성질을 가진다.
- OLS는 Column Space에 대한 직교 투영이다.
- 실제 구현에서는 수치적 안정성과 Solver 선택이 중요하다.
- 학습 손실, 검증 성능, 통계적 추론, 운영 비용은 서로 다른 평가 대상이다.

## Next Issue — #002 Logistic Regression

Gaussian Distribution에서 Bernoulli Distribution으로 넘어가 Sigmoid, Log-Odds, Binary Cross-Entropy의 등장 이유를 수학적으로 유도하고 `DSLR` 프로젝트와 연결한다. 분류 모델의 평가 및 Hyperparameter Tuning도 다룬다.
