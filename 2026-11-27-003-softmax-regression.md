# Daily ML Review #003 — Multinomial Logistic Regression & Softmax

2026-11-27 · Multiclass Classification · 10–15분

## 1. 등장 배경과 목적
Binary Logistic Regression을 상호 배타적인 K개 클래스에 확장한다. DSLR 기숙사 분류, 이미지 분류, 네트워크 트래픽 분류, LLM 다음 토큰 예측에 연결된다. McFadden의 discrete choice 연구는 multinomial logit의 주요 기반이다. Linear Regression은 Gaussian/Identity, Binary Logistic은 Bernoulli/Sigmoid, Multinomial Logistic은 Categorical/Softmax로 연결된다.

## 2. 데이터와 가정
조건부 Categorical 분포, 관측값의 조건부 독립성, 클래스 간 Log-Odds의 선형성을 가정한다. 입력의 정규성은 필요 없다. 고차원 희소 데이터에는 정규화와 함께 유용하다. 순서가 있는 범주는 ordinal regression, 복잡한 비선형 관계는 feature transformation 또는 비선형 모델을 고려한다. Multiclass는 하나의 정답과 합이 1인 확률을 사용한다. Multi-label은 여러 정답이 가능하며 독립 Sigmoid와 BCE를 사용한다.

## 3. Softmax 유도
$x\in\mathbb R^d$, $W\in\mathbb R^{d\times K}$, $b,z,p\in\mathbb R^K$.

$$z=W^\top x+b,\qquad \log(p_k/p_K)=z_k-z_K$$

확률의 합이 1이라는 조건으로부터

$$p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}$$

두 클래스일 때 $p_1=\sigma(z_1-z_2)$이므로 Sigmoid는 Softmax의 특수한 경우다. Logit [2.5,1.2,-0.8]의 확률은 약 [76.38%,20.82%,2.82%]이다.

## 4. Temperature
$$p_k(T)=\frac{e^{z_k/T}}{\sum_j e^{z_j/T}}$$

양의 T가 낮으면 분포가 집중되고 높으면 균등분포에 가까워진다. Argmax는 변하지 않지만 sampling과 calibration은 달라진다. Entropy는 $-\sum_k p_k\log p_k$이다.

## 5. Categorical Cross-Entropy
One-hot 정답 y의 likelihood는 $\prod_k p_k^{y_k}$이다. Negative log-likelihood는

$$L=-\sum_k y_k\log p_k=-\log p_c$$

| 정답 B의 확률 | Loss |
|---:|---:|
|0.8|0.223|
|0.4|0.916|
|0.01|4.605|

$$H(q,p)=H(q)+D_{KL}(q\|p)$$

실제 분포 q의 entropy는 고정되어 있으므로 기대 Cross-Entropy 최소화는 KL divergence 최소화와 동일하다. Knowledge Distillation, VAE, LLM 학습의 기반이다.

## 6. Gradient와 최적화
$$\frac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j),\qquad J=\operatorname{diag}(p)-pp^\top$$

p=(0.7,0.2,0.1)일 때 Jacobian:

| |z1|z2|z3|
|---|---:|---:|---:|
|p1|0.21|-0.14|-0.07|
|p2|-0.14|0.16|-0.02|
|p3|-0.07|-0.02|0.09|

$$\frac{\partial L}{\partial z_j}=-\sum_i y_i(\delta_{ij}-p_j)=p_j-y_j$$

$$\nabla_W J=\frac1n X^\top(P-Y)$$

SGD, GD, L-BFGS를 적용할 수 있다. 선형 Softmax Regression은 convex이지만 유일한 유한 최적해가 항상 존재하지 않는다.

## 7. Identifiability와 IIA
$$\operatorname{softmax}(z+c\mathbf1)=\operatorname{softmax}(z)$$

공통 상수를 더해도 예측이 같으므로 기준 클래스 고정 또는 제약/정규화를 고려한다. 클래스 간 비율 $p_i/p_j=e^{z_i-z_j}$은 다른 클래스의 logit과 무관하다. IIA는 유사한 선택지가 추가되는 discrete choice 문제에서 한계가 될 수 있다. Nested/Mixed Logit을 고려한다.

## 8. Numerical Stability
$$m=\max_k z_k,\quad \log\sum_k e^{z_k}=m+\log\sum_k e^{z_k-m}$$

$$L=m+\log\sum_k e^{z_k-m}-z_c$$

[1000,999,998]과 [0,-1,-2]의 확률은 동일하며 약 [0.6652,0.2447,0.0900]이다. 직접 exp(1000)을 계산하면 overflow가 발생한다. PyTorch CrossEntropyLoss에는 softmax가 아닌 raw logits를 전달한다. log-softmax와 NLL을 결합한 안정적 계산이다.

## 9. Model Evaluation
클래스별 precision/recall/F1은 해당 클래스를 positive로 보는 방식으로 계산한다.

$$F1_k=\frac{2P_kR_k}{P_k+R_k},\quad F1_{macro}=\frac1K\sum_k F1_k$$

$$F1_{weighted}=\sum_k\frac{n_k}{n}F1_k$$

단일 정답 multiclass에서 모든 클래스를 포함하면 micro-F1=accuracy이다. Macro-F1은 희소 클래스에도 같은 중요도를 주지만 작은 표본에 민감하다. Weighted-F1은 다수 클래스가 지배할 수 있다.

가상 confusion matrix (행 실제, 열 예측):

| |A|B|C|
|---|---:|---:|---:|
|A|90|5|5|
|B|10|30|0|
|C|8|2|0|

Accuracy=120/150=80%, A F1=180/208=0.8654, B F1=60/77=0.7792, C F1=0, macro-F1=0.5482. Majority baseline accuracy=66.7%. C recall=0이므로 accuracy 개선만으로 배포를 결정하면 안 된다.

Top-k accuracy는 정답이 상위 k개 후보에 포함된 비율이다. Multiclass log loss는 정답 확률을 평가한다. Brier score는 $n^{-1}\sum_i\sum_k(p_{ik}-y_{ik})^2$ (클래스 수로 나누지 않는 정의). ECE는 confidence bin별 정확도와 평균 confidence 차이의 가중 평균이며 bin 설정에 민감하고 클래스별 calibration을 놓칠 수 있다.

## 10. 검증과 개선
IID는 stratified split/K-fold, 사용자·서버 반복 관측은 group split, 시간 데이터는 chronological split. 전처리는 train fold에서만 fit. Validation으로 C, class weight, threshold/temperature를 선택하고 test는 최종 평가에 사용한다. Baseline은 majority, class-prior 확률, OvR 모델. 클래스별 오류 및 subgroup을 분석하고 희소 클래스의 표본 수와 bootstrap CI를 함께 확인한다(의존 표본은 그룹/블록 단위). L2/L1, feature scaling, class weighting, interaction features를 고려한다. Class weighting은 확률 보정을 악화시킬 수 있다.

Label smoothing: $q=(1-\epsilon)y+\epsilon\mathbf1/K$. 과도한 확신을 완화할 수 있으나 항상 calibration이나 성능을 개선하지 않는다. Temperature scaling은 validation NLL을 최소화하는 양의 T를 학습하며 모델 가중치는 고정한다. 이는 pretrained fine-tuning이 아니라 calibration이다.

## 11. 대안과 Transfer Learning
|방법|선택 기준|
|---|---|
|Softmax|상호 배타적 클래스, 공동 확률분포|
|One-vs-Rest|독립 binary 모델, 클래스별 학습; 확률 합은 원래 1이 아님|
|Gradient Boosting|복잡한 tabular interaction|
|Neural Network|복잡한 비선형 표현|
|Ordinal Regression|순서형 클래스|

DSLR의 OvR과 multinomial 학습은 동일하지 않다. Pretrained backbone을 동결하고 softmax head만 학습하는 linear probing은 transfer learning의 baseline이다. 이후 partial/full fine-tuning과 비교할 때 동일 split, macro-F1/log loss, 학습 비용, 기존 task 성능을 측정한다. 고전 모델 C 탐색은 hyperparameter tuning이다.

## 12. Production ML / LLM 연결
Dense 추론은 O(dK), 파라미터 메모리는 O(dK), softmax 자체는 O(K). LLM hidden size 4096, vocabulary 50000이면 출력 행렬은 204800000개 파라미터, FP16 약 409.6 MB(390.625 MiB), bias 제외. Weight tying은 별도 저장량을 줄일 수 있지만 출력 연산 자체는 남는다. 토큰당 약 409.6 million FLOPs(곱셈+덧셈을 각각 1로 계산). 실제 latency는 batching, memory bandwidth, kernel, hardware에 의존한다. Tensor parallelism에서는 vocabulary shard의 global max/sum reduction이 필요할 수 있다. Top-k/top-p sampling은 출력 분포를 변경하며 전체 projection 비용을 자동 제거하지 않는다.

다음 토큰 학습은 $L=-\sum_t\log p(x_t|x_{<t})/N$, perplexity=$e^L$ (동일 tokenizer/평가 조건에서 비교). 실제 네트워크 트래픽 분류에서는 클래스별 recall, p95/p99 latency, throughput, memory, cost/request, drift를 모니터링한다. 모델/전처리/label mapping/calibration 버전을 함께 관리한다.

## 13. Active Recall
1. 왜 두 클래스 Softmax는 Sigmoid와 동일하며 Cross-Entropy gradient는 p-y인가?
<details><summary>답변</summary>
두 logit의 차이를 사용하면 sigmoid가 된다. Categorical NLL을 softmax Jacobian으로 미분하고 정답 분포 합이 1이라는 조건을 적용하면 p-y가 된다.
</details>

2. 모든 logit에 1000을 더해도 확률이 같다는 성질을 어떻게 안정적인 구현에 활용하는가?
<details><summary>답변</summary>
최댓값을 빼고 exp를 계산하여 overflow를 피한다. LogSumExp를 사용해 raw logits에서 직접 loss를 계산한다.
</details>

3. Accuracy 80%, macro-F1 0.548, 희소 클래스 recall 0인 모델을 어떻게 개선하고 검증하는가?
<details><summary>답변</summary>
클래스별 오류와 데이터 품질을 확인하고 class weighting/feature 개선을 validation에서 비교한다. Calibration과 비용을 확인하고 독립 test에서 macro-F1, 클래스별 recall, log loss 및 운영 지표를 평가한다.
</details>

## 14. References
- [ISL — Classification](https://www.statlearning.com/)
- [McFadden — Conditional Logit Analysis of Qualitative Choice Behavior](https://eml.berkeley.edu/reprints/mcfadden/zarembka.pdf)
- [Stanford CS229](https://cs229.stanford.edu/)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [Guo et al. (2017), On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
- [Scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

다음 회차: Ridge, Lasso & Elastic Net — Regularization과 Bias–Variance Trade-off.
