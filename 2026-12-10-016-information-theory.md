# Daily ML Review #016 — Entropy, Cross-Entropy & KL Divergence

2026-12-10 · Information Theory · 학습 시간 10~15분

## 1. 등장 배경과 사용 이유

1948년 Claude Shannon은 메시지의 의미와 별개로 불확실성과 정보량을 수학적으로 정의했다. ML에서는 이 틀이 분류 손실, 언어 모델의 다음 토큰 예측, 지식 증류, 확률분포 근사에 사용된다. 어제의 MLE는 관측 데이터의 우도를 최대화했고 MAP는 Prior를 추가했다. 오늘은 같은 목적함수를 분포 사이의 차이라는 관점에서 해석한다.

## 2. 정보량과 엔트로피 (Entropy)

사건의 자기정보량(Self-information)은 $I(x)=-\log p(x)$이다. 독립 사건의 확률은 곱해지므로 정보량은 더해진다. 자연로그의 단위는 nat, 밑이 2이면 bit다.

$$H(P)=-\sum_x p(x)\log p(x)=\mathbb E_P[I(X)]$$

이산 분포에서 $0\log0=0$으로 정의한다. 가능한 결과가 K개라면 엔트로피는 0에서 $\log K$ 사이이며 균등분포에서 최대다.

| Bernoulli 성공 확률 | 엔트로피(bit) |
|---:|---:|
| 0 또는 1 | 0 |
| 0.1 또는 0.9 | 0.469 |
| 0.5 | 1 |

확률 0.01인 사건은 약 6.64bit의 정보를 제공한다. 드문 사건은 관측했을 때 정보량이 크지만, 엔트로피는 모든 사건의 평균이다. 연속형 데이터의 미분 엔트로피(Differential Entropy)는 음수가 될 수 있고 좌표 단위에도 의존하므로 이산 엔트로피와 동일하게 해석하면 안 된다.

## 3. Cross-Entropy와 KL Divergence

실제 분포 P와 모델 분포 Q가 같은 결과 공간에 정의되어 있다고 하자.

$$H(P,Q)=-\sum_x p(x)\log q(x)$$

$$D_{KL}(P\|Q)=\sum_x p(x)\log\frac{p(x)}{q(x)}$$

두 식을 정리하면 다음 핵심 항등식을 얻는다.

$$\boxed{H(P,Q)=H(P)+D_{KL}(P\|Q)}$$

KL은 Gibbs 부등식에 의해 0 이상이며 P와 Q가 거의 모든 곳에서 같을 때 0이다. 대칭이 아니고 삼각부등식도 만족하지 않아 거리(metric)는 아니다. P가 양의 확률을 부여하는 사건에 Q가 0을 부여하면 KL은 무한대다.

예를 들어 P=(0.8,0.2)라면 다음과 같다(자연로그).

| 모델 Q | Cross-Entropy | KL(P‖Q) |
|---|---:|---:|
| (0.8,0.2) | 0.5004 | 0 |
| (0.5,0.5) | 0.6931 | 0.1927 |
| (0.99,0.01) | 0.9291 | 0.4287 |

정답에 높은 확률을 부여하는 것뿐 아니라 잘못된 확신을 피하는 것이 중요하다. P가 고정되어 있으면 Cross-Entropy 최소화는 KL 최소화와 같다. Shannon의 소스 코딩 관점에서는 Q에 맞춘 이상적인 코드의 평균 길이가 P에 맞춘 코드보다 KL만큼 길어진다(밑 2, 이상적 코드 길이 기준).

## 4. Logistic Regression에서 Transformer까지

이진 분류에서 $p_\theta(y=1\mid x)=\sigma(z)$, $z=w^Tx+b$라면 Bernoulli likelihood의 음의 로그는 다음과 같다.

$$\ell=-y\log\hat p-(1-y)\log(1-\hat p)$$

이것이 Binary Cross-Entropy(BCE)다. 다중 클래스에서는 logits $z_k$를 Softmax로 변환한다.

$$q_k=\frac{e^{z_k}}{\sum_j e^{z_j}},\qquad \ell=-\sum_k y_k\log q_k$$

One-hot label이라면 정답 클래스 c에 대해 $\ell=-\log q_c$이다. 조건부 데이터 분포를 고정하면 평균 NLL 최소화는 입력에 대한 평균 조건부 KL 최소화와 같다. 표본 평균이 모집단 기대값을 잘 근사하려면 대표성 있는 데이터가 필요하다. 독립 표본은 일반적인 가정이지만 시계열·문장 내부 토큰은 독립일 필요가 없으며 조건부 likelihood로 모델링한다.

Softmax와 Cross-Entropy를 합성하면 gradient가 간단해진다.

$$\frac{\partial\ell}{\partial z_k}=q_k-y_k$$

Hessian은 $\operatorname{diag}(q)-qq^T$로 양의 준정부호다. 따라서 logits에 대한 손실은 볼록하지만 신경망 전체 파라미터에 대해서는 일반적으로 비볼록이다. 이 gradient는 확률 오차를 직접 반영한다. Logistic Regression에서 구현한 BCE가 Transformer의 토큰 손실로 확장되는 이유다.

수치 안정성을 위해 확률을 먼저 계산하고 로그를 취하기보다 LogSumExp를 사용한다.

$$\ell=-z_c+m+\log\sum_j e^{z_j-m},\quad m=\max_j z_j$$

큰 logits에서 exp overflow를 피한다. FP16/BF16 학습에서도 reduction과 손실 계산의 정밀도를 확인해야 한다.

## 5. 연구 심화 — KL의 방향과 Variational Inference

어제 배운 VI는 $D_{KL}(q_\phi\|p(\theta\mid D))$를 최소화한다. 반면 MLE는 데이터 분포 P에서 모델 Q로 향하는 KL을 최소화한다. 방향이 달라지면 근사 결과도 달라진다.

| 방향 | 제한된 근사 분포에서 흔한 경향 |
|---|---|
| KL(P‖Q) | P의 여러 모드를 포괄하는 mass-covering |
| KL(Q‖P) | P의 밀도가 낮은 영역을 피하는 mode-seeking |

예를 들어 두 봉우리를 가진 P를 단일 Gaussian Q로 근사하면 전자는 두 봉우리를 넓게 덮고 후자는 한 봉우리에 집중할 수 있다. 이는 분포 계열과 최적화 조건에 따른 경향이지 보편적인 정리는 아니다.

$$\log p(D)=\mathrm{ELBO}+D_{KL}(q_\phi\|p(\theta\mid D))$$

Evidence가 고정되어 있으므로 ELBO 최대화는 해당 KL 최소화와 같다. VAE에서도 이 관계가 잠재변수의 posterior 근사에 사용된다.

Jensen–Shannon Divergence는 $M=(P+Q)/2$에 대해 $JS(P,Q)=\tfrac12 KL(P\|M)+\tfrac12 KL(Q\|M)$이다. 대칭이고 자연로그 기준 0~ln 2로 제한된다. 분포 모니터링에 유용하지만 표본이 적거나 binning이 달라지면 추정값이 불안정하다.

Mutual Information은 $I(X;Y)=D_{KL}(p(x,y)\|p(x)p(y))=H(Y)-H(Y\mid X)$이다(이산형). 독립이면 0이며 비선형 의존성도 포착할 수 있지만 고차원 추정은 어렵고 인과관계를 의미하지 않는다.

## 6. 모델 개선 — Knowledge Distillation

사전학습 Teacher의 logits를 Student에게 전달할 때 온도 T를 사용한다.

$$p_T=\operatorname{softmax}(z_{teacher}/T),\quad q_T=\operatorname{softmax}(z_{student}/T)$$

$$\mathcal L=(1-\alpha)CE(y,q_1)+\alpha T^2D_{KL}(p_T\|q_T)$$

T가 높아지면 분포가 평평해져 정답 외 클래스의 상대적 유사성도 전달된다. $T^2$는 높은 온도에서 작아지는 gradient 크기를 보정하는 관례적 계수다. Teacher는 보통 frozen 상태이며 Student만 최적화한다. 동일한 클래스 또는 토큰 공간이 전제된다. 다른 tokenizer를 쓰면 단순 토큰별 KL은 적용하기 어렵다.

데이터는 목표 도메인과 기존 능력 유지용 표본을 포함하고, Teacher 오류·중복·오염을 검사한다. T, alpha, learning rate, 학습 스텝은 validation으로 선택한다. Student가 사전학습 모델이면 fine-tuning이기도 하지만, 증류 자체가 반드시 fine-tuning인 것은 아니다. 고전 ML의 정규화 강도 선택은 hyperparameter tuning이다.

증류 전 Student, hard-label 학습 Student, 증류 Student, Teacher를 같은 평가셋에서 비교한다. 기존 능력의 회귀 및 catastrophic forgetting을 별도 테스트한다. Teacher 추론 비용을 줄이려면 logits 캐싱을 고려하되 전체 vocabulary 저장 비용과 top-k 근사의 정보 손실을 측정한다. Label smoothing은 균등분포를 일부 섞는 대안이지만 Teacher의 입력별 지식을 전달하지 않으며 calibration 개선도 보장되지 않는다.

## 7. Model Evaluation

| 지표 | 수식 및 의미 | 한계 |
|---|---|---|
| NLL | $-\frac1N\sum_i\log q(y_i\mid x_i)$ | 확률 품질 평가, 과신에 민감 |
| Accuracy | $\frac1N\sum_i\mathbf1[\hat y_i=y_i]$ | 확률 품질·불균형을 숨김 |
| Brier score (binary) | $\frac1N\sum_i(q_i-y_i)^2$ | 확률 오차 평가, 극단적 오류에 NLL보다 덜 민감 |
| ECE | $\sum_b\frac{n_b}{N}|acc_b-conf_b|$ | confidence calibration, bin 선택에 민감 |
| Perplexity | $\exp(NLL_{token})$ | tokenizer·평가 corpus가 다르면 직접 비교 곤란 |

NLL과 Brier는 proper scoring rule로 실제 분포를 보고하는 것이 기대 손실을 최소화한다. ECE는 reliability diagram과 함께 보고, 희귀 클래스 및 도메인별 calibration도 확인한다. Temperature scaling은 별도 calibration set에서 T를 학습하며 양의 T에서는 argmax가 변하지 않는다. 분포 이동 이후에는 calibration이 유지된다는 보장이 없다.

언어 모델의 Perplexity(PPL)는 다음과 같다.

$$PPL=\exp\left(-\frac1N\sum_{t=1}^N\log q(x_t\mid x_{<t})\right)$$

NLL 2.3이면 PPL은 약 9.97이다. 이는 기하평균 역확률이지 매 토큰에 정확히 10개 후보가 있다는 뜻은 아니다. 낮은 PPL은 사실성, 추론 능력, instruction following을 보장하지 않는다. Padding은 제외하고 동일한 tokenizer, context window, 문서 경계 및 token-weighted aggregation을 사용한다.

| 가상 분류 예시 | Accuracy | NLL | ECE |
|---|---:|---:|---:|
| Class-prior baseline (균형 데이터) | 50% | 0.693 | 0.00 |
| Student | 85% | 0.48 | 0.12 |
| Distilled Student | 85% | 0.39 | 0.06 |

예시 수치는 실제 실험이 아니다. 정확도가 같아도 확률 품질이 다를 수 있으며, baseline의 ECE가 낮다고 유용한 모델이라는 뜻은 아니다.

검증은 train/validation/calibration/test를 분리하고 사용자·문서 단위 group split 또는 시간 순서 split을 적용한다. 중복 문서와 benchmark contamination을 확인하며 test를 온도 선택에 사용하지 않는다. 동일 표본에서 모델 간 차이를 paired bootstrap으로 추정하되 문서나 사용자 단위 상관을 보존한다. train NLL은 감소하지만 validation NLL이 증가하면 과적합을 의심한다. 오류 분석에서는 높은 confidence의 오답, 희귀 클래스, 긴 문맥, 도메인별 NLL을 확인한다.

## 8. Production ML / AI Infrastructure

LLM의 vocabulary 크기를 V, batch를 B, sequence length를 L이라 하면 전체 logits 텐서는 B×L×V다. B=8, L=2048, V=50000, BF16(2 bytes)라면 logits 하나만 1.6384GB(약 1.53GiB)다. gradient, activation, optimizer state는 별도다. 전체 logits를 메모리에 materialize하지 않는 fused linear-cross-entropy, chunking, vocabulary parallelism이 필요한 이유다. 단순 fused softmax만으로 출력 projection의 전체 logits 저장이 반드시 사라지는 것은 아니다.

Vocabulary parallelism에서는 shard별 최대값과 exp 합을 collective reduction으로 결합해 정확한 global normalization을 계산할 수 있다. 메모리는 줄지만 통신 비용이 추가된다. 증류로 작은 Student를 배포하면 모델 크기와 연산량을 줄일 수 있으나 실제 속도는 memory bandwidth, KV cache, batch 및 하드웨어에 의존한다.

| 운영 평가 | 확인 항목 |
|---|---|
| Latency | TTFT, inter-token latency, p95/p99 |
| Throughput | tokens/sec, requests/sec, 동일 동시성 |
| Memory | peak VRAM/RAM, KV cache, logits |
| Cost | GPU 시간, 요청당 비용, Teacher 학습 비용 |
| Quality | NLL/PPL, task metrics, calibration, 회귀 테스트 |

실제 적용 사례는 모바일·CPU용 분류 모델 증류와 LLM 서빙이다. 모니터링에서는 예측 엔트로피와 JS drift를 조기 경보로 활용할 수 있지만, 낮은 엔트로피는 높은 정확도의 증거가 아니다. 정답이 늦게 도착하면 먼저 입력·출력 drift를 관찰하고 이후 실제 NLL과 calibration을 검증한다. 모델·tokenizer·평가 corpus·temperature·정밀도 설정을 함께 버전 관리한다.

## 9. Active Recall

**Q1. Cross-Entropy 최소화와 KL 최소화가 동일해지는 조건은 무엇인가?**

<details><summary>답변</summary>

실제 분포 P가 고정되어 있고 동일한 결과 공간에서 Q를 최적화할 때 H(P)는 상수다. H(P,Q)=H(P)+KL(P‖Q)이므로 두 최적화의 해가 같다.

</details>

**Q2. Accuracy가 동일한 두 모델의 NLL이 다른 이유는?**

<details><summary>답변</summary>

Accuracy는 argmax만 보지만 NLL은 정답에 부여한 확률 전체를 평가한다. 특히 확신에 찬 오답은 큰 손실을 받는다.

</details>

**Q3. LLM에서 vocabulary가 커지면 Cross-Entropy 계산이 시스템 병목이 되는 이유는?**

<details><summary>답변</summary>

전체 logits의 저장량은 O(BLV)이며 normalization도 vocabulary 전체를 대상으로 한다. Fused linear-cross-entropy나 chunking으로 메모리를 줄이고 vocabulary parallelism으로 분산할 수 있지만 통신·재계산 비용을 고려해야 한다.

</details>

## 10. References

- [Shannon (1948), A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)
- [Deep Learning, Chapter 3 — Probability and Information Theory](https://www.deeplearningbook.org/contents/prob.html)
- [Blei et al., Variational Inference: A Review for Statisticians](https://arxiv.org/abs/1601.00670)
- [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [Guo et al., On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- [PyTorch CrossEntropyLoss 공식 문서](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

다음 회차 제안: Bias–Variance Trade-off & Generalization. 이전 #015의 예고에 따라 이번 주제를 선정했다. 예시 수치는 교육용이며 참고 링크는 실시간 접속 검증하지 않았다. 외부 저장소는 수정하지 않았다.
