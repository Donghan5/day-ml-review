# Daily ML Review #023 — Batch Normalization & Layer Normalization

2026-12-17 · Deep Learning Foundations · 10~15분

> **복원본** · 기존 학습 기록에서 확인한 주제를 바탕으로 2026-12-17에 다시 작성했다. 수치 예시는 별도 표시가 없는 한 설명용 계산이다.

**왜 CNN에서는 BatchNorm을, Transformer에서는 LayerNorm과 RMSNorm을 주로 사용할까?** 같은 입력 하나를 고정하고 그 옆에 놓인 샘플만 바꿔 보자. 어느 층에서 결과가 달라지는지 설명할 수 있으면 학습과 추론 환경의 차이도 진단할 수 있다.

## 1. 정규화가 풀려는 문제

#021에서 초기화로 첫 순전파의 크기를 맞췄다. #022의 옵티마이저가 가중치를 바꾸면 다음 스텝의 입력 분포도 달라진다. 학습 도중 활성화의 크기와 중심을 조절하는 방법 중 하나가 정규화(Normalization)다.

Ioffe와 Szegedy는 2015년 Batch Normalization을 제안하며 내부 공변량 변화(Internal Covariate Shift)를 동기로 들었다. 후속 연구인 Santurkar 등은 최적화 과정에서 손실과 기울기가 얼마나 매끄럽게 변하는지에 주목했다. 분포 변화가 감소하는 정도만으로 모든 성능 향상을 설명하기는 어렵다.

평균을 빼는 정규화의 공통식은 다음과 같다. $S$는 통계를 공유할 원소 집합이고 $m=|S|$이다.

$$
\mu=\frac1m\sum_{j\in S}x_j,\quad
v=\frac1m\sum_{j\in S}(x_j-\mu)^2,\quad
y_i=\gamma_i\frac{x_i-\mu}{\sqrt{v+\epsilon}}+\beta_i.
$$

$\epsilon$은 분모가 너무 작아지는 상황을 완화한다. 학습 가능한 $\gamma,\beta$는 정규화된 표현을 다시 확대·축소하고 이동할 수 있게 한다. 이 파라미터가 배치마다 없어진 원래 평균과 분산을 자동으로 복원해 주지는 않는다.

## 2. 통계를 계산하는 축부터 확인한다

| 방법 | 입력 형태 | 평균·크기 계산 범위 | 다른 샘플에 의존하는가 |
|---|---|---|---|
| BatchNorm2d | $[N,C,H,W]$ | 채널별로 $N,H,W$ | 학습 시 의존 |
| LayerNorm | $[B,T,D]$ | 토큰별 마지막 차원 $D$로 설정한 경우 | 없음 |
| RMSNorm | $[B,T,D]$ | 토큰별 $D$의 제곱 평균 | 없음 |
| GroupNorm | $[N,C,H,W]$ | 샘플별로 한 그룹의 채널과 공간축 | 없음 |

CNN은 필터 하나가 여러 공간 위치에 같은 특징을 찾는다. 채널별로 관측을 모으는 BN은 그 구조와 잘 맞는다. 반면 언어 모델에서는 시퀀스 길이와 패딩, 샘플 구성이 달라진다. 토큰별 LN은 해당 토큰의 은닉 차원만 쓴다. 인과적 모델에서 미래 토큰이 정규화 통계에 섞이는 경로도 생기지 않는다. 이는 정규화 축을 $D$로만 설정한 경우의 성질이다.

### 직접 계산해 보기

두 샘플의 특징 벡터가 $A=(1,3)$, $B=(5,7)$이라고 하자. 계산을 단순화하기 위해 $\gamma=1,\beta=0,\epsilon=0$으로 두고 특징별 BN과 샘플별 LN을 비교한다.

- BN에서 첫 특징의 평균은 3, 두 번째는 5다. 각 표준편차는 2이고 $A$의 출력은 $(-1,-1)$이다.
- LN에서 $A$ 내부의 평균은 2, 표준편차는 1이다. 출력은 $(-1,1)$이다.
- $B$만 $(-3,-1)$로 바꾸면 학습 모드 BN에서 $A$의 출력은 $(1,1)$이 된다. LN에서는 여전히 $(-1,1)$이다.

이 실험에서 추론 모드 BN이 저장된 통계를 사용한다면 옆 샘플을 바꿔도 결과가 유지된다. 실제 실험에서는 양의 $\epsilon$을 쓰고 드롭아웃의 무작위성도 통제한다.

## 3. RMSNorm · 평균을 빼지 않으면 무엇이 달라질까

$$
\mathrm{RMSNorm}(x)_i=\gamma_i\frac{x_i}{\sqrt{d^{-1}\sum_jx_j^2+\epsilon}}.
$$

$A=(1,3)$에 같은 조건을 적용하면 $(1/\sqrt5,3/\sqrt5)$가 된다. LN은 모든 성분에 같은 상수를 더해도 중심을 제거하므로 결과가 같다. RMSNorm에는 이 이동 불변성이 없다. 두 방식 모두 양의 상수로 입력을 확대할 때 $\epsilon$의 영향이 작다면 출력 스케일은 거의 유지된다.

평균을 빼는 계산이 사라져도 실제 속도 차이는 커널 융합, 메모리 접근, 텐서 크기에 따라 달라진다. 동일한 하드웨어에서 토큰 처리량과 지연을 측정해야 배포 효과를 판단할 수 있다.

## 4. Research Focus · 야코비안으로 보는 기울기

정규화 집합 하나를 열벡터 $x\in\mathbb R^m$으로 놓자. $P=I-\mathbf1\mathbf1^\top/m$은 평균 제거 행렬이다. $c=Px$, $s=\sqrt{c^\top c/m+\epsilon}$, $\hat x=c/s$로 두면 학습 가능한 변환을 적용하기 전의 미분은

$$
J=\frac{\partial\hat x}{\partial x}
=\frac1s\left(P-\frac{\hat x\hat x^\top}{m}\right).
$$

#013의 행렬 해석과 #021의 기울기 전달을 연결해 보자. $c\ne0$을 가정하고 세 방향으로 나누면 다음과 같다.

| 입력 변화 방향 | 야코비안의 작용 | 의미 |
|---|---|---|
| 모든 원소에 같은 값 $\mathbf1$ | $J\mathbf1=0$ | 공통 이동은 제거된다 |
| 중심화한 입력 $c$ | $Jc=(\epsilon/s^3)c$ | 직교 방향 대비 배율은 $\epsilon/(v+\epsilon)$이다. $v\gg\epsilon$이면 스케일 방향은 상대적으로 강하게 감쇠된다 |
| 두 방향 모두에 직교하는 $u$ | $Ju=u/s$ | 분산이 작으면 이 방향이 증폭될 수 있다 |

두 번째 행은 분산 $v=c^\top c/m=s^2-\epsilon$을 대입하면 바로 나온다. 이 행의 고윳값 $\epsilon/(v+\epsilon)^{3/2}$ 자체는 1보다 클 수 있다. 예를 들어 $\epsilon=10^{-5}$, $v=2\times10^{-5}$이면 약 $60.86$으로 입력 변화가 오히려 증폭된다. 감쇠는 직교 방향의 배율 $1/s$와 비교한 상대적인 표현이다. 두 배율의 비 $\epsilon/(v+\epsilon)$은 $v>0$이면 항상 1보다 작고, $v\gg\epsilon$일수록 감쇠가 강해진다. 세 번째 행의 $u$는 $\mathbf1$과 $c$에 모두 직교하는 $(m-2)$차원 부분공간에 있으므로 $m\ge3$일 때만 존재한다. 2절의 $m=2$ 예시에는 이 방향이 없다. $\epsilon>0$일 때 스케일 방향의 미분이 정확히 0이라고 두면 오차가 생긴다. 실제 역전파에서는 먼저 출력 기울기에 $\gamma$를 원소별로 곱하고 $J^\top$를 적용한다. 학습 모드 BN은 집합에 여러 샘플이 들어가므로 역전파에서도 샘플들이 연결된다.

## 5. 분산 학습 · 유효 배치와 BN 배치

GPU 8개에서 장치당 이미지 2장으로 그래디언트를 4회 누적한 뒤 한 번 갱신한다. 모든 이미지가 같은 가중치를 가진다면 옵티마이저가 한 번에 반영하는 이미지는 $8\times2\times4=64$장이다.

| 설정 | 한 번의 순전파에서 채널당 통계에 쓰이는 값 |
|---|---:|
| 로컬 BN | $2HW$ |
| 8개 장치가 한 그룹인 SyncBatchNorm | $16HW$ |
| 로컬 BN과 4회 기울기 누적 | 여전히 $2HW$ |

누적은 여러 번의 역전파 결과를 더한다. 이미 계산된 정규화 통계를 하나로 합쳐 다시 순전파하지는 않는다. 특히 해상도가 작아지는 후반 층은 $H,W$도 작다. 인접 픽셀의 상관이 높으면 원소 수가 많아도 통계가 불안정할 수 있다.

SyncBatchNorm은 프로세스 그룹 안에서 통계를 동기화하므로 통신과 대기가 생긴다. PyTorch 구현은 DistributedDataParallel에서 프로세스당 GPU 하나를 쓰는 구성만 지원하므로, 위 표의 8개 장치는 8개 프로세스를 전제로 한다. 장치별 원소 수가 다르면 평균은 $\mu=\sum_k n_k\mu_k/\sum_k n_k$로 결합한다. 분산은 그룹별 평균 차이까지 반영해야 한다.

$$
v=\frac{\sum_k n_k\left(v_k+(\mu_k-\mu)^2\right)}{\sum_k n_k}.
$$

각 장치의 분산이 0이어도 두 장치의 평균이 0과 10이고 표본 수가 같다면 전체 분산은 25다. LN도 텐서 병렬화로 은닉 차원이 여러 장치에 나뉘면 해당 축에 대한 통신이 필요할 수 있다.

## 6. 추론과 미세조정

기본적인 BN은 학습 중 배치 통계로 출력을 만들고 이동 통계를 갱신한다. 추론 시에는 저장된 평균과 분산을 사용한다. PyTorch BN은 학습 중 정규화에 쓰는 분산을 편향 추정량(`correction=0`, $n$으로 나눔)으로 계산하고, `running_var` 갱신에는 불편 추정량(`correction=1`, $n-1$로 나눔)을 쓴다. 작은 배치에서 저장 통계를 직접 재현할 때는 이 차이를 반영해야 한다. 작은 데이터로 파인튜닝할 때 가중치의 기울기를 꺼도 학습 모드라면 이동 통계가 계속 바뀔 수 있다. 본체 동결, BN 통계 고정, $\gamma,\beta$ 학습 여부를 따로 기록한다.

저장된 통계가 고정되고 합성곱 바로 뒤에 BN이 있다면 출력 채널별로 두 연산을 결합할 수 있다. 합성곱 출력이 $Wx+b$일 때

$$
a=\frac{\gamma}{\sqrt{v_{\mathrm{run}}+\epsilon}},\qquad
W'=aW,\qquad b'=a(b-\mu_{\mathrm{run}})+\beta.
$$

추론 최적화 전후에 같은 입력을 넣고 최대 절대 오차와 실제 지연을 비교한다. 입력마다 통계를 새로 계산하는 LN에는 이 고정 계수 변환을 그대로 적용할 수 없다.

### Transformer의 Pre-LN과 Post-LN

- Pre-LN은 $y=x+F(\mathrm{LN}(x))$로 쓴다. 국소 야코비안에 $I$가 직접 더해진다.
- Post-LN은 $y=\mathrm{LN}(x+F(x))$로 쓴다. 합쳐진 두 경로 모두 LN의 야코비안을 지난다.

Xiong 등의 초기화 분석은 두 구조의 층별 기울기와 워밍업 필요성이 달라질 수 있음을 보여 준다. 실제로 워밍업을 생략할 수 있는지는 깊이와 옵티마이저, 초기 학습률을 포함해 검증해야 한다.

## 7. Model Evaluation · 배포 전 테스트

이미지 분류 모델을 소규모 데이터에 맞춘다고 하자. 기존 BN 통계 유지, 통계 재추정, SyncBN을 비교한다. GN으로 교체할 때는 기존 체크포인트의 동작도 달라지므로 이를 별도 구조 변경 실험으로 기록한다.

1. 학습 데이터로만 통계를 추정한다. 동일 이미지의 증강본이 검증 세트에 들어가지 않게 하고 새 도메인과 기존 도메인에서 정확도와 음의 로그우도 $-\frac1n\sum_i\log p_i(y_i)$를 비교한다. 후자는 과신한 오답에 큰 벌점을 준다.
2. #019의 보정 문제를 확인하기 위해 신뢰도 구간별 정답률도 본다. 기존 도메인의 성능 하락은 미세조정으로 잃은 능력을 판단하는 근거다.
3. 같은 샘플을 단독으로, 다른 샘플과 함께 추론해 $\max_j |z_j^{(1)}-z_j^{(B)}|$를 비교한다. 수치 허용 범위를 넘으면 평가 모드, 저장 통계 로드, 패딩과 배치 전처리를 차례로 확인한다.
4. 학습에서는 동기화 시간과 이미지 처리량, 배포에서는 배치 1의 p95 지연·최대 메모리를 기록한다. 정확도 차이가 작다면 여러 시드에서 편차와 운영 비용까지 비교한다.

## 8. Active Recall

<details>
<summary>1. 기울기 누적으로 유효 배치를 64로 늘려도 로컬 BN이 불안정한 이유는?</summary>

각 순전파에서 로컬 BN은 해당 장치의 이미지 2장과 공간 위치만 사용한다. 누적은 이후의 파라미터 갱신에 영향을 준다.
</details>

<details>
<summary>2. 추론에서 같은 입력의 결과가 옆 샘플에 따라 크게 달라진다. 무엇을 먼저 볼까?</summary>

평가 모드가 적용됐는지, BN이 저장 통계를 사용하도록 설정됐는지, 체크포인트에 이동 통계가 있는지 확인한다. 드롭아웃과 배치별 전처리도 통제한다.
</details>

<details>
<summary>3. Post-LN의 잔차 경로에서도 평균 이동 방향이 제거될 수 있는 이유는?</summary>

덧셈이 끝난 뒤 정규화가 적용된다. 정규화 입력 전체를 같은 양만큼 이동하는 성분은 평균 제거 행렬의 영공간에 속한다. Pre-LN의 직접 경로에는 이 행렬이 곱해지지 않는다.
</details>

## 참고 문헌

- [Ioffe & Szegedy (2015), Batch Normalization](https://arxiv.org/abs/1502.03167)
- [Ba, Kiros & Hinton (2016), Layer Normalization](https://arxiv.org/abs/1607.06450)
- [Wu & He (2018), Group Normalization](https://arxiv.org/abs/1803.08494)
- [Santurkar et al. (2018), How Does Batch Normalization Help Optimization?](https://arxiv.org/abs/1805.11604)
- [Zhang & Sennrich (2019), Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [Xiong et al. (2020), On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html)
- [PyTorch, BatchNorm2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html) · [SyncBatchNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.SyncBatchNorm.html)

**다음 회차** · #024 Residual Connections & Gradient Flow
