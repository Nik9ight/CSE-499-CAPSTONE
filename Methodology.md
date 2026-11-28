# 3. Methodology

> **Scope of this draft.** This section describes the model implemented by `LViTN`, with `JointGuidanceRouter` included in the main architecture as requested. We use its spatially varying `region` mode, all four language groups, selective previous-stage memory, and the zero-update candidate. These choices retain the remaining architecture settings in `Config.py` and `model_settings.py`. The checked-in router switch is currently `off`; this document does not change it. Appendix A records implementation details and unresolved study information separately from the manuscript text. No experimental performance or novelty claim is inferred from the source code.

## 3.1. Problem formulation and framework overview

We consider text-conditioned, two-dimensional medical image segmentation. Let the training set be $\mathcal{D}=\{(I_i,d_i,Y_i)\}_{i=1}^{N}$, where $I_i\in\mathbb{R}^{3\times H\times W}$ is an image, $d_i$ is its associated description, and $Y_i\in\{0,1\}^{H\times W}$ is a binary foreground mask. The three image channels represent the RGB input used by the implementation. The network predicts one foreground logit per pixel:

$$
Z_i=f_{\theta,\phi}(I_i,d_i),\qquad
P_i=\sigma(Z_i),\qquad
\widehat{Y}_{i,u}=\mathbf{1}[P_{i,u}>\xi],
\tag{1}
$$

where $u$ indexes a pixel, $\sigma$ is the sigmoid function, and $\xi$ is the decision threshold. Parameters $\phi$ belong to the frozen language encoder; $\theta$ contains the trainable segmentation components and the visual backbone after its initial freeze period. Descriptions are inputs during both training and inference. Ground-truth masks supervise training and validation, but do not enter the segmentation forward pass.

Our design addresses three computational requirements. First, language representations from different encoder depths must be available to visual features at different spatial scales. Second, each visual location must be able to control the contributions of language and information from the preceding visual stage. Third, the decoder must reconstruct a full-resolution mask from a backbone whose finest output is at one-quarter resolution. We address these requirements through hierarchical text fusion, joint guidance routing, and a decoder with shallow image-derived skips.

The network first extracts a four-level visual pyramid and four groups of language features. A learnable frequency module processes each visual feature map before tokenization. Four transformer stages then refine the visual tokens in sequence. Within every transformer block, the router combines four language-conditioned responses, a response from the preceding stage when available, and a zero-update response. Self-attention and a feed-forward network subsequently refine the routed tokens. An atrous spatial pyramid pooling module processes the third-stage skip, and a convolutional decoder combines all four stages with two higher-resolution image features.

```mermaid
flowchart LR
    I[Image] --> B[ConvNeXt feature pyramid]
    D[Description] --> T[Frozen CXR-BERT]
    T --> G[Four learned language groups]
    B --> S1[Frequency module + cascade stage 1]
    B --> S2[Frequency module + cascade stage 2]
    B --> S3[Frequency module + cascade stage 3]
    B --> S4[Frequency module + cascade stage 4]
    G --> S1
    G --> S2
    G --> S3
    G --> S4
    S1 -->|previous-stage tokens| S2
    S2 -->|previous-stage tokens| S3
    S3 -->|previous-stage tokens| S4
    S3 --> A[ASPP]
    S4 --> U[Decoder with five upsampling blocks]
    A --> U
    S2 --> U
    S1 --> U
    I --> E[Full- and half-resolution stems]
    E --> U
    U --> P[Foreground logits]
```

**Figure 1.** Data flow of the segmentation model. Every cascade stage contains two transformer blocks with joint guidance routing. Previous-stage memory is the final token sequence of the immediately preceding stage for the same image. All four language groups are available at every stage. The diagram omits training-only auxiliary prediction heads and the feature alignment loss for clarity.

We use $s\in\{1,2,3,4\}$ for a visual stage, $b\in\{1,2\}$ for a transformer block within a stage, $g\in\{1,2,3,4\}$ for a language group, and $n$ for a visual token. Batch indices are omitted in architecture equations. Spatial feature maps use channel-first notation, while token sequences use token-by-channel notation. The operator $\operatorname{cat}$ denotes concatenation along the feature dimension, $\odot$ denotes elementwise multiplication with broadcasting where necessary, and $\operatorname{LN}$ denotes normalization across a token's channels.

## 3.2. Frozen language encoding and hierarchical text fusion

A single final-layer language representation restricts the visual network to one encoder depth. To expose representations from several depths, we retain all twelve transformer-layer outputs of the language encoder and combine them into four ordered groups. We use the pretrained `microsoft/BiomedVLP-CXR-BERT-specialized` model, which was developed for chest X-ray language processing. [CXR-BERT model card](https://huggingface.co/microsoft/BiomedVLP-CXR-BERT-specialized); [Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing](https://arxiv.org/abs/2204.09817).

Each description is tokenized, truncated, and padded to $L=80$ positions. Let $m\in\{0,1\}^{L}$ be its attention mask, with $m_\ell=1$ for an unpadded position. The frozen encoder produces

$$
\{H^{(\ell)}\}_{\ell=1}^{12}
=E_{\phi}(d,m),\qquad
H^{(\ell)}\in\mathbb{R}^{L\times D},\quad D=768.
\tag{2}
$$

The non-contextual embedding output is excluded. The encoder remains in evaluation mode, including during segmentation training, and its outputs are computed without gradient tracking. The model uses contextual token features from the BERT core rather than the pretrained model's separate sentence-projection head.

The groups contain layers $(1,2,3)$, $(4,5,6)$, $(7,8,9)$, and $(10,11,12)$. Within each group, three trainable scalar parameters determine a normalized mixture:

$$
\omega_{g,k}
=\frac{\exp(a_{g,k})}{\sum_{j=1}^{3}\exp(a_{g,j})},
\qquad
T_g=\sum_{k=1}^{3}\omega_{g,k}H^{(3(g-1)+k)},
\quad T_g\in\mathbb{R}^{L\times768}.
\tag{3}
$$

All $a_{g,k}$ are initialized to zero, so each group initially averages its three constituent layers. These weights are learned across the dataset and shared across samples and token positions. The resulting twelve fusion parameters remain trainable even though the language encoder is frozen.

The ordered groups define different encoder-depth ranges; the architecture does not impose a specific linguistic interpretation on each range. Every visual stage receives all four $T_g$ through the router. A separate alignment objective retains the fixed correspondence between visual stage $s$ and language group $g=s$, as described in Section 3.6.

## 3.3. Visual pyramid, frequency processing, and tokenization

### 3.3.1. Multiscale visual features

We use ConvNeXt-Tiny as the visual backbone and retain its four feature stages. The selected `convnext_tiny.in12k_ft_in1k` checkpoint was pretrained on ImageNet-12K and fine-tuned on ImageNet-1K. [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545); [Selected timm checkpoint](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k).

For input $I$, the backbone produces

$$
(F_1,F_2,F_3,F_4)=B_{\theta_B}(I),\qquad
F_s\in\mathbb{R}^{C_s\times h_s\times w_s},\qquad
(h_s,w_s)=\left(\frac{H}{2^{s+1}},\frac{W}{2^{s+1}}\right).
\tag{4}
$$

The channel widths are $(C_1,C_2,C_3,C_4)=(96,192,384,768)$. We use $H=W=224$ for training. The transformer preserves the spatial resolution of each backbone feature map, giving the following dimensions.

| Stage $s$ | Backbone stride | Spatial size | Width $C_s$ | Tokens $N_s=h_sw_s$ | Previous-stage memory |
| --- | --- | --- | --- | --- | --- |
| 1 | 4 | $56\times56$ | 96 | 3,136 | Unavailable |
| 2 | 8 | $28\times28$ | 192 | 784 | $3,136\times96$ |
| 3 | 16 | $14\times14$ | 384 | 196 | $784\times192$ |
| 4 | 32 | $7\times7$ | 768 | 49 | $196\times384$ |

### 3.3.2. Learnable frequency residual

Before tokenization, a frequency module gives each stage a trainable way to change the contribution of spatial variation above a smooth low-pass component. Let $\mathcal{F}_2$ denote the two-dimensional discrete Fourier transform, $\mathcal{S}$ the frequency shift that places the zero-frequency component at the center, and $(p,q)$ a frequency-grid location. For each stage, we define

$$
\sigma_s=\operatorname{softplus}(\rho_s),\qquad
G_s(p,q)=\exp\left(
-\frac{(p-\lfloor h_s/2\rfloor)^2+(q-\lfloor w_s/2\rfloor)^2}{2\sigma_s^2}
\right).
\tag{5}
$$

The Gaussian is shared across channels within a stage. Its coordinates are measured in frequency-grid bins. We initialize $\rho_s=\log(\exp(5)-1)$, giving $\sigma_s=5$. The low-frequency component and enhanced feature map are

$$
F_s^{\mathrm{low}}
=\operatorname{Re}\left[
\mathcal{F}_2^{-1}\left(
\mathcal{S}^{-1}\left(G_s\odot\mathcal{S}(\mathcal{F}_2(F_s))\right)
\right)\right],
\qquad
\widetilde{F}_s
=F_s+\gamma_s\odot(F_s-F_s^{\mathrm{low}}).
\tag{6}
$$

Here $\gamma_s\in\mathbb{R}^{C_s}$ is a trainable channel-wise coefficient initialized to zero. The module therefore starts as the identity map. Positive coefficients increase the contribution of the high-frequency complement; negative coefficients reduce it. The coefficients are unconstrained, so the operation is a learnable signed residual rather than a guaranteed sharpening filter. Fourier operations are evaluated in float32 before the output is restored to the input datatype.

### 3.3.3. Resolution-preserving tokens

Each enhanced feature map passes through a learned $1\times1$ convolution and is flattened into a sequence. A learned positional embedding is then added:

$$
X_s^{(0)}
=\operatorname{Flatten}_{hw}\!\left(\operatorname{Conv}_{1\times1,s}(\widetilde{F}_s)\right)+E_s,
\qquad X_s^{(0)},E_s\in\mathbb{R}^{N_s\times C_s}.
\tag{7}
$$

The patch size is one feature-map pixel, so tokenization introduces no further downsampling and no classification token. Positional embeddings are initialized with a truncated normal distribution of standard deviation $0.02$. For the alternative square resolutions used at inference, the positional embeddings are reshaped into their training grids and bilinearly interpolated to the new grids.

## 3.4. Cascade transformers with joint guidance routing

Assigning one language group permanently to each visual stage fixes the language depth available at every location in that stage. Joint guidance routing instead exposes several responses to each visual token and learns their relative contributions. The same selection also governs information from the preceding stage, allowing language and visual memory to compete within one normalized set of weights.

Each stage contains two independently parameterized transformer blocks. Each block applies joint guidance, visual self-attention, and a feed-forward network in that order. The final output of a stage is

$$
V_s=\operatorname{LN}_s^{\mathrm{out}}(X_s^{(2)}),
\qquad V_s\in\mathbb{R}^{N_s\times C_s}.
\tag{8}
$$

For $s>1$, both blocks in stage $s$ use the same previous-stage sequence $V_{s-1}$ as memory. This sequence is computed from the current image, remains connected to the training graph, and is not a persistent memory bank.

### 3.4.1. Attention and guidance candidates

The attention branches use eight heads. For a query sequence $Q_0$ and source sequence $K_0$, let the learned affine maps $q_j$, $k_j$, and $v_j$ produce head-$j$ queries, keys, and values. Multi-head attention is defined as

$$
\begin{aligned}
A_j(Q_0,K_0;m)
&=\operatorname{softmax}_{\mathrm{keys}}\!\left(
\frac{q_j(Q_0)k_j(K_0)^\top}{\sqrt{d_s}}+\mathcal{M}(m)
\right)v_j(K_0),\\
\operatorname{MHA}(Q_0,K_0;m)
&=o\!\left(\operatorname{cat}_{j=1}^{8}A_j(Q_0,K_0;m)\right),
\qquad d_s=C_s/8.
\end{aligned}
\tag{9}
$$

The affine map $o$ projects the concatenated heads to $C_s$ channels. The additive mask $\mathcal{M}(m)$ is zero at valid text positions and $-\infty$ at padding positions, broadcast over queries. It is omitted for visual memory and self-attention. This is the scaled dot-product attention construction. [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

Consider one block, suppressing its stage and block subscripts, and let $X\in\mathbb{R}^{N_s\times C_s}$ be its input. The four language candidates are

$$
R_g
=\lambda_{\mathrm{text}}\odot
\operatorname{LN}_{\mathrm{text}}^{\mathrm{post}}
\left(\operatorname{MHA}_{\mathrm{text}}
\left(\operatorname{LN}_{\mathrm{text}}^{\mathrm{pre}}(X),T_g;m\right)\right),
\qquad g=1,\ldots,4.
\tag{10}
$$

All $R_g$ have shape $N_s\times C_s$. Within a block, the four groups share the text-attention parameters, post-attention normalization, and channel-wise scale $\lambda_{\mathrm{text}}$. Each group nevertheless has a separate attention softmax over its own $L$ token positions. The groups are not concatenated into a single text-attention sequence. Keys and values are projected directly from their 768-dimensional language features.

For stages $s>1$, the memory candidate is computed in parallel:

$$
R_{\mathrm{mem}}
=\lambda_{\mathrm{mem}}\odot
\operatorname{LN}_{\mathrm{mem}}^{\mathrm{post}}
\left(\operatorname{MHA}_{\mathrm{mem}}
\left(\operatorname{LN}_{\mathrm{mem}}^{\mathrm{pre}}(X),V_{s-1}\right)\right).
\tag{11}
$$

Memory attention uses independent parameters and projects keys and values from $C_{s-1}$ to the current attention width. It attends to all previous-stage tokens without spatially resizing that sequence. Both Equations (10) and (11) query the block input $X$; the memory response is not conditioned on an already-updated language residual. At stage 1, $R_{\mathrm{mem}}$ is set to zero and excluded from routing.

The last candidate is $R_{\varnothing}=0$. We collect the six sources in the fixed order $\mathcal{C}=(1,2,3,4,\mathrm{mem},\varnothing)$, yielding a tensor $R\in\mathbb{R}^{N_s\times6\times C_s}$. All attention-residual scales $\lambda$ are learned per channel and initialized to $0.1$, following the LayerScale parameterization. [Going Deeper with Image Transformers](https://arxiv.org/abs/2103.17239).

### 3.4.2. Spatially varying source selection

The router scores each candidate using the current visual token and that candidate's response. Let $\operatorname{LN}_0$ denote layer normalization without learned affine parameters. For token $n$ and source $c$, the score is

$$
e_{n,c}
=w^{\top}\operatorname{GELU}\!\left(
W_v\operatorname{LN}_0(X_n)+b_v
+W_r\operatorname{LN}_0(R_{n,c})
\right)+\beta_c.
\tag{12}
$$

Here $W_v,W_r\in\mathbb{R}^{64\times C_s}$, $b_v,w\in\mathbb{R}^{64}$, and $\beta\in\mathbb{R}^{6}$. The visual projection includes a bias, whereas the candidate projection and scalar scoring projection do not. Projection and scoring parameters are shared across the six sources within a block; each source has its own scalar bias. Different blocks have independent routers. The source biases start at zero and the final scoring weights use a zero-mean normal initialization with standard deviation $0.02$, giving initially small, input-dependent score differences.

For the main model, the available-source set is $\mathcal{A}_1=\{1,2,3,4,\varnothing\}$ at stage 1 and $\mathcal{A}_s=\mathcal{C}$ for stages 2–4. The weights are

$$
\pi_{n,c}
=\begin{cases}
\displaystyle
\frac{\exp(e_{n,c}/\tau)}{\sum_{j\in\mathcal{A}_s}\exp(e_{n,j}/\tau)},
&c\in\mathcal{A}_s,\\[6pt]
0,&c\notin\mathcal{A}_s,
\end{cases}
\qquad \tau=1.
\tag{13}
$$

The masked softmax is evaluated in float32. It gives nonnegative weights that sum to one across available sources at each visual token. In `region` mode, Equation (12) is applied separately at every location. Thus, “region” refers to the receptive field represented by a token; the router does not first partition the image into explicit regions or receive region labels.

The combined guidance residual and updated tokens are

$$
\Delta X_n=\eta\sum_{c\in\mathcal{A}_s}\pi_{n,c}R_{n,c},
\qquad
X^{\mathrm{guide}}=X+\operatorname{DP}_{p}(\Delta X),
\qquad \eta=1.
\tag{14}
$$

The zero candidate allows the softmax to allocate weight to no guidance update. Its own response is exactly zero, so assigning more weight to it can attenuate the contributions of the other candidates. It does not suppress the identity path, subsequent self-attention, or the feed-forward network. Its score may still depend on the visual token through Equation (12).

Routing is differentiable and dense: the model computes all four language responses and the available memory response before mixing them. It does not implement hard top-$k$ selection or conditional computation. The router replaces the alternative adaptive-gated guidance path in the implementation. The main model therefore uses `use_adaptive_gated_fusion=False`.

### 3.4.3. Visual refinement and stochastic depth

Following guidance, the block models interactions among current-stage visual tokens and applies a channel-wise nonlinear transformation:

$$
\begin{aligned}
\overline{X}
&=X^{\mathrm{guide}}+
\operatorname{DP}_{p}\!\left[
\lambda_{\mathrm{sa}}\odot\operatorname{LN}_{\mathrm{sa}}^{\mathrm{post}}
\left(\operatorname{MHA}_{\mathrm{sa}}(U,U)\right)\right],
\quad U=\operatorname{LN}_{\mathrm{sa}}^{\mathrm{pre}}(X^{\mathrm{guide}}),\\
X^{\mathrm{out}}
&=\overline{X}+\operatorname{DP}_{p}\!\left[
\lambda_{\mathrm{ff}}\odot
\operatorname{FFN}(\operatorname{LN}_{\mathrm{ff}}(\overline{X}))
\right],\\
\operatorname{FFN}(U)&=\operatorname{GELU}(UW_1+b_1)W_2+b_2.
\end{aligned}
\tag{15}
$$

The final line uses affine maps applied independently to token vectors, with $W_1\in\mathbb{R}^{C_s\times4C_s}$ and $W_2\in\mathbb{R}^{4C_s\times C_s}$. Self-attention uses pre- and post-normalization, whereas the feed-forward branch uses pre-normalization only. Its channel-wise residual scale also starts at $0.1$. Attention dropout and feed-forward dropout are zero in the main configuration.

The stochastic-depth operator drops an entire residual branch per sample during training:

$$
\operatorname{DP}_{p}(U)
=\begin{cases}
\displaystyle\frac{z}{1-p}U,\quad z\sim\operatorname{Bernoulli}(1-p),&\text{training},\\
U,&\text{inference}.
\end{cases}
\qquad
p_{s,b}=0.2\,\frac{2(s-1)+(b-1)}{7}.
\tag{16}
$$

The drop probability increases linearly from 0 to 0.2 across the eight cascade blocks. One stochastic-depth draw applies to the combined guidance residual in Equation (14); the individual candidates are not dropped independently. The self-attention and feed-forward calls use separate draws with the same block-specific probability.

## 3.5. Spatial context aggregation and mask reconstruction

### 3.5.1. Atrous spatial pyramid pooling on the third-stage skip

The transformer outputs are reshaped into spatial maps $S_s\in\mathbb{R}^{C_s\times h_s\times w_s}$. To provide several convolutional context scales at a common resolution, we apply atrous spatial pyramid pooling (ASPP) to $S_3$. The module follows the parallel atrous and image-pooling construction used in DeepLabv3, with the branch widths and dilation rates specified below. [Rethinking Atrous Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1706.05587).

Let $\mathcal{C}_{k,r}$ denote a convolution of kernel size $k$ and dilation $r$, followed by batch normalization and ReLU. Each ASPP branch produces 384 channels. Its output is

$$
\begin{aligned}
A_0&=\mathcal{C}_{1,1}(S_3),\\
A_r&=\mathcal{C}_{3,r}(S_3),\qquad r\in\{1,3,6,9\},\\
A_{\mathrm{pool}}&=\mathcal{I}_{h_3,w_3}
\left(\mathcal{C}_{1,1}(\operatorname{GAP}(S_3))\right),\\
\widetilde{S}_3&=\operatorname{Dropout2D}_{0.1}
\left(\mathcal{C}_{1,1}^{\mathrm{proj}}
\left(\operatorname{cat}[A_0,A_1,A_3,A_6,A_9,A_{\mathrm{pool}}]\right)\right).
\end{aligned}
\tag{17}
$$

Here $\operatorname{GAP}$ averages the spatial dimensions, and $\mathcal{I}_{h,w}$ denotes bilinear interpolation with `align_corners=False`. Padding equal to the dilation preserves each atrous branch's spatial size. The four $3\times3$ branches span nominal kernel extents of 3, 7, 13, and 19 feature-grid positions. These are the dilated kernel extents, not the full network receptive fields.

Concatenating six branches produces 2,304 channels, which the projection reduces to 384. ASPP therefore preserves the $14\times14$ third-stage skip dimensions. The deepest $7\times7$ feature map $S_4$ enters the decoder directly; ASPP is not applied to that map.

### 3.5.2. Decoder with multiscale skips

The decoder progressively increases spatial resolution while combining a coarse representation with a same-resolution skip. We use the two-dimensional configuration of MONAI's `UnetrUpBlock`, with residual convolution blocks and batch normalization. These are UNETR-style decoder components; the visual encoder remains the ConvNeXt–cascade architecture defined above. [UNETR: Transformers for 3D Medical Image Segmentation](https://arxiv.org/abs/2103.10504).

For input $A$ and skip $B$, define the upsampling operation

$$
\mathcal{U}(A,B)
=\mathcal{R}\!\left(
\operatorname{cat}[\operatorname{TConv}_{2\times2,\,\mathrm{stride}=2}(A),B]
\right).
\tag{18}
$$

The transposed convolution halves the input channel width and doubles the spatial dimensions. The residual block $\mathcal{R}$ uses two $3\times3$ convolutions. Its first convolution is followed by batch normalization and LeakyReLU with negative slope $0.01$; its second is followed by batch normalization. A $1\times1$ convolution with batch normalization projects the concatenated input to the output width before residual addition, followed by LeakyReLU. These operations describe the imported MONAI block used by this implementation.

The first three decoder levels are

$$
D_3=\mathcal{U}_3(S_4,\widetilde{S}_3),\qquad
D_2=\mathcal{U}_2(D_3,S_2),\qquad
D_1=\mathcal{U}_1(D_2,S_1).
\tag{19}
$$

Their dimensions are $D_3\in\mathbb{R}^{384\times14\times14}$, $D_2\in\mathbb{R}^{192\times28\times28}$, and $D_1\in\mathbb{R}^{96\times56\times56}$ for a $224\times224$ image. Thus, the decoder combines the four cascade stages while retaining the finer spatial organization of the shallower features.

### 3.5.3. High-resolution image features and prediction heads

The backbone does not provide skips at full or half image resolution. We obtain these features through a shallow stem applied directly to the preprocessed image:

$$
E^{\mathrm{full}}=\operatorname{ReLU}\!\left(
\operatorname{BN}(\operatorname{Conv}_{3\times3,\,3\rightarrow24}(I))\right),
\qquad
E^{\mathrm{half}}=\operatorname{ReLU}\!\left(
\operatorname{BN}(\operatorname{Conv}_{3\times3,\,24\rightarrow48}^{\mathrm{stride}=2}
(E^{\mathrm{full}}))\right).
\tag{20}
$$

Both convolutions use padding one. Two additional upsampling blocks combine these features with $D_1$:

$$
U^{\mathrm{half}}=\mathcal{U}_{\mathrm{half}}(D_1,E^{\mathrm{half}}),\qquad
U^{\mathrm{full}}=\mathcal{U}_{\mathrm{full}}(U^{\mathrm{half}},E^{\mathrm{full}}),\qquad
Z=\operatorname{Conv}_{1\times1,\,24\rightarrow1}(U^{\mathrm{full}}).
\tag{21}
$$

The intermediate outputs have 48 channels at $112\times112$ and 24 channels at $224\times224$. This path supplies full-resolution image features to the final prediction stage and learns both remaining upsampling steps.

During training, separate $1\times1$ heads also predict logits from $D_1$ and $D_2$:

$$
Z_{\mathrm{aux1}}=\mathcal{I}_{H,W}
\left(\operatorname{Conv}_{1\times1}(D_1)\right),\qquad
Z_{\mathrm{aux2}}=\mathcal{I}_{H,W}
\left(\operatorname{Conv}_{1\times1}(D_2)\right).
\tag{22}
$$

The auxiliary logits are bilinearly resized to the full target resolution before computing the loss. The main and auxiliary heads return logits; sigmoid is applied by the loss or inference procedure. Each head's output bias is initialized to $\log(0.01/0.99)\approx-4.595$. This specifies a low-foreground bias prior, not a measured foreground prevalence or an exact initial prediction after the nonzero convolutional weights are applied.

## 3.6. Learning objective

We combine pixel-level segmentation supervision, stage-wise visual–text alignment, and intermediate decoder supervision. The segmentation term encourages agreement with the foreground mask. The alignment term connects global visual summaries to the corresponding language-depth groups. Auxiliary heads provide segmentation gradients to two intermediate decoder resolutions.

### 3.6.1. Dice–focal segmentation loss

Let a batch contain $B$ images and let $M=HW$ denote the number of pixels per image. For logits $Z$, set $p_{i,u}=\sigma(Z_{i,u})$ and let $y_{i,u}$ denote the corresponding target after preprocessing and any training augmentation. Source masks are binary; the implemented grid distortion can introduce fractional targets, as detailed in Section 3.7. The soft Dice loss is

$$
\mathcal{L}_{\mathrm{Dice}}(Z,Y)
=\frac{1}{B}\sum_{i=1}^{B}
\left[
1-\frac{2\sum_{u=1}^{M}p_{i,u}y_{i,u}+\epsilon}
{\sum_{u=1}^{M}p_{i,u}+\sum_{u=1}^{M}y_{i,u}+\epsilon}
\right],\qquad \epsilon=10^{-5}.
\tag{23}
$$

The denominator uses unsquared predictions and targets. Dice is computed independently for each image and then averaged, rather than forming one overlap ratio across the batch.

The focal term reduces the contribution of confidently classified pixels. To specify the actual logit-based computation, define $q_{i,u}=\sigma(-(2y_{i,u}-1)Z_{i,u})$. We use

$$
\mathcal{L}_{\mathrm{Focal}}(Z,Y)
=\frac{1}{BM}\sum_{i=1}^{B}\sum_{u=1}^{M}
q_{i,u}^{2}\left[\operatorname{softplus}(Z_{i,u})-y_{i,u}Z_{i,u}\right],
\qquad
\mathcal{L}_{\mathrm{seg}}=\mathcal{L}_{\mathrm{Dice}}+\mathcal{L}_{\mathrm{Focal}}.
\tag{24}
$$

For binary targets, Equation (24) is equivalently the mean of $-(1-p^{\star}_{i,u})^2\log p^{\star}_{i,u}$, where $p^{\star}_{i,u}=y_{i,u}p_{i,u}+(1-y_{i,u})(1-p_{i,u})$. The focusing exponent is two and no additional foreground/background balancing factor is supplied. This is the binary focal construction introduced by Lin et al., combined with Dice at equal weight. [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002). The implementation uses MONAI's `DiceFocalLoss`; Equation (24) also specifies its computation when augmentation produces fractional targets, without assuming the binary-only equivalence in that case. [MONAI DiceFocalLoss source](https://github.com/Project-MONAI/MONAI/blob/dev/monai/losses/dice.py).

### 3.6.2. Stage-wise visual–text alignment

To connect the visual hierarchy to the language-depth hierarchy, we pool each final cascade sequence and project it into the 768-dimensional language space. For sample $i$ and stage $s$,

$$
v_{i,s}=W_s^{\mathrm{align}}
\left(\frac{1}{N_s}\sum_{n=1}^{N_s}V_{i,s,n}\right)+b_s^{\mathrm{align}},
\qquad
t_{i,s}=\frac{\sum_{\ell=1}^{L}m_{i,\ell}T_{i,s,\ell}}
{\max(1,\sum_{\ell=1}^{L}m_{i,\ell})}.
\tag{25}
$$

Here $W_s^{\mathrm{align}}\in\mathbb{R}^{768\times C_s}$ is an independent learned projection for each stage. Text pooling excludes padding but includes any tokenizer special tokens marked valid by the attention mask. Visual pooling uses the stage output before ASPP and decoding.

The alignment loss, called `peal_loss` in the implementation, is

$$
\mathcal{L}_{\mathrm{align}}
=\frac{1}{4B}\sum_{s=1}^{4}\sum_{i=1}^{B}
\left[
1-\frac{v_{i,s}^{\top}t_{i,s}}
{\max(\|v_{i,s}\|_2,\epsilon_a)\max(\|t_{i,s}\|_2,\epsilon_a)}
\right],\qquad \epsilon_a=10^{-8}.
\tag{26}
$$

This objective compares each visual stage to its assigned language group, irrespective of the router's location-specific selections. It uses matched image–description pairs without negative pairs or a contrastive batch denominator. The term updates the visual alignment projections and the visual feature path. It also updates the language-fusion weights through $t_{i,s}$ and through the guidance responses, while the underlying BERT parameters remain frozen. Consequently, the fused text target is learned rather than fixed throughout training.

### 3.6.3. Deep supervision and total loss

The auxiliary heads use the same Dice–focal objective as the main head. Their normalized weighted loss is

$$
\mathcal{L}_{\mathrm{deep}}
=\frac{
0.5\,\mathcal{L}_{\mathrm{seg}}(Z_{\mathrm{aux1}},Y)
+0.3\,\mathcal{L}_{\mathrm{seg}}(Z_{\mathrm{aux2}},Y)
}{0.5+0.3}.
\tag{27}
$$

The weight 0.5 belongs to the head originating at quarter resolution, and 0.3 belongs to the head originating at one-eighth resolution. Both are supervised against the full-resolution mask after logit interpolation. The overall training objective is

$$
\boxed{
\mathcal{L}
=\mathcal{L}_{\mathrm{seg}}(Z,Y)
+0.2\,\mathcal{L}_{\mathrm{align}}
+0.3\,\mathcal{L}_{\mathrm{deep}}
}.
\tag{28}
$$

After normalization, the effective coefficients of the two auxiliary segmentation losses are 0.1875 and 0.1125. No separate entropy, load-balancing, sparsity, or supervised source-selection loss is applied to the router. Its parameters receive gradients through the segmentation and feature alignment objectives. Auxiliary prediction heads are evaluated only during training; the implementation's validation loss therefore excludes $\mathcal{L}_{\mathrm{deep}}$.

## 3.7. Input preparation and optimization

### 3.7.1. Image, mask, and description preparation

Images are read as RGB arrays and paired with binary masks by filename. Every positive mask value is mapped to foreground. Image intensities are first scaled to $[0,1]$, then resized to $224\times224$ with bilinear interpolation. Masks are resized using nearest-neighbor interpolation. The images are subsequently normalized channel-wise:

$$
I'_{c,u}=\frac{I^{\mathrm{scaled}}_{c,u}-\mu_c}{s_c},
\qquad
\mu=(0.485,0.456,0.406),\quad
s=(0.229,0.224,0.225).
\tag{29}
$$

During training, augmentations are inserted between resizing and normalization. The implemented image-intensity transforms are contrast adjustment with gamma in $[0.8,1.2]$ at probability 0.3, random intensity scaling with factor parameter 0.1 at probability 0.3, and Gaussian noise with mean zero and standard-deviation parameter 0.02 at probability 0.15.

When geometric augmentation is enabled, the transform pipeline additionally applies random right-angle rotation with probability 0.5, horizontal and vertical flips independently with probability 0.5 each, rotation within approximately $\pm30^{\circ}$ with probability 0.25, and grid distortion with probability 0.15 and distortion limits $[-0.1,0.1]$. The geometric transforms are applied jointly to the image and mask. Although resizing and arbitrary-angle rotation explicitly use nearest-neighbor interpolation for masks, grid distortion leaves the MONAI interpolation default unchanged. In the inspected library version, that default is bilinear for both keys and can produce fractional mask values; the loader does not rebinarize them afterward.

The description is read from the split-specific CSV file and is not rewritten by these transforms. The spatial-language implications of this behavior are recorded in Appendix A; geometric consistency of the text is not established by transforming the image and mask together.

Validation and test preprocessing use the deterministic scaling, resizing, and normalization operations. MixUp and CutMix are disabled for paired image–description training. Each CSV must supply an `Image`–`Description` mapping for every input image, and the model requires at least one valid token per description.

### 3.7.2. Parameter updates and learning-rate schedule

We optimize the trainable components using AdamW with weight decay $10^{-4}$. The head parameter group includes the cascade stages, routers, text-fusion weights, frequency modules, decoder, shallow stems, and prediction and alignment heads. Its base learning rate is $3\times10^{-4}$; the backbone's base rate is $3\times10^{-5}$. The optimizer uses its default moment coefficients $(0.9,0.999)$ and numerical stabilizer $10^{-8}$. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).

The visual backbone is initialized from pretrained weights and frozen for the first five epochs. Its parameters are then unfrozen for joint fine-tuning. The language encoder remains frozen for the entire procedure and is excluded from the optimizer. The alignment projections, text-fusion parameters, and other newly introduced components are trained from the start.

Let $e$ be the zero-based epoch index, $E=201$ the maximum number of epochs, $E_w=5$ the warmup duration, and $\eta_j^0$ the base rate of optimizer group $j\in\{\mathrm{head},\mathrm{backbone}\}$. The epoch-level schedule is

$$
\eta_j(e)=
\begin{cases}
\eta_j^0\left(0.01+0.99\dfrac{e}{E_w}\right),&0\le e<E_w,\\[7pt]
\eta_{\min}+\dfrac{\eta_j^0-\eta_{\min}}{2}
\left[1+\cos\left(\pi\dfrac{e-E_w}{E-E_w}\right)\right],&E_w\le e\le E,
\end{cases}
\qquad \eta_{\min}=10^{-6}.
\tag{30}
$$

The second expression reaches its endpoint after the final scheduler step if all planned epochs are completed. The shared absolute minimum means the two parameter groups do not retain an exact 10:1 learning-rate ratio throughout cosine decay. The configuration uses batch size 16, mixed float16 precision, and seed 42. These are configuration values, not claims that a particular experiment completed all 201 epochs.

The training loop selects the checkpoint with the highest validation Dice score computed from globally accumulated pixel counts at threshold 0.5, without test-time augmentation. Early stopping monitors the same score with patience 20 and minimum improvement $5\times10^{-4}$. The checkpoint callback tracks the highest score, whereas the early-stopping counter requires the configured minimum improvement to reset.

## 3.8. Inference and validation-based threshold selection

### 3.8.1. Single-pass prediction

At inference, an image and its associated description follow the same feature extraction, routing, and decoding path as during training. Language-fusion weights and router parameters are fixed, and stochastic depth and dropout are disabled. The main head produces $Z$, which is converted to probabilities and thresholded using Equation (1). The auxiliary segmentation heads do not run. The implementation still computes the pooled alignment features, but they are not needed to form the predicted mask.

The `native` evaluation option performs one forward pass at the model's configured input size and uses $\xi=0.5$. Here “native” refers to the model resolution, ordinarily $224\times224$, rather than the original acquisition resolution. The test loader resizes both images and masks before evaluation, so the reported masks and metrics refer to that resized grid unless an additional external restoration step is specified.

### 3.8.2. Multiscale and flip averaging

The configured augmented inference path uses scales $\mathcal{S}=\{192,224,256\}$ and transformations $\mathcal{F}=\{\mathrm{id},\mathrm{horizontal},\mathrm{vertical}\}$. For resize operator $\mathcal{R}_a$, flip operator $\mathcal{T}_f$, and return interpolation $\mathcal{I}_{H,W}$, the averaged probability map is

$$
\overline{P}(I,d)
=\frac{1}{|\mathcal{S}|\,|\mathcal{F}|}
\sum_{a\in\mathcal{S}}\sum_{f\in\mathcal{F}}
\mathcal{I}_{H,W}\!\left[
\mathcal{T}_f^{-1}\!\left(
\sigma\!\left(f_{\theta,\phi}(\mathcal{T}_f(\mathcal{R}_a(I)),d)\right)
\right)\right].
\tag{31}
$$

This procedure uses nine forward passes. Each prediction is converted to probabilities, unflipped, and resized to the preprocessed image grid before averaging. It averages probabilities rather than logits or thresholded masks. Each scale produces its own backbone and cascade grids, with interpolated positional embeddings. The text remains unchanged across all scale and flip variants.

After training, the calibration callback reloads the selected checkpoint and evaluates candidate thresholds on validation images using the configured inference procedure. For $\Xi=\{0.30,0.35,0.40,0.45,0.50,0.55,0.60\}$, it selects

$$
\xi^{\star}=\underset{\xi\in\Xi}{\operatorname{argmax}}\;
\frac{1}{N_{\mathrm{val}}}\sum_{i=1}^{N_{\mathrm{val}}}
\operatorname{Dice}\!\left(\mathbf{1}[\overline{P}_i>\xi],Y_i\right).
\tag{32}
$$

For binary masks $A$ and $Y$, $\operatorname{Dice}(A,Y)=2|A\cap Y|/(|A|+|Y|)$ when the denominator is nonzero. A pair of empty masks receives score one. Threshold calibration averages these per-image scores, so it uses macro Dice; this differs from the globally accumulated Dice used to select the checkpoint. If several candidate thresholds achieve the same maximum, the implementation retains the first one in the ordered candidate list.

The chosen threshold, augmentation setting, and inference sizes are saved with the training session and reused for test evaluation. No threshold is chosen from test masks. If a calibration file is absent, the test script falls back to threshold 0.5. It reports both macro and global Dice and intersection-over-union, keeping the two aggregation conventions distinct.

## Appendix A. Implementation provenance and author verification notes

This appendix is an audit trail for the working draft. It should be separated from the paper's methodology when preparing a venue-specific submission.

### A.1. Main architecture represented in this document

The main configuration combines the resolved constructor settings with the requested inclusion of the router. The only override needed relative to the checked-in architecture configuration is `router_config["mode"] = "region"`; adaptive gated fusion is already disabled. The term `LViTN` identifies the implemented model class without introducing an unverified expansion of the separate `GRACE` label found in runner metadata.

| Component or setting | Value described in the methodology |
| --- | --- |
| Input / output | $3\times224\times224$ image and paired description / one foreground logit channel |
| Visual backbone | `convnext_tiny.in12k_ft_in1k`, pretrained |
| Language encoder | `microsoft/BiomedVLP-CXR-BERT-specialized`, frozen |
| Language features | 12 contextual layers, 768 channels, maximum 80 token positions |
| Text fusion | Four learned groups of three consecutive layers |
| Cascade | Four stages, two blocks per stage, eight heads, FFN expansion 4 |
| Frequency module | Enabled at every stage; initial Gaussian width 5; zero initial channel residual |
| Guidance | `JointGuidanceRouter`, `mode="region"`, `language="all"` |
| Memory and abstention | `memory="selective"`, `allow_none=True`, previous-stage attention enabled |
| Router parameters | Hidden width 64; temperature 1; residual multiplier 1 |
| Alternative adaptive gate | Disabled; mutually exclusive with enabled routing |
| Visual refinement | Self-attention and FFN enabled |
| Regularization | Cascade DropPath from 0 to 0.2; LayerScale initialization 0.1; attention/FFN dropout 0 |
| ASPP | Stage-3 skip; 384 input/output channels; dilations $(1,3,6,9)$; dropout 0.1 |
| Decoder | Three backbone-skip upsampling blocks plus two image-stem upsampling blocks |
| Auxiliary objectives | Alignment weight 0.2; deep-supervision weight 0.3; auxiliary weights $(0.3,0.5)$ in code order `(aux2, aux1)` |
| Main optimization | AdamW; head LR $3\times10^{-4}$; backbone LR $3\times10^{-5}$; weight decay $10^{-4}$ |
| Schedule | Five warmup epochs; backbone frozen for five epochs; at most 201 epochs |
| Batch / precision / seed | 16 / `16-mixed` / 42 |
| Augmented inference | Sizes $(192,224,256)$; identity, horizontal flip, vertical flip |

`Config.pretrain=False` does not control the backbone initialization in the present training path: `LViTLightningModule` defaults to `backbone_pretrained=True`, and `train_model.py` does not override that argument. Likewise, the legacy dictionary returned by `get_CTranS_config()` is retained for API compatibility but is not consumed by the `LViTN` constructor. Its patch sizes and transformer depth must not replace the settings reported above.

### A.2. Source-to-method correspondence

| Methodological content | Implementation source |
| --- | --- |
| Frozen text encoder and hierarchical layer fusion | [nets/LViT_new.py](nets/LViT_new.py), `TextEncoder`, `HierarchicalTextFusion` |
| Backbone features, cascade wiring, alignment pooling | [nets/LViT_new.py](nets/LViT_new.py), `get_backbone_features`, `LViTN.forward` |
| Frequency equations and position handling | [nets/ViT2.py](nets/ViT2.py), `FrequencyModule`, `CascadeViTStage` |
| Parallel language and memory responses; refinement | [nets/ViT2.py](nets/ViT2.py), `CascadeViTBlock._routed_guidance`, `CascadeViTBlock.forward` |
| Candidate availability, scores, softmax, residual mixture | [nets/routing.py](nets/routing.py), `JointGuidanceRouter` |
| ASPP, decoder, image stems, and auxiliary heads | [nets/LViT_new.py](nets/LViT_new.py), `ASPP2D`, `LViTN` |
| Losses, parameter freezing, optimizer, schedule | [lightning_module.py](lightning_module.py), `LViTLightningModule` |
| Resolved constructor and router settings | [model_settings.py](model_settings.py), [Config.py](Config.py) |
| Preprocessing, text tokenization, and loading | [Load_Dataset.py](Load_Dataset.py), [data_module.py](data_module.py) |
| Checkpoint selection and stopping | [train_model.py](train_model.py) |
| Validation threshold calibration | [callbacks.py](callbacks.py), `ThresholdSweepCallback` |
| Nine-pass inference and metric aggregation | [test_model.py](test_model.py), `tta_inference`, `evaluate` |

The descriptions of imported decoder operations and implicit loss defaults were additionally checked against the locally installed MONAI source, version 1.5.2. Locally installed versions observed during drafting were PyTorch 2.8.0+cu128, timm 1.0.27, Transformers 5.8.1, and PyTorch Lightning 2.6.1. These observations do not establish which versions produced an earlier experiment; `requirements.txt` does not pin them.

### A.3. Supported routing controls, outside the main method

The code contains several controls that can support future ablations. Their existence does not establish that an experiment has been run or that any variant improves performance.

| Control | Computation relative to the main router |
| --- | --- |
| `mode="uniform"` | Uniform weights over the available candidates |
| `mode="static"` | Learned source biases, shared across images and locations within each block |
| `mode="image"` | Normalize tokens first, average normalized visual and candidate features over spatial positions, then score; one weight vector is broadcast across the image |
| `mode="fixed"` | Assigned language group alone at stage 1; equal weights on assigned language and memory at later stages when selective memory is available |
| `language="assigned"` | Restrict the routing simplex to the stage-assigned language group plus otherwise available memory and zero candidates |
| `memory="always"` | Exclude memory from the softmax and add its full scaled response outside the mixture |
| `memory="off"` | Disable the previous-stage candidate |
| `allow_none=False` | Remove the zero-update candidate |
| `mode="off"` | Use the separate legacy guidance path, with stage-assigned text followed by previous-stage attention |

The routed fixed control is not identical to the legacy `off` path: the former builds parallel responses and averages selected candidates, whereas the latter updates text and memory sequentially. Disabling the router therefore changes more than the trainability of the source weights. Restricting `language` masks routing availability but does not avoid computing the four text responses in the current implementation.

Evaluation-only interventions include uniform or fixed replacement, spatial averaging of already-computed routing weights, shuffling the spatial weights within an image, and forcing the zero-update candidate. Averaging the final region weights is distinct from `mode="image"`, which pools normalized features before the nonlinear score and softmax. These distinctions should be preserved in any ablation description.

### A.4. Information to verify before submission

1. **Description provenance — [TO VERIFY].** The author confirms that paired descriptions will be available at inference. The repository contains image-specific descriptions, including laterality, infected-area counts, and upper/middle/lower location terms. Their annotation or generation procedure, annotator qualifications where applicable, and any use of segmentation masks in producing them are not documented in the inspected implementation. Report those facts explicitly; do not call the descriptions clinician-written reports or independently obtained text without evidence.

2. **Spatial augmentation and description consistency — [TO VERIFY].** `data_module.py` enables geometric augmentation by default when `Config.geometric_augmentation` is absent, as in the checked-in configuration. Image/mask rotations and flips leave the description unchanged. Flip-based inference also retains unchanged text. Because the prompts contain spatial language, document the actual experimental policy and its implications. If spatial transforms were disabled or descriptions were transformed consistently in a separate run, obtain that run's settings before changing the manuscript. This draft reports the inspected behavior and does not silently correct it.

3. **Dataset identity and split construction — [TO VERIFY].** The local `data/qata` folders contain 6,074 training, 1,071 validation, and 2,113 test images, with matching mask counts and a description entry for each image. These are local inventory counts, not a verified official dataset protocol. `data/qata/split_dataset.py` describes a seeded 15% image-level validation split from a training directory at another path. It does not establish patient-level separation, the history of these particular folders, or the absence of related-image leakage. Verify the dataset version, official attribution, split construction, and patient grouping before reporting the study protocol.

4. **Executable experiment entry points — [TO VERIFY].** The current working tree is missing `experiments.py`, `flop_counter.py`, and `experiment_io.py`, which are imported by the training or evaluation scripts. The architecture and loss paths remain inspectable, but an end-to-end run is not established by this draft. The saved `I0` run configuration describes a separate image-only setting and is not evidence for the full router model. Use the actual router experiment's saved configuration and checkpoint to confirm reported training details.

5. **Experimental claims and provenance — [TO VERIFY].** Supply the completed runs, hardware, exact package versions, model-selection records, and any measurements needed for efficiency or accuracy claims. The supplied implementation supports a mathematical description of its computation; it does not by itself establish empirical benefit, clinical validity, or originality relative to prior work. The manuscript above intentionally contains no invented scores, ablation outcomes, or clinical conclusions.

6. **Grid-distortion mask interpolation — [TO VERIFY].** The current `RandGridDistortiond` call does not specify separate image and label interpolation modes. MONAI 1.5.2 defaults to bilinear interpolation for both, so this transform can turn binary labels into fractional training targets. Confirm whether this was the behavior in the reported run or whether a different experimental version explicitly used nearest-neighbor mask sampling. Equations (23) and (24) retain the inspected loss computation, including its behavior on fractional targets; this document does not change the augmentation code.
