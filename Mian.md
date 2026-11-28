## Abstract

Text-guided medical image segmentation requires semantic guidance to adapt to visual features across locations and scales. Assigning a fixed language-depth group to each scale restricts the sources available for local refinement. We propose Joint Guidance Cascade (JGC), a four-stage transformer cascade that refines frequency-adjusted visual features before mask reconstruction. Each stage accesses four groups of frozen CXR-BERT representations and, after the first stage, refined visual memory from the preceding stage. A token-level router jointly weights their attention responses and a zero-update candidate, while an auxiliary alignment objective provides stage-matched supervision. On QaTa-COV19 and MosMedPlus, JGC achieves Dice scores of 91.97% and 82.07%, respectively, exceeding the strongest reproduced baseline, HiMix, by 0.80 and 2.63 percentage points. Ablations on QaTa-COV19 show a 1.85-point gain over the complete image-only pathway and a 0.65-point gain from replacing sequential guidance with joint routing. These results support adaptive integration of language-depth information and visual memory for segmentation with paired image descriptions.

## 1. Introduction

Medical image segmentation delineates anatomical structures and lesions to support quantitative image analysis. Accurate delineation becomes difficult when lesions vary in appearance or have indistinct boundaries [1]. Encoder–decoder architectures such as U-Net [2] combine contextual features with spatial detail, while text-guided methods introduce descriptions as additional semantic information. LViT [3], for example, integrates medical text into segmentation and uses textual information for pseudo-label supervision in its semi-supervised formulation. The use of language introduces a further design question: how to distribute semantic guidance across visual features at different locations and scales.

Existing methods address this question through different fusion locations and input assumptions. GuideDecoder [4] combines independently encoded image and text features during decoding, whereas MMI-UNet [5] performs visual–textual matching within the encoder. The framework introducing GuideDecoder also establishes the ConvNeXt-Tiny and CXR-BERT encoder pairing used in our approach. Figure 1 contrasts decoder-side fusion with our approach, which refines multiscale backbone features before mask reconstruction. Our paired-input setting uses the image-associated descriptions supplied with the QaTa-COV19 and MosMedPlus datasets during both training and inference. This input requirement distinguishes our setting from ProLearn [6], which queries a learned prototype space to approximate semantic guidance when text is unavailable.

Within this paired-input setting, hierarchical guidance concerns which textual representations reach each visual scale. MTGT [7] uses multiscale text processing and text-guided attention, while HiMix [8] aggregates intermediate language representations into groups assigned to corresponding decoder stages. HiProS [9] selects textual tokens according to the decoding stage, and PCSA-Seg [1] progressively calibrates features using same-stage and adjacent-stage context. These approaches establish precedents for adaptive guidance and cross-stage interaction. However, restricting fusion at each stage to an assigned language-depth group limits the representations directly available to that stage. When locations within the same feature map require different combinations of language-depth information and refined visual context, stage assignment alone cannot express that choice. We therefore investigate joint source weighting at each visual token, allowing every refinement stage to access all language-depth groups while retaining stage-matched alignment as an auxiliary training objective.

We propose Joint Guidance Cascade (JGC) for text-conditioned binary segmentation of two-dimensional medical images. JGC processes multiscale visual features through four transformer stages, proceeding from finer to coarser resolution before mask reconstruction. Every stage accesses four groups of language representations aggregated across encoder depths. Except at the first stage, the immediately preceding stage supplies refined visual memory from the same image. Within each cascade block, a single softmax at each visual token jointly weights responses from the four language groups, the available visual memory, and a zero-update candidate. This joint competition allows their relative contributions to vary across spatial locations, while the zero candidate attenuates the guidance residual. All candidate responses are computed before weighting, so the router performs dense adaptive fusion.

The visual features supplied to this cascade also determine the spectral information available for multimodal interaction. FMISeg [10] combines frequency-domain feature interaction with language-guided decoder fusion, and HiMix [8] couples hierarchical text guidance with adaptive spectral refinement. DD-CMD [11] uses spatial cross-attention together with text-conditioned channel modulation derived from discrete cosine transform statistics. Building on these precedents for frequency-aware fusion, JGC adjusts backbone features before cascade tokenization. Learnable Gaussian filtering in the Fourier domain produces a low-pass reconstruction. Subtracting this reconstruction from the original features yields a high-frequency residual whose contribution is adjusted by channel-wise coefficients. The filtering parameters are learned without direct text conditioning; language interacts with the resulting features through the cascade. We investigate this frequency adjustment together with joint guidance routing to regulate how language and previous-stage visual memory contribute to feature refinement.

Our contributions are summarized as follows:

1.  We introduce a four-stage transformer cascade that refines frequency-adjusted backbone features before mask reconstruction, propagating visual memory from finer to coarser scales.

2.  We develop a joint guidance router that makes all four language-depth groups available at every stage. It learns spatially varying mixtures of language and visual-memory responses, including a zero-update candidate to control guidance strength.

3.  We evaluate JGC on QaTa-COV19 and MosMedPlus, obtaining Dice scores of 91.97% and 82.07% and IoU scores of 84.89% and 72.00%, respectively. Relative to HiMix, the strongest reproduced baseline, Dice improves by 0.80 and 2.63 percentage points. Cumulative and component-removal ablations on QaTa-COV19 assess visual refinement, language hierarchy, alignment, and routing; the full model improves on the complete image-only pathway by 1.85 Dice points and on sequential guidance by 0.65 points.

**Fig. 1:** Conceptual comparison of text fusion strategies. Decoder-side methods introduce language during mask reconstruction. JGC refines backbone features before reconstruction, allowing every cascade stage to access all four language-depth groups and jointly weight their responses with available visual memory at each token. Stage-to-group matching is retained for auxiliary alignment supervision.

**Fig. 2:** Overview of JGC. Frozen CXR-BERT hidden states are aggregated into four language-depth groups, all available at every cascade stage. Frequency adjustment precedes tokenization, and joint routing combines text responses, previous-stage visual memory when available, and a zero-update candidate. Progressive Encoder Alignment Loss (PEAL) supervises stage-matched visual–text consistency, and the decoder reconstructs the segmentation mask.

## 2. Method

### 2.1. Overview

We consider text-conditioned binary segmentation of two-dimensional medical images. Given training triplets $(I,d,Y)$, where $I\in\mathbb{R}^{3\times H\times W}$ is an image, $d$ its associated description, and $Y\in\{0,1\}^{H\times W}$ the foreground mask, we learn a segmentation function $f_\theta$. It produces pixel-wise logits $Z=f_\theta(I,d)\in\mathbb{R}^{H\times W}$ and foreground probabilities $P=\sigma(Z)$, where $\sigma$ denotes sigmoid. For QaTa-COV19 and MosMedPlus, $d$ is taken from the image-associated descriptions supplied with each dataset. Descriptions are required during training and inference; masks provide supervision only.

As shown in Figure 2, Joint Guidance Cascade (JGC) uses a four-stage transformer cascade to couple hierarchical language representations with multiscale visual features through joint guidance, followed by mask reconstruction at the input resolution.

### 2.2. Hierarchical feature encoding

Frozen CXR-BERT-specialized [12] encodes descriptions into 768-dimensional token representations, using at most 80 positions. To retain information across encoder depths, we partition its twelve contextual layers into four consecutive three-layer groups. Within each group, trainable softmax-normalized scalar weights combine the three layer representations at each token position. These weights are shared across descriptions and token positions, preserving the token sequence. The layer-mixture weights are learned independently of the frozen language encoder; the guidance router subsequently computes input-dependent source weights for each visual token. Padding is excluded from language attention.

Pretrained ConvNeXt-Tiny [13] provides feature maps $F_s$, for stages $s\in\{1,2,3,4\}$, at strides $(4,8,16,32)$ with channel widths $(96,192,384,768)$. A frequency module adds a learned channel-wise multiple of $F_s-F_s^{\mathrm{low}}$, where $F_s^{\mathrm{low}}$ is a Gaussian low-pass reconstruction with learnable Fourier-domain width. Zero-initialized, unconstrained coefficients allow signed adjustment of the high-frequency contribution. A $1\times1$ projection, flattening, and learned positional embeddings yield tokens $X_s^{(0)}$ at each map's resolution.

### 2.3. Cascade transformers with joint guidance

To propagate refined information across scales, the cascade processes stages from finer to coarser resolution. Each stage begins with its own backbone-derived tokens and contains two independently parameterized blocks. Let $T$ denote all four language groups and $V_s$ the final stage output. The recurrence is

$$
\begin{aligned}
X_s^{(b)}&=\mathcal B_{s,b}(X_s^{(b-1)},T,V_{s-1}),\quad b\in\{1,2\},\\
V_s&=\operatorname{LN}_s(X_s^{(2)}),
\end{aligned}
\tag{1}
$$

where $\mathcal B_{s,b}$ denotes a cascade block and $\operatorname{LN}$ denotes layer normalization. Both blocks use the same previous-stage memory $V_{s-1}$ from the current image, absent at stage one. Each stage preserves its input token grid. The normalized output supplies both memory for the next stage and a decoder feature map.

Within each block, joint guidance precedes visual self-attention and a feed-forward network. An eight-head cross-attention module shares parameters across the four language groups within that block and queries each group separately. Independent memory attention queries all tokens from the immediately preceding stage without resizing. Both use the current block input. Memory keys and values are projected to the current stage's channel width, allowing interaction between scales with different token counts and feature dimensions. The normalized, channel-scaled responses join a zero-update candidate.

Within each block, a scoring network shared across sources scores normalized token–response pairs using projected features, GELU, and a source-specific bias. For visual token $n$ and available source $c$, scores $e_{n,c}$ determine routing weights $\pi_{n,c}$ through a single softmax over available sources and produce guidance residuals $\Delta X_n$:

$$
\begin{aligned}
\pi_{n,c}&=\frac{\exp(e_{n,c})}{\sum_{j\in\mathcal A_s}\exp(e_{n,j})},\\
\Delta X_n&=\sum_{c\in\mathcal A_s}\pi_{n,c}r_{n,c},
\end{aligned}
\tag{2}
$$

where $r_{n,c}$ is a candidate response and $\mathcal A_s$ the available source set. Guidance, self-attention, and feed-forward outputs are added sequentially through residual connections with stochastic depth. Self-attention relates current-stage locations, while the feed-forward network transforms each token's channels. The zero candidate attenuates the combined guidance residual. All candidate responses are computed before routing, and descriptions remain required at inference.

### 2.4. Mask reconstruction

Stage outputs are reshaped into spatial maps. Atrous spatial pyramid pooling [14] aggregates context on the third-stage skip using parallel convolutions and global pooling. Its atrous branches use dilation rates $(1,3,6,9)$ and preserve the skip's spatial dimensions. Five UNETR-style [15] upsampling blocks combine transposed convolutions, skip concatenation, and residual convolutions. Starting from the stride-32 cascade output, the first three upsampling blocks fuse cascade features at strides 16, 8, and 4. The final two blocks restore half and full input resolution, incorporating features from shallow image stems. A $1\times1$ convolution produces foreground logits. Sigmoid probabilities are binarized at a fixed threshold of 0.5.

### 2.5. Learning objective

Training combines segmentation, visual–text alignment, and deep supervision:

$$
\mathcal L=\mathcal L_{\mathrm{seg}}+0.1\mathcal L_{\mathrm{align}}+0.3\mathcal L_{\mathrm{deep}}.
\tag{3}
$$

The segmentation term equally weights soft Dice and focal [16] losses, with focal exponent two. Progressive Encoder Alignment Loss (PEAL), denoted by $\mathcal L_{\mathrm{align}}$, averages cosine distance between spatially pooled stage outputs, projected to 768 dimensions, and the corresponding language groups' masked mean representations. The fixed stage-to-group correspondence applies only to this auxiliary alignment objective; every cascade block retains access to all four language groups during fusion. The alignment loss encourages stage-matched representations, while the router learns token-specific mixtures of the available sources. Auxiliary heads at quarter and one-eighth resolution produce logits resized to the target grid. Their segmentation losses form $\mathcal L_{\mathrm{deep}}$ with normalized weights $0.5/0.8$ and $0.3/0.8$, respectively. These heads operate only during training.

Fusion weights and segmentation components are learned; the language encoder remains frozen, and the visual backbone is fine-tuned after an initial freeze.

### 2.6. Implementation Details

We use an ImageNet-pretrained ConvNeXt-Tiny backbone [13] and keep CXR-BERT-specialized [12] frozen throughout training. Images and CT slices are resized to $224 \times 224$. We train with AdamW using a weight decay of $10^{-4}$ and a batch size of 32 for 200 epochs. The head learning rate is $3\times10^{-4}$; the visual backbone is frozen for the first 11 epochs and then fine-tuned at $3\times10^{-5}$. A five-epoch warmup is followed by cosine annealing to $10^{-6}$. MixUp and CutMix are applied with probability 0.5, and training uses automatic mixed precision (fp16).

For JGC, the main objective is Dice–Focal loss with focal parameter $\gamma=2.0$. Deep supervision uses weights $w_1=0.5$ and $w_2=0.3$, and Progressive Encoder Alignment Loss (PEAL) is weighted by $\lambda=0.1$. Reproduced baselines follow the same input and optimization schedule, with losses and model-specific settings applied as required by each method. We select checkpoints using validation data, evaluate the test split once per run, and threshold sigmoid predictions at 0.5.

## 3. Experiments

### 3.1. Datasets and Evaluation Protocol

We evaluate on two datasets, QaTa-COV19 [17], containing 9,258 COVID-19 chest X-ray images split into 5,716 training, 1,429 validation, and 2,113 test images, and MosMedPlus [18], containing 2,730 CT infection slices split into 2,183 training, 273 validation, and 274 test slices. We used the exact original split that was provided with the datasets. Both datasets use structured text descriptions containing lesion count, location, and laterality.

On the held-out test split, we report Dice and Intersection over Union (IoU), thresholding the sigmoid output at 0.5 for binary masks. Every configuration is trained with three random seeds, and the tables report mean scores as percentages. Table 1 presents the main comparisons, while Tables 2 and 3 report the cumulative and component-removal ablations discussed in Section 3.3. Table 4 provides a leave-one-out template for recording each component's contribution; its score cells are intentionally blank. Differences between scores are expressed in percentage points. The shared input and optimization protocol is described in Section 2.6.

The datasets cover chest X-ray images and CT slices, allowing us to assess the same fusion design across two imaging modalities with structured descriptions. The QaTa-COV19 ablations additionally compare the full model with image-only configurations to assess the contribution of language beyond visual refinement.

**Table 1: Segmentation performance on MosMedPlus and QaTa-COV19. All methods are reproduced using the shared input and optimization protocol described in Section 2.6; entries are means over three seeds. Bold indicates the best reproduced result and underline the second-best result.**

| Method | Venue | MosMedPlus Dice | MosMedPlus IoU | QaTa-COV19 Dice | QaTa-COV19 IoU |
| --- | --- | --- | --- | --- | --- |
| LAVT [19] | CVPR’22 | 73.29 | 60.41 | 79.28 | 69.89 |
| LViT [3] | TMI’24 | 74.57 | 61.33 | 83.66 | 75.11 |
| SLViT [20] | IJCAI’23 | 75.01 | 61.83 | 84.13 | 75.66 |
| ConvNeXt-T [13] | CVPR’22 | 73.89 | 65.07 | 84.21 | 72.73 |
| MMI-UNet [5] | MICCAI’24 | 78.42 | 64.50 | 90.88 | 83.28 |
| TeViA [21] | TMI’26 | 78.49 | 64.59 | 91.06 | 83.60 |
| HiMix [8] | WACV’26 | <u>79.44</u> | <u>65.90</u> | <u>91.17</u> | <u>83.78</u> |
| **Ours (JGC)** | This work | **82.07** | **72.00** | **91.97** | **84.89** |

### 3.2. Comparison with State of the Art

**Quantitative Comparisons:** Table 1 shows that JGC achieves the highest mean Dice and IoU among the reproduced methods on both datasets. On QaTa-COV19, JGC obtains 91.97% Dice and 84.89% IoU, improving over HiMix by 0.80 and 1.11 percentage points, respectively. On MosMedPlus, JGC obtains 82.07% Dice and 72.00% IoU versus HiMix's 79.44% and 65.90%, corresponding to gains of 2.63 and 6.10 points. The larger improvement on MosMedPlus indicates that the benefit varies across the evaluated datasets. These overlap metrics alone do not distinguish improvements in localization, boundary delineation, or false-positive suppression.

HiMix is the closest baseline on both datasets and also uses hierarchical language representations. It assigns language-depth groups to decoder stages, whereas JGC makes all four groups available at every refinement stage and jointly weights their responses with visual memory. Stage-matched supervision is retained through PEAL. The comparison supports the complete JGC design; Tables 2 and 3 further examine the contribution of its components.

**Fig. 3:** Visualization of segmentation results on QaTa-COV19 (top) and MosMedPlus (bottom). Yellow, red, and green represent true positives, false negatives, and false positives, respectively.

**Qualitative Comparisons:** Figure 3 shows a qualitative comparison of our model against four baseline models on both datasets. Here, yellow regions indicate true positives where the predicted segmentation overlaps with the ground truth, red regions denote false negatives corresponding to missed lesion areas, and green regions represent false positives where predictions exceed the true boundaries. These results visually assess segmentation accuracy on medical images.

### 3.3. Ablation Study

To assess how the visual and language components contribute to lesion segmentation on QaTa-COV19, we conducted two ablation studies: adding components to an image-only baseline and removing individual components from the full model. We trained each configuration independently with matched splits, initialization of shared weights, and training schedules. We evaluated at $224 \times 224$ with a fixed threshold of 0.5 and computed differences in mean per-image Dice within each of three matched seeds.

In Table 2, visual refinement, reconstruction, and deep supervision together account for 1.71 of the 3.56 percentage points between I0 and I11. I6 retains the full visual pathway and provides the reference for introducing text; the full model improves on I6 by 1.85 points. Guidance from the final CXR-BERT layer adds 0.60 points over I6. Assigning successive language groups to successive visual stages adds 0.23 points, learning the weights within each group adds 0.14, and PEAL adds 0.23.

The 0.65-point difference between I10 and I11 represents the combined changes introduced by Joint Guidance Cascade. Each visual token gains access to all four language groups, queries text and available visual memory in parallel, and weights their normalized responses alongside a zero-update candidate. This comparison assesses the joint guidance design as a whole, including both source availability and response weighting.

**Table 2: Cumulative ablation on QaTa-COV19. Macro Dice is expressed as a percentage and averaged over three seeds (higher is better). Differences are in percentage points. I0 has no preceding configuration.**

| Model | Change from preceding configuration | Macro Dice (%) | Δ vs. previous | Δ vs. I0 | Δ vs. I6 |
| --- | --- | --- | --- | --- | --- |
| I0 | ConvNeXt-Tiny and UNETR decoder with bilinear output | 88.41 | — | 0.00 | −1.71 |
| I1 | Add visual self-attention and feed-forward blocks | 88.78 | +0.37 | +0.37 | −1.34 |
| I2 | Add attention to previous-stage visual memory | 89.16 | +0.38 | +0.75 | −0.96 |
| I3 | Add frequency adjustment before tokenization | 89.38 | +0.22 | +0.97 | −0.74 |
| I4 | Add atrous spatial pyramid pooling on the third-stage skip | 89.34 | −0.04 | +0.93 | −0.78 |
| I5 | Add image-detail stems and learned high-resolution upsampling | 89.91 | +0.57 | +1.50 | −0.21 |
| I6 | Add deep supervision | 90.12 | +0.21 | +1.71 | 0.00 |
| I7 | Guide all stages with frozen CXR-BERT layer 12 | 90.72 | +0.60 | +2.31 | +0.60 |
| I8 | Assign each stage the mean of three consecutive language layers | 90.95 | +0.23 | +2.54 | +0.83 |
| I9 | Learn the layer weights within each group | 91.09 | +0.14 | +2.68 | +0.97 |
| I10 | Add Progressive Encoder Alignment Loss (PEAL) | 91.32 | +0.23 | +2.91 | +1.20 |
| I11 | Replace sequential guidance with joint routing | 91.97 | +0.65 | +3.56 | +1.85 |

Table 3 tests each change in the context of the full model. W9 and W12 both retain the router and omit PEAL. W12 routes only visual memory and the zero candidate, so their 1.50-point gap represents access to language under a common routing design. Comparing W0 with W9 then isolates the alignment objective, with a difference of 0.27 points.

**Table 3: Removals from the full model on QaTa-COV19. Macro Dice is averaged over three seeds; higher values indicate better overlap. The gap is full-model Dice minus variant Dice, in percentage points.**

| Model | Component removed or replaced | Dice (%) | Gap |
| --- | --- | --- | --- |
| W0 | Full model (I11) | 91.97 | 0.00 |
| W1 | Visual self-attention and feed-forward residuals | 91.34 | 0.63 |
| W2 | Previous-stage memory | 91.55 | 0.42 |
| W3 | Frequency adjustment | 91.79 | 0.18 |
| W4 | Atrous spatial pyramid pooling | 91.91 | 0.06 |
| W5 | High-resolution reconstruction | 91.40 | 0.57 |
| W6 | Deep supervision | 91.75 | 0.22 |
| W7 | Learned layer weights (uniform means) | 91.86 | 0.11 |
| W8 | Depth groups (layer 12 for guidance and alignment) | 91.61 | 0.36 |
| W9 | Progressive Encoder Alignment Loss (PEAL) | 91.70 | 0.27 |
| W10 | Joint routing (sequential guidance, I10) | 91.32 | 0.65 |
| W11 | Zero-update candidate | 91.88 | 0.09 |
| W12 | Language and PEAL (image-only router) | 90.20 | 1.77 |

**Table 4: Leave-one-out ablation template on QaTa-COV19. A checkmark indicates that the component is enabled; a cross indicates the sole component removed from the full JGC model. Report mean scores over three seeds. Score cells are intentionally left blank for completion after evaluation.**

| Configuration | Visual refinement | Previous-stage memory | Frequency adjustment | ASPP | High-resolution reconstruction | Deep supervision | Learned layer weights | Language-depth groups | PEAL | Joint routing | Zero-update candidate | Dice (%) | IoU (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full JGC | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |
| Without visual refinement | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |
| Without previous-stage memory | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |
| Without frequency adjustment | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |
| Without ASPP | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |
| Without high-resolution reconstruction | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |
| Without deep supervision | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ |  |  |
| Without learned layer weights | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ |  |  |
| Without language-depth groups | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |  |  |
| Without PEAL | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |  |  |
| Without joint routing | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |  |  |
| Without zero-update candidate | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |  |  |

## 4. Discussion and Limitations

The results indicate that both visual refinement and language guidance contribute to the full model's performance. The cumulative study attributes 1.71 Dice points to the visual pathway and a further 1.85 points to the addition of language, alignment, and joint routing. Under matched routing with PEAL disabled, access to language improves Dice by 1.50 points (W9 versus W12). This comparison supports a benefit from textual guidance beyond the complete visual pathway. Component effects nevertheless depend on context: adding atrous spatial pyramid pooling changes Dice by −0.04 points in the cumulative study, whereas removing it from the full model reduces Dice by 0.06 points. Since Tables 2 and 3 report means without uncertainty estimates, small differences should not be interpreted as evidence of statistical significance.

The evaluation is limited to two-dimensional chest images with paired, structured descriptions. Robustness to missing, inaccurate, or free-form text and generalization to other anatomies or three-dimensional volumes remain untested. The larger improvement on MosMedPlus does not establish which textual attributes account for the difference; prompt perturbations and analysis by error type are needed to distinguish possible explanations. JGC also computes every candidate response before routing, so adaptive source weights do not by themselves reduce attention computation. Runtime and memory measurements are needed to assess this trade-off.

## 5. Conclusion

We presented Joint Guidance Cascade for text-conditioned medical image segmentation. JGC refines frequency-adjusted visual features by jointly weighting responses from all language-depth groups, previous-stage visual memory, and a zero-update candidate at each token. It achieves 91.97% Dice on QaTa-COV19 and 82.07% on MosMedPlus, improving over HiMix by 0.80 and 2.63 percentage points. Ablations support contributions from visual refinement, language guidance, alignment, and the joint routing design within the evaluated setting. Future work will examine sensitivity to description quality, computational cost, and extension to three-dimensional segmentation.

**Acknowledgement.** This work was supported by North South University (NSU) Conference Travel and Research Grants (CTRG) 2025–2026 (Grant ID: CTRG-25-SEPS-31).

## References

[1] H. Xue, Y. Dai, Q. Li, Y. Yao, and Y. Teng. [Progressive cross-scale semantic alignment for language-guided medical image segmentation](https://doi.org/10.1016/j.knosys.2026.115745). *Knowledge-Based Systems*, 340:115745, 2026.

[2] O. Ronneberger, P. Fischer, and T. Brox. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://doi.org/10.1007/978-3-319-24574-4_28). In *MICCAI*, pp. 234–241, 2015.

[3] Z. Li et al. [LViT: Language Meets Vision to Generate More Detailed Medical Image Segmentation](https://arxiv.org/abs/2206.14718). *IEEE Transactions on Medical Imaging*, 43(1):310–323, 2024.

[4] Y. Zhong, M. Xu, K. Liang, K. Chen, and M. Wu. [Ariadne's Thread: Using Text Prompts to Improve Segmentation of Infected Areas from Chest X-ray Images](https://doi.org/10.1007/978-3-031-43901-8_69). In *MICCAI*, pp. 724–733, 2023.

[5] P.-N. Bui, D.-T. Le, and H. Choo. [Visual-Textual Matching Attention for Lesion Segmentation in Chest Images](https://doi.org/10.1007/978-3-031-72114-4_67). In *MICCAI*, pp. 702–711, 2024.

[6] S. Ye, U. Naseem, M. Meng, and J. Kim. [Alleviating Textual Reliance in Medical Language-guided Segmentation via Prototype-driven Semantic Approximation](https://openaccess.thecvf.com/content/ICCV2025/html/Ye_Alleviating_Textual_Reliance_in_Medical_Language-guided_Segmentation_via_Prototype-driven_Semantic_ICCV_2025_paper.html). In *ICCV*, pp. 22316–22326, 2025.

[7] L. Zhao et al. [MTGT: Multiscale Text Feature-Guided Transformer in medical image segmentation](https://doi.org/10.1016/j.imavis.2025.105846). *Image and Vision Computing*, 165:105846, 2026.

[8] S. Hwang, J. Sim, and W. H. Kim. [HiMix: Hierarchical Visual-Textual Mixing Network for Lesion Segmentation](https://openaccess.thecvf.com/content/WACV2026/html/Hwang_HiMix__Hierarchical_Visual-Textual_Mixing_Network_for_Lesion_Segmentation_WACV_2026_paper.html). In *WACV*, pp. 5332–5341, 2026.

[9] D.-H. Kim, J. Chae, S. Lee, and D.-G. Lee. [HiProS: A Hierarchical Prompt Selection for Stage-wise Vision–Language Alignment in Medical Image Segmentation](https://papers.miccai.org/miccai-2026/0472-Paper4897.html). In *MICCAI*, 2026.

[10] B. Yu et al. [Frequency-domain Multi-modal Fusion for Language-guided Medical Image Segmentation](https://doi.org/10.1007/978-3-032-05114-1_27). In *MICCAI*, 2025.

[11] M. M. Rahman and T. Hammond. [Dual-Domain Cross-Modal Decoding for Clinical Text-Guided Medical Image Segmentation](https://papers.miccai.org/miccai-2026/0310-Paper4478.html). In *MICCAI*, 2026.

[12] B. Boecking et al. [Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing](https://doi.org/10.1007/978-3-031-20059-5_1). In *ECCV*, pp. 1–21, 2022.

[13] Z. Liu et al. [A ConvNet for the 2020s](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html). In *CVPR*, pp. 11976–11986, 2022.

[14] L.-C. Chen, G. Papandreou, F. Schroff, and H. Adam. [Rethinking Atrous Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1706.05587). *arXiv preprint arXiv:1706.05587*, 2017.

[15] A. Hatamizadeh et al. [UNETR: Transformers for 3D Medical Image Segmentation](https://openaccess.thecvf.com/content/WACV2022/html/Hatamizadeh_UNETR_Transformers_for_3D_Medical_Image_Segmentation_WACV_2022_paper.html). In *WACV*, pp. 574–584, 2022.

[16] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár. [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002). In *ICCV*, pp. 2980–2988, 2017.

[17] A. Degerli et al. [COVID-19 infection map generation and detection from chest X-ray images](https://doi.org/10.1007/s13755-021-00146-8). *Health Information Science and Systems*, 9:15, 2021.

[18] S. P. Morozov et al. [MosMedData: Chest CT Scans with COVID-19 Related Findings Dataset](https://doi.org/10.1101/2020.05.20.20100362). *medRxiv preprint*, 2020.

[19] Z. Yang et al. [LAVT: Language-Aware Vision Transformer for Referring Image Segmentation](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_LAVT_Language-Aware_Vision_Transformer_for_Referring_Image_Segmentation_CVPR_2022_paper.html). In *CVPR*, pp. 18155–18165, 2022.

[20] S. Ouyang et al. [SLViT: Scale-Wise Language-Guided Vision Transformer for Referring Image Segmentation](https://doi.org/10.24963/ijcai.2023/144). In *IJCAI*, pp. 1294–1302, 2023.

[21] Q. Zeng et al. [Harnessing Text Insights With Visual Alignment for Medical Image Segmentation](https://doi.org/10.1109/TMI.2025.3601359). *IEEE Transactions on Medical Imaging*, 2026.
