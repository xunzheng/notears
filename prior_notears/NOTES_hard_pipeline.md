# Hard 三步流程：d10 结果与后续计划

记录日期：2026-12-03

## 设置

- 图和数据：ER2，gp，d=10，n=1000，seed 0–9
- 正则：λ2=0.01；quasi-MCP，λ1=0.035，δ=0.2
- 损失和 gate：NV loss；gate c=0.25，s=100；revive 开启
- 阈值 t=0.2，prior rate 0.5
- 结果目录：
  - `nonlinear_nocurl_exist_path_pairs/`：新流程。文件名后缀 `_orderinit_order_fit` 是用自己的 order，`_orderresit_order_fit` 是用 RESIT 的 order。
  - `nonlinear_nocurl_exist_path_pairs_noinverseOrder/`：旧 hard。
  - `nonlinear_exist_path_pairs_order_init_noinverseOrder/`：soft。
  - `nonlinear_resit_exist_path_pairs/`：RESIT。

### 新的 hard 三步流程

1. **求 order π。** 来源是自己的初始化拟合（`--order_source init`）或 RESIT（`--order_source resit`），然后用 `repair_p0` 修正，保证与 prior 一致。
2. **在 π 下拟合，不加 prior。** θ 用 NOTEARS-MLP 的标准随机初始化，只允许沿 π 方向的边。π 已经保证无环，所以这一步就是 NoCurl 求解器在 prior 为空时跑一次 L-BFGS（`--theta_init order_fit`）。
3. **加上 prior 的 hard 约束跑 AL。** 从第 2 步的解热启动。

结果文件里保存了：
- 第 1 步的 order：`causal_order`；
- 第 2 步的解：`W_init`、`W_init_unthresholded`、`acc_init`、`W_init_satisfied_percentage`、`nll_train_init`；
- 各步用时：`running_time_order`、`running_time_init_fit`、`running_time_al`。

## d10 结果（10 个 seed）

| 方法 | F1 | TPR | FDR | SHD | 满足率 |
|---|---|---|---|---|---|
| 旧 hard | 0.694 | 0.570 | 0.108 | 9.9 | 100% |
| 新流程，自己的 order | 0.695 | 0.585 | 0.134 | 10.1 | 100% |
| **新流程，RESIT 的 order** | **0.710** | 0.585 | **0.088** | 9.4 | 100% |
| soft | 0.627 | 0.470 | 0.009 | 10.7 | 58.8% |
| RESIT | 0.713 | 0.605 | 0.115 | 9.3 | 75.5% |

按 seed 配对的 F1 差（均值 ± 标准误，胜/负）：

| 对比 | F1 差 | 胜/负 |
|---|---|---|
| 新流程（自己的 order）减旧 hard | +0.000 ± 0.017 | 3/5 |
| RESIT order 减自己的 order | +0.015 ± 0.032 | 5/3（去掉 seed 0 后约 +0.038） |
| RESIT order 减 RESIT | −0.003 ± 0.039 | 7/2 |
| RESIT order 减 soft | +0.083 ± 0.035 | 9/1 |

第 2 步与第 3 步对比，用于支撑主张 2 的消融：

| order 来源 | 第 2 步：prior 只用在 order 上 | 第 3 步：prior 也用在剪枝上 |
|---|---|---|
| 自己的 order | F1 0.470，TPR 0.320，满足率 33.2% | F1 0.695，满足率 100% |
| RESIT 的 order | F1 0.476，TPR 0.325，满足率 31.9% | F1 0.710，满足率 100% |

用时：第 2 步约 9–12 秒，第 3 步约 21–22 秒。

## 结论

1. **新流程本身不影响性能。** 用自己的 order 时，新流程和旧 hard 一样（0.695 vs 0.694）。三步流程可以作为标准的热启动做法写进论文。
2. **RESIT 的 order 更好。**
   - 被 order 挡掉的真边：自己的 order 26 条，RESIT 的 order 9 条。
   - F1 和 FDR 都更好。和 RESIT 打平，满足率是 100% 对 75.5%。
3. **order 的作用机制：降低 hard 剪枝阶段的 FDR，而不是提高 TPR。** 下表统计 AL 相对第 2 步新加的边，10 个 seed 合计：

   | | AL 新加的真边 | 反向边 | 其他错边 | 最终 FP |
   |---|---|---|---|---|
   | 自己的 order | 53 | 0 | 18 | 19 |
   | RESIT 的 order | 53 | 0 | 11 | 11 |

   - order 与 prior 一致时，反向边始终为 0。
   - **捷径边**指 i 是 j 的真祖先、但 i→j 不是真边的错边。这类边从 10 条降到 7 条。自己的 order 下这 10 条全部出现在"真路径的中间点被 order 排错"的情况：真路径走不通，hard 约束只能逼出捷径边来满足 prior。RESIT 的 order 下，7 条中只有 5 条属于这种情况。
   - 与祖先关系无关的错边从 8 条降到 4 条。
   - 真边数量没有增加。RESIT 的 order 多放行的 19 条真边中，AL 学回了 8 条；但在两种 order 都允许的边上又少学了 7 条，两者抵消。
   - 论文中可以这样写：order 的准确度决定 hard 剪枝阶段的 FDR。
4. **压缩仍然是瓶颈（只作为观察记录，λ2 不调，见后续计划）。** 第 2 步的 TPR 只有约 0.32；RESIT 的 order 多放行的 19 条真边，第 2 步只检出 1 条。λ2=0.01 时，被放行的真边大多会被压到阈值以下。
5. **seed 0 是 AL 局部最优问题，不是 order 的问题。**
   - 两种 order 都没有挡掉真边。
   - 在 RESIT order 的运行里，AL 没有学出 0→2、0→3、9→2，而是加了 3→2、8→3 来满足 prior，F1 只有 0.516，自己的 order 是 0.706。
   - 这次运行的训练 NLL 比第 2 步还差（+0.024），说明 AL 走了一条不好的路线。
   - "NLL 是否变差"不能作为通用的判断标准：seed 7 的 RESIT order 运行 NLL 变差 0.266，F1 却更高；seed 1 和 seed 4 的自己 order 运行 NLL 变差 1.5 和 2.5，F1 也不低。目前没有有原则的修法。

## 消融：soft 改用门控 prior 约束（2026-12-04）

目的：把 prior 约束换成和 hard 完全相同的门控形式，单独检验 NoCurl hard 本身的贡献。这个门控 soft 只用于消融，不是论文的 baseline。

### 设置

- 代码：`nonlinear_order_init.py --path_measure gate --gate_sharpness 100 --gate_center 0.25`，ε=0.9，τ=1。
- 门控 soft 的路径度量用 walk series：$R=\sum_{k=1}^{d-1}G^k$。soft 没有固定 order，W 在优化中可能有环，这时 $(I-G)^{-1}$ 不一定存在；在 DAG 上两者完全相等。
- 无环约束还是 NOTEARS 的 $h(W)=\operatorname{tr}e^{W\circ W}-d$，h_tol=1e-8。
- 其他设置（数据、prior、NV loss、quasi-MCP、λ、阈值、revive）和 soft expm 相同。
- 结果目录：`nonlinear_exist_path_pairs_order_init/`，文件名后缀 `_gate_s100_c0.25`。

### 结果

**d10（10 个 seed）**

| | F1 | TPR | FDR | SHD | 满足率 | 捷径错边 / 反向边 / 其他错边 |
|---|---|---|---|---|---|---|
| soft expm | 0.627 | 0.470 | 0.009 | 10.7 | 58.8% | 1 / 0 / 0 |
| soft 门控 | 0.601 | 0.465 | 0.114 | 11.4 | 75.3% | 1 / 5 / 6 |
| hard 门控（RESIT order） | 0.710 | 0.585 | 0.088 | 9.4 | 100% | 7 / 0 / 4 |

- 门控 soft 减 soft expm：F1 −0.026 ± 0.028，3 胜 5 负。门控提高了满足率，但 F1 没有提升。
- hard 减门控 soft：+0.109 ± 0.043，8 胜 1 负。约束完全相同，这个差就是 NoCurl hard 本身的贡献。

**d40（10 个 seed）：8/10 个 seed 最后的图有环，无法评估**

- 有环的 seed：0、1、2、3、4、6、7、9。每个 seed 有一个 8–13 个点的强连通分量（10–17 条边），最短环长 6–7，环上的边 |W| 几乎都在 0.29–0.30。
- 这些 seed 的 h 都在 1e-9 到 1e-8 之间，AL 认为已经基本无环。
- 不加 prior 的那次拟合，10 个 seed 全部无环。说明环是门控 prior 项带出来的。
- 环里约一半是错边（既不是真边也不是反向边）。去掉这些错边后，满足的 prior 大幅减少，例如 seed 1 从 112/122 降到 27。
- 仅作参考：从最弱的边开始删，直到无环，再评估。门控 soft F1 0.487，满足率约 35%；soft expm 0.665；hard 0.700。hard 减门控 soft 为 +0.214 ± 0.044，8 胜 2 负。论文中应如实报告"8/10 个 seed 结果有环"，不能用删边后的数字代替。

### 理论解释

1. **R 统计的是走法，不是路径。** $(G^k)_{ij}$ 是所有长度为 k 的 i→j 走法上门控值乘积之和。
   - 在 DAG 上，走法就是路径，$G^d=0$，$R=(I-G)^{-1}-I$ 精确成立。这时 $R_{ij}\ge\varepsilon$ 正好表示"存在一条 i→j 路径，每条边都超过阈值"。ε=0.9 也是按这个前提标定的。
   - 有环时，经过环的走法可以绕任意多圈，路径部分被放大约 $1/(1-g^L)$ 倍（g 为环上的门控值，L 为环长）。ε 的标定失效；谱半径 ≥ 1 时 $(I-G)^{-1}$ 不存在。
2. **用环满足的 exist-path prior 不含任何信息。** prior i⇝j 的信息在于排除 j⇝i，也就是"i 在 j 前面"。环里任意两点都同时满足 i⇝j 和 j⇝i，prior 被"满足"了却什么都没排除。所以路径约束本身只在无环图上才有意义。
3. **门控只在环能帮助满足 prior 时促进环。** 环有两个作用：让一大片点互相可达，并放大经过环的路径。所以 prior 项的梯度会把环上的边推到门控刚好打开的位置（W≈0.29），观察到的就是这个。
4. **h 对长的弱环几乎没有惩罚。** 一个长度为 L、边权为 w 的环，对 h 的贡献约为 $L\,(w^2)^L/L!$。

   | 环长 L（w=0.3） | 对 h 的贡献 | 和 h_tol=1e-8 比 |
   |---|---|---|
   | 2 | 8×10⁻³ | 远大于，会被压掉 |
   | 3 | 4×10⁻⁴ | 远大于，会被压掉 |
   | 6 | 4×10⁻⁹ | 小于，AL 认为已无环 |

   观察到的最短环长 6–7 与此一致：短环被 h 压掉，只剩 h 看不见的长环。
5. **soft 的无环约束只在数学上是 hard，数值上是一个容差。**
   - 疑问：soft 里无环是约束（h(W)=0，用 AL 求解），prior 只是惩罚项。按理说即使 prior 鼓励环，最后也应该无环，只是 prior 被放弃。
   - 数学上确实如此：h(W)=0 严格成立时，图一定无环。
   - 但 AL 在 h ≤ h_tol=1e-8 或 rho 达到 rho_max=1e16 时就停止（`nonlinear_order_init._fit`）。实际执行的约束是 h(W) ≤ 1e-8，不是 h(W)=0。
   - h ≤ 1e-8 挡不住长环。下表是长度为 L、边权为 w 的环对 h 的贡献 $L\,w^{2L}/L!$，加粗的是第一个低于 1e-8 的环长：

     | 环长 L | w=0.2（评估阈值 t） | w=0.3（门控打开处） |
     |---|---|---|
     | 3 | 3×10⁻⁵ | 7×10⁻⁴ |
     | 4 | 4×10⁻⁷ | 1×10⁻⁵ |
     | 5 | **4×10⁻⁹** | 2.5×10⁻⁷ |
     | 6 | 3×10⁻¹¹ | **4×10⁻⁹** |

     也就是说，"h ≤ 1e-8"只能保证：边权在阈值附近时，没有长度 ≤4–5 的环。边权约 0.3 时，长度 ≥6 的环可以通过 h_tol，阈值化（t=0.2）后这些边仍保留，图就有环。实测最短环长 6–7、环上边权 0.29–0.30，与此表一致。
   - AL 停在一个很小但不为 0 的 h 上，是因为两股力量在对抗：门控 prior 对环上的边有 O(1) 的梯度；h 对这条边的梯度和 h 同量级（约 1e-9），要乘上极大的 rho 才能抗衡。
     - 8 个有环的 seed 中，7 个 `sol_success=False`：seed 0 的 h=1.55e-8 > h_tol，最后是 rho 到上限才停；其余在 1e-9 到 1e-8 之间。
     - seed 9 的 h=4.6e-10，被算作成功，但阈值化后仍有环。
   - 调小 h_tol 只能把盲区推到更长的环（比如 1e-12 时盲区从 L≈8 开始），同时 rho 更大，数值更不稳定，不能从根本上解决问题。
   - soft expm 符合"无环优先、prior 被放弃"的预期：它的路径项和 h 一样带 1/k!，h 看不见的长环，对路径项的贡献也同样小，prior 不会往这个盲区推。所以 d40 上 soft expm 满足率只有 60.5%，但 10 个 seed 全部无环。
   - 结论：连续无环函数 h 有一个随环长指数缩小的盲区；只要 prior 项在这个盲区里有 O(1) 的收益，AL 意义下的 "hard" 无环约束就会失效。
6. **度量尺度不匹配是根本原因。**

   | 路径度量 | 一个长度为 L 的环对路径项的贡献 | 对 h 的惩罚 |
   |---|---|---|
   | expm（带 1/k!） | $\sim(w^2)^L/L!$ | $\sim L\,(w^2)^L/L!$，同一量级 |
   | 门控（无 1/k!） | $\sim g^L\approx0.94^6\approx0.7$，量级 O(1) | $\sim4\times10^{-9}$ |

   - expm 的路径项和 h 都带 1/k!，靠环划不来，所以 soft expm 在 d40 上 10 个 seed 全部无环。
   - 门控去掉 1/k! 是为了不惩罚长路径（hard 对任意长度的路径满足率都是 100%；soft expm 在 d40 上路径长 1 时满足率 75%，长 2 和 ≥3 时只有约 55%）。但代价是环的收益也变成了 O(1)，而连续的无环惩罚项挡不住长的弱环。
7. **hard 在结构上就不会有这个问题。** 固定 order π 后，只允许沿 π 方向的边。把节点按 π 排列，G 是严格上三角矩阵，$G^d=0$，走法等于路径，$(I-G)^{-1}=\sum_{k<d}G^k$ 精确成立。无环由结构保证，不依赖可能失效的惩罚项。

### 论文中可以写的点

- 不随路径长度衰减的路径度量（门控）和连续的无环惩罚（NOTEARS 型 h）放在一起，在原理上不一致：路径项奖励长的弱环，而 h 对这类环的惩罚低于数值容差。要使用这种度量，需要在结构上保证无环，NoCurl 的固定 order 正好提供这个保证。
- 连续无环约束在 AL 下只是数值意义上的 hard：h ≤ h_tol 只能排除边权接近阈值时的短环（w≈t 时 L≤4，w≈0.3 时 L≤5），对更长的环有一个随环长指数缩小的盲区（$L\,w^{2L}/L!$）。任何在长环上有 O(1) 收益的 prior 项都会把解推进这个盲区。这是 soft 方法在加入长度中性的路径约束时的一般性局限，不只是门控的问题。NoCurl 的固定 order 在结构上保证无环，没有这个盲区。
- 实验支撑：同样的门控约束，d10 上 hard 比 soft 高 0.109；d40 上 soft 8/10 个 seed 得到有环的图。这说明门控约束和 hard 是一起起作用的，单独换门控不行。
- [1110] 的 $p(W)=\sum_{k=1}^{d}|W|^k$（原文 Eq. 12；b(W) 也求和到 d）同样不带 1/k!。截断到有限项只能保证结果有限，不能消除环的收益：
  - 环长 L < d 的环在前 d 项里就能出现，而且可以绕 ⌊d/L⌋ 圈；强连通分量内任意两点之间都有长度 < d 的走法。
  - 收益和惩罚之比仍然悬殊：|W|=0.3、L=6 时，路径项多出约 $0.3^6\approx7\times10^{-4}$，h 只增加约 $4\times10^{-9}$。
  - [1110] 的 ε=10 很大，对放大的需求更强；但它还乘了一个二值 mask b(W)：一旦阈值化后的图里已有 i⇝j 的路径（包括经过环的路径），这一项就关掉。full run 结果（见下一节）：d30 有 3/10、d40 有 2/10 个 seed 阈值化后有环；而 d40、d50 所有 seed 的连续解里都有环，并因此出现"假满足"。
- [1110] 的 Lemma 1 说 ε ≥ f(ϵ0, σ) 时，约束满足就意味着阈值化后存在路径。但 f 随 d 和弱边密度增大：在非线性大图里，W 是 MLP 的导数，不会恰好为 0，阈值以下有大量弱边，弱边走法就能把 p 撑过 ε=10。实验上 d40 有 30–60% 的 prior 被"假满足"。这说明 [1110] 的理论保证在非线性、大图设置下实际不成立：阈值只出现在不可微的 mask b(W) 里，连续项 p(W) 本身不认阈值。
- 门控 soft 本身也只用了前 d−1 项（$\sum_{k=1}^{d-1}G^k$），d40 上照样出环，这就是"截断不能解决问题"的直接证据。
- 如果以后想让门控 soft 成为一个能正常出结果的消融，需要给它配一个同样尺度的无环项，比如用 G 算 $\operatorname{tr}\sum_k G^k$。这相当于改方法，目前没做。

## 论文 baseline：soft + [1110] 的 binary-masked 约束（2026-12-04）

论文中的 soft baseline 改用 PE-NOTEARS [1110] 原文的约束，其余设置（数据、prior、NV loss、quasi-MCP、λ1=0.035、λ2=0.01、revive、order 初始化）和 hard 一致，只有 prior 约束不同。

- 原文 Eq. 12、15、16、18：
  $$\gamma\sum_{(i,j)\in A} b_{ij}(W)\,\mathrm{ReLU}\big(\epsilon-p_{ij}(W)\big),\quad p(W)=\sum_{k=1}^{d}|W|^k,\quad b(W)=\mathbb{I}\Big(\sum_{k=1}^{d}\mathbb{I}(|W|\ge\epsilon_0)^k=0\Big)$$
  - **求和上界是 d，不是 d−1**（原文 Eq. 12、16）。在 DAG 上两者完全相同，只有有环时才有差别。
  - b(W) 是二值 mask：阈值化后的图里还没有 i⇝j 路径时为 1，已有路径时为 0。它几乎处处梯度为 0，所以梯度只来自 ReLU 里的 p。
  - ReLU 激活时梯度恒为 $-\nabla p_{ij}$，与 ε 的大小无关；ε 只决定这一项何时关闭。
- 参数：
  - 边阈值 ϵ0 = `--w_threshold` = 0.2，和 hard 的阈值 t 相同。原文线性设置用 0.3；我们的非线性设置所有方法统一用 0.2。旧的 `--compare` 实现传入的也是 `--w_threshold`，所以 compare 的阈值同样是 0.2。
  - 路径阈值 ε = 10，权重 γ = τ = 1，均为原文默认值。
  - 原文的 L2 loss + L1（λ=0.1）不沿用。为了公平，loss 和稀疏项与 hard 保持一致。
- 代码：`nonlinear_order_init.py --path_measure masked --epsilon 10`，函数 `_masked_paths`。
  - 和旧的 `--compare`（`linear._exist_paths2`）的区别：旧版用 softplus（sharpness 50）代替 ReLU，ε 写死为 10。新版用原文的 ReLU，ε 从命令行传入。sharpness→∞ 时两者数值完全一致（已验证）。
  - 梯度的有限差分相对误差为 5e-9。
  - smoke test（d10 seed 0）：F1 0.629，满足率 100%，无环，用时约 3 分钟。
- sh：`run_nonlinear.sh` 默认 `PATH_MEASURE=masked`、`EPSILONS=(10)`、`NODE_COUNTS=(10 20 30 40 50)`，文件名后缀为 `_masked`。输出目录 `nonlinear_exist_path_pairs_order_init/`，与门控 soft 的文件名不冲突。

### full run 结果（2026-12-04）

d50 只跑完 9/10 个 seed，hard 的 d50 也取同样 9 个 seed。masked 有环的 seed，先从最弱的边开始删到无环，再评估（只作参考；论文中要如实报告有环的 seed 数）。

| d | 方法 | F1 | FDR | SHD | 边数 | 满足率 | 有环 seed |
|---|---|---|---|---|---|---|---|
| 10 | masked | 0.687 | 0.158 | 10.5 | 13.9 | 92.6% | 0/10 |
| | hard | 0.710 | 0.088 | 9.4 | 12.8 | 100% | — |
| | RESIT | 0.713 | 0.115 | 9.3 | 13.8 | 75.5% | — |
| | soft expm | 0.627 | 0.009 | 10.7 | 9.5 | 58.8% | 0/10 |
| 20 | masked | 0.624 | 0.276 | 26.3 | 31.0 | 89.4% | 0/10 |
| | hard | 0.697 | 0.137 | 19.6 | 27.3 | 100% | — |
| | RESIT | 0.587 | 0.241 | 25.8 | 25.6 | 58.0% | — |
| 30 | masked | 0.566 | 0.314 | 45.0 | 43.9 | 71.1% | 3/10 |
| | hard | 0.714 | 0.182 | 29.6 | 46.5 | 100% | — |
| | RESIT | 0.553 | 0.270 | 42.3 | 37.0 | 45.5% | — |
| 40 | masked | 0.490 | 0.439 | 72.3 | 64.2 | 51.2% | 2/10 |
| | hard | 0.700 | 0.208 | 42.2 | 63.6 | 100% | — |
| | RESIT | 0.502 | 0.303 | 61.3 | 45.5 | 39.8% | — |
| | soft expm | 0.665 | 0.207 | 46.2 | 61.3 | 60.5% | 0/10 |
| 50（9 个 seed） | masked | 0.272 | 0.783 | 189.1 | 171.6 | 30.2% | 0/9 |
| | hard | 0.582 | 0.431 | 85.9 | 107.7 | 100% | — |
| | RESIT | 0.465 | 0.286 | 78.3 | 48.4 | 28.6% | — |

hard 减 masked 的 F1 差（均值 ± 标准误，胜/负）：

| d | F1 差 | 胜/负 | 只看无环 seed |
|---|---|---|---|
| 10 | +0.023 ± 0.038 | 6/4（不显著） | — |
| 20 | +0.073 ± 0.018 | 8/2 | — |
| 30 | +0.148 ± 0.019 | 10/0 | +0.147（7/0） |
| 40 | +0.211 ± 0.024 | 10/0 | +0.222（8/0） |
| 50 | +0.310 ± 0.020 | 9/0 | — |

masked 和 soft expm 对比（只有 d10、d40 有 expm 结果）：

| d | F1 差（masked 减 expm） | 满足率差 | SHD 差 |
|---|---|---|---|
| 10 | +0.060 ± 0.052（7/3） | +33.8 个百分点（10/0） | −0.2 |
| 40 | −0.176 ± 0.017（0/10；只看无环 seed 为 −0.179，0/8） | −9.3 个百分点（3/7） | +26.1（10 个 seed 全部更差） |

- d10：masked 是最强的 soft。没有 1/k!，推动力更强，多找回 23 条真边（117 对 94），代价是多 17 条捷径错边（18 对 1）。hard 和它打平。
- d40：expm 明显更好。错边分类（10 个 seed 合计，真边 / 捷径 / 反向 / 其他）：expm 472 / 89 / 7 / 45，masked 353 / 31 / 13 / 245。
- 每个 seed 的 prior 拟合时间：masked 在 d10 约 11 秒，d40 约 695 秒，d50 约 5.3 小时；expm 在 d10 约 147 秒，d40 约 4285 秒。
- 结论：hard 在所有规模上 F1 都不低于 [1110] 原文约束的 soft（d10 打平，d20–d50 显著更好），而且只有 hard 的满足率是 100%。masked 在小图强、expm 在大图强，hard 在两个规模上都不低于两者中较好的那个。

### 为什么大图上更差（即使去掉阈值化后有环的 seed）

"无环"的 seed 只是阈值化后无环。d40 上 10 个 seed 的连续解里都有环，优化过程本身已被扭曲：

| d40 | masked | expm |
|---|---|---|
| \|W\| 的谱半径（无环图为 0） | 0.89–1.20 | 0.16–0.31 |
| 未阈值化的 h | 3e-8 到 3e-7（高于 h_tol，rho 到上限，`sol_success=False`） | 1e-9 到 8e-9 |
| 训练 NLL（不加 prior 时约 −10 到 −12） | −2.8 到 1.4 | −4.9 到 −7.5 |

三个原因叠加：

1. **假满足：约束被弱边走法撑大后提前关闭。**
   - 叠加起来的不只是"长路径"，而是大量经过弱边的走法，包括绕环的走法。大图里阈值以下的弱边很多，走法的数量随长度增长得很快。
   - 再加上连续解里有环，|W| 的谱半径大于 1，$\sum_k|W|^k$ 就会指数增长，超过 ε=10。
   - 这些弱边单独看都在 0.2 以下，所以阈值化后 i 到 j 没有路径，可是 ReLU(10−p)=0，这个 prior 已经不再起作用了。b(W) 防不住这种情况：它只在"阈值化后已有路径"时关掉约束，而这里是 p ≥ ε 让约束自己关掉的。
   - d40 上大约 30–60% 的 prior 是这种情况（例如 seed 4 有 81/125 个，seed 1 有 77/122 个）。d50 seed 0：147 个 prior 中 145 个的 p ≥ 10，但满足率只有约 30%。
2. **推力太强。** 约束关掉之前，ReLU 的梯度恒为 $-\nabla p$，大小不会减弱；$\nabla p$ 作用在 i 到 j 所有走法上的所有边，包括大量弱边。大约 100 个 prior 一起推所有走法上的弱边，推过 0.2 的弱边就成了错边。d40 上"其他错边"有 245 条，expm 版只有 45 条。expm 版用 ε=0.05 的 hinge，达到 0.05 就不再推，力度温和得多。
3. **AL 不收敛，拟合被破坏。** prior 和 h 一直在对抗，rho 到上限，问题病态，数据拟合被牺牲（NLL 差很多），真边也更难学出来（353 对 expm 的 472）。

- seed 3 和 seed 7 的谱半径是 0.89（小于 1），没有假满足，但原因 2 和 3 仍在，所以同样比 expm 差。
- d10 没有这些问题：|W| 的谱半径只有约 0.13，走法总和很小；prior 只有约 10 个，推力有限。所以 masked 在 d10 上只表现出推动力强的好处。
- d30、d40 部分 seed 阈值化后仍有环：环上部分边超过 0.29。d50 的环大多经过阈值以下的弱边，阈值化后断开，所以 d50 没有评估失败，但 prior 基本没被满足、错边很多。

## d10–d50：hard（RESIT order）与 RESIT 对比（2026-12-04）

- hard：`nonlinear_nocurl_exist_path_pairs/`，后缀 `_orderresit_order_fit`。
- RESIT（n1000）：d10、d40 在 `nonlinear_resit_exist_path_pairs_1000/`；d20、d30、d50 在 `nonlinear_resit_exist_path_pairs/`。
- soft expm 只有 d10、d40（`trials/`）。soft + masked（论文 baseline）的结果见上一节。
- d50 记录时只跑完 7/10 个 seed（0、1、2、4、5、6、9）。

| d | 方法 | F1 | TPR | FDR | SHD | 满足率 | 用时 (s) |
|---|---|---|---|---|---|---|---|
| 10 | hard | 0.710 | 0.585 | 0.088 | 9.4 | 100% | 45 |
| | RESIT | 0.713 | 0.605 | 0.115 | 9.3 | 75.5% | 16 |
| | soft expm | 0.627 | 0.470 | 0.009 | 10.7 | 58.8% | 147 |
| 20 | hard | 0.697 | 0.588 | 0.137 | 19.6 | 100% | 304 |
| | RESIT | 0.587 | 0.483 | 0.241 | 25.8 | 58.0% | 98 |
| 30 | hard | 0.714 | 0.633 | 0.182 | 29.6 | 100% | 845 |
| | RESIT | 0.553 | 0.448 | 0.270 | 42.3 | 45.5% | 267 |
| 40 | hard | 0.700 | 0.629 | 0.208 | 42.2 | 100% | 1627 |
| | RESIT | 0.502 | 0.395 | 0.303 | 61.3 | 39.8% | 552 |
| | soft expm | 0.665 | 0.590 | 0.207 | 46.2 | 60.5% | 4285 |
| 50（7 个 seed） | hard | 0.591 | 0.591 | 0.403 | 81.3 | 100% | 3698 |
| | RESIT | 0.464 | 0.347 | 0.296 | 79.0 | 29.4% | 1064 |

hard 的用时包括算 RESIT order 的时间。

按 seed 配对的 F1 差（hard 减 RESIT）：d10 −0.003 ± 0.039（7/2），d20 +0.110 ± 0.028（9/1），d30 +0.160 ± 0.022（10/0），d40 +0.199 ± 0.016（10/0），d50 +0.127 ± 0.016（7/0）。

结论：
- 满足率在所有 d 上都是 100%。F1 在 d10 和 RESIT 打平，d20–d50 明显高于 RESIT。RESIT 随 d 增大下降很快（0.71 → 0.46），hard 在 d10–d40 稳定在约 0.70。
- **d50 的 F1 掉到约 0.60，有两个问题：**
  1. **seed 1 是 blow-up。** 倒数第二步，rho_i 到 1e9–1e10 时，边数 88 → 128，maxW 6.1，F1 0.507，SHD 108。
     - 这个 seed 的 F1 仍高于 RESIT（0.434），满足率 100% 对 20%，但 SHD 明显更差（108 对 79）。
     - 跳变不在最后一步，所以严格按"maxW > 5 且最后一步跳变 > d/2"判不出来。**规则建议改为"任一步跳变 > d/2"。**
     - 去掉 seed 1：hard F1 0.605，RESIT 0.469，差 +0.136（6/0）；SHD 76.8 对 79.0。
  2. **没有 blow-up 的 seed，AL 也加了很多错边。** 按单个 seed 统计 AL 相对第 2 步新加的边：

     | | 真边 | 捷径错边 | 其他错边 |
     |---|---|---|---|
     | d40 | 17–30 | 1–8 | 5–14 |
     | d50（去掉 seed 1） | 19–32 | 2–11 | 20–36 |

     d50 的 FDR 0.38，SHD 只和 RESIT 相当。seed 2、seed 9 最后一步也有小跳变（4 条和 10 条边，maxW 2.1），说明大图上 AL 后期不稳定。

## 待解决：blow-up 和大图上的 AL 不稳定（计划 2026-12-05 开始）

现在剩下的主要问题是 blow-up，以及 d50 上 AL 后期大量加错边。两者可能是同一个原因。关键是先判断：**问题出在门控本身，还是优化方案（AL + L-BFGS-B）？**

### 假设 A：门控的问题

- 门控对 W 的梯度是 $\frac{\partial G}{\partial W}=\text{scale}\cdot s\,\sigma(1-\sigma)\cdot 2W$。s=100 时 sigmoid 很陡，只有 W 在 c=0.25 附近一个很窄的区间里梯度明显；W ≪ c 或 W ≫ c 时梯度都几乎为 0。
- 推论：
  - 已经打开的边（W > c）再增大，R 几乎不变，所以约束违反时无法靠加强现有边来满足；
  - 还没打开的边梯度又很小，乘子只能一直变大，直到 rho 很大时，一次 L-BFGS 步同时把很多边推过 c，表现为边数跳变；
  - 大 rho 乘上陡峭的 sigmoid，梯度在 c 附近非常大，容易一步冲过头，可能解释 maxW 6.1。
- 这也和之前搁置的"gate/sigmoid 设计"（c、s、δ_g）是同一个问题。

### 假设 B：优化方案的问题

- AL 对不等式约束 R ≥ ε 把 rho 推到 1e7–1e10，问题严重病态，L-BFGS-B 的 Hessian 近似在这种尺度下不可靠。
- rho 每次乘 10，惩罚项的尺度突变，前一步的解对新问题可能已经很差。
- 有些约束在当前 order 和压缩（λ2、MCP）下本来就很难满足，例如 prior 目标节点的 MLP 被压死、真路径被 order 挡住，只能靠新开边满足。这时乘子会无限增大，直到某一步把一堆边强行推开。
- revive 在每个 rho 层级都可能重置节点，可能和跳变同时发生。
- 这对应之前计划的 DAGMA 风格外层框架：central path 加 log barrier，不需要极大的 rho。

### 区分两者的诊断（先做便宜的）

1. **读已有的 al_history**（不用重跑）：d50 seed 1 以及其他 d 的跳变步，看 rho、违反的约束数和最大违反量、`revived` 是否同时发生、L-BFGS 是否成功。
2. **看跳变时新加了哪些边**：是集中在违反约束的 prior 目标节点附近（说明是约束逼出来的），还是到处都有（说明是数值失稳）。同时看违反的约束是否本身"难以满足"（目标节点被压死，或真路径被 order 挡住）。
3. **单 seed 对照实验**（d50 seed 1；d50 一个 seed 约 1 小时，也可以先找一个更小 d 的复现例子）：
   - (a) rho 增长从 ×10 改成 ×2 或 ×3，门控不变 → 如果 blow-up 消失，指向优化方案；
   - (b) 门控换平滑一些（比如 s 更小），或者 hard 改用 expm 路径度量（之前提过的 hard + expm 消融），优化方案不变 → 如果 blow-up 消失，指向门控；
   - (c) 关掉 revive → 排除 revive 的影响。
4. 同时统计 d50 每个 rho 层级新加的错边数，确认"其他错边多"是不是也集中在大 rho 阶段。如果是，两个问题可以一起解决。

### 2026-12-05：诊断结果和第一步改动（把门控换成瓶颈度量）

- **诊断（第 2 步初始解，门控）：** d40、d50 上约 88% 的 prior 一开始不满足；只有 2–4% 是目标节点塌缩。被违反 prior 的最强 |∂R/∂W| 跨 6 个数量级（10% 分位约 1e-5，中位数约 0.01），22% 小于 1e-3；最佳路径上最弱的边中位数约 0.05。需要的乘子约与梯度成反比，所以 ρ 被推到 1e7 以上。结论：主因是门控在弱边上太平（假设 A）。
- **改法：瓶颈（max-min，widest path）度量**，`nonlinear_nocurl.py --path_measure bottleneck --epsilon 0.25`，函数 `_bottleneck_paths`：
  $$B_{ij}=\max_{P:\,i\leadsto j}\ \min_{(a,b)\in P}W_{ab},\qquad c_{ij}=\tau-B_{ij}\le0,\quad \tau=t+\delta=0.25$$
  - $B_{ij}\ge t$ 当且仅当阈值化后 i 可达 j：严格等价，不需要标定 ε，没有 s、c；取 max 而不是求和，弱路径不会累加，环也没有收益。
  - 梯度只落在最优路径的瓶颈边上，大小恒为 1；对第一层权重 u 有 $\nabla_u W=Qu/\sqrt{u^\top Qu}$，是 0 次齐次的，边再弱梯度也不变小（门控里的 $W^2$ 会让它随 u 线性趋于 0）。塌缩节点仍需 revive。
  - 按支撑集的拓扑序做 DP；与暴力枚举一致，梯度与有限差分一致；d50、150 个 prior 时每次调用约 2 ms。
  - AL（PHR）不变。
- **smoke test（d10 seed 0）：** F1 0.625（门控 0.516），满足率 100%，最大 rho_i 1e5（门控 1e7），用时约 26 秒。
- **测试用的 (d, seed)**（`run_nonlinear_nocurl.sh` 的 `RUN_PAIRS`，默认 `PATH_MEASURE=bottleneck`，文件名后缀 `_bottleneck`）：
  - d50：1（blow-up）、8（F1 最差）、9（ρ 1e9 + 跳变）、2（对照）
  - d40：5、8（大跳变）、2（ρ 1e8 + maxW 1.9）
  - d30：2（ρ 1e9 + maxW 1.4）、8（对照）
  - d20：3（F1 最差）、7（对照）
  - d10：0（AL 选错路线）、9、6（ρ 1e7）、2（对照）
- 看的指标：最大 rho_i、边数跳变、maxW、F1、FDR、满足率，与同一 seed 的门控结果对比。

### 2026-12-06：硬 max-min 的结果，以及平滑 max 版本

**硬 max-min 对比门控（15 个测试 seed，满足率都是 100%）：**
- blow-up 消失：所有 seed 的 maxW ≤ 1.2。d50 seed 1 的 F1 从 0.507 提到 0.629，训练 NLL 从 2.45 降到 −6.89。
- 边集在 ρ ≤ 1e2 时就定下来了；之后 ρ 继续推到 1e7–1e8，只是为了把约 1e-5 的残差压到 h_tol=1e-8（有 0.05 的余量，这一步其实不必要）。用时减少 20–60%。
- F1：15 个 seed 合计 −0.015 ± 0.020（5 胜 9 负）；d50 +0.035（3/1），d40 −0.062（0/3），d20 −0.055（0/2），d10 −0.015（2/2）。SHD 平均 −3.6。
- 原因：AL 新加的边（12 个 seed 合计，真边 / 捷径错边 / 其他错边）：门控 199 / 77 / 176，max-min 161 / 33 / 130。max-min 每个 prior 只推当前最强路径上的瓶颈边（贪心、最省边），找回的真边更少；d50 上少加错边的收益更大，d20、d40 上少找回真边的损失更大。

**平滑 max 版本**（`--bottleneck_beta 50`，文件名后缀 `_bottleneck_b50`；`run_nonlinear_nocurl.sh` 默认 `BOTTLENECK_BETA=50`，`RUN_PAIRS` 不变）：
$$b_v=\frac1\beta\log\sum_{u\to v}\exp\big(\beta\min(b_u,W_{uv})\big),\qquad c_{ij}=0.25-b_j\ (\text{从 }i\text{ 出发})$$
- min 保持硬的，只把对路径的 max 换成 log-sum-exp。比最优路径弱约 1/β 以内的路径也能拿到梯度。
- 不归一化的 LSE 会高估，每个节点最多高估 log(入边数)/β。在硬 max-min 的 d40、d50 解上实测：β=50 时最多 +0.022，小于余量 0.05，所以阈值化后仍然满足。归一化的 LSE 低估太多（β=50 时中位数 −0.08），不采用。
- 实现：用 torch autograd 计算梯度；β=1e5 时与硬版本一致；梯度与有限差分一致；d50、150 个 prior 时每次调用约 17 ms（硬版本约 2 ms）。
- smoke test：d10 seed 0 的 F1 0.625（门控 0.516，硬 max-min 0.625）；seed 9 的 F1 0.645（门控 0.625，硬 max-min 0.452）；满足率都是 100%。

### 之后

- 根据诊断结果，决定是改门控（c、s 的设计，或换路径度量），还是换外层框架（DAGMA 风格）。
- blow-up 处理之前，按规则报告包含和不包含 blow-up seed 的统计，不能悄悄去掉 seed。

## 后续计划

- **默认用 RESIT 的 order**（已在 d10–d50 上使用）。
- **soft + masked（[1110] 约束，论文 baseline）的 full run 已完成**（d50 还差 1 个 seed），结果和机制见"论文 baseline"一节。
- **处理 blow-up**：先按上一节的诊断判断是门控还是优化方案的问题，再决定改什么。
- **用 DAGMA 风格的方案替换 AL（如果诊断指向优化方案），同时处理 seed 0 这类 AL 路线问题和 blow-up。**
  - 要换的是外层框架，不只是内层的 L-BFGS-B。只换内层求解器而外层不变，大概率解决不了路线选择问题。
  - 可以借鉴 DAGMA 的 central path：逐步减小 score 的权重 μ，让约束逐渐占主导，不再像 AL 那样把 rho 推到 1e7–1e9。预期有两个好处：
    1. 约束逐步收紧，前期 likelihood 的影响更大，可能不容易逼出捷径边；
    2. 不需要极大的 rho，blow-up 也可能一起缓解。
  - DAGMA 的 log-det 无环项用不上，因为固定的 p 已经保证无环。需要的是把 barrier 加 central path 的思路用到路径约束 R ≥ ε 上，形式上是对路径约束加 log barrier。
- **λ2 固定为 0.01，不再调整**（2026-12-03 决定）。
  - 0.01 是 NOTEARS-MLP 的默认值。把 λ2 调到最优不是本文的目的。
  - 把 λ2 调到最优会缩小 soft 和 hard 的差距，反而更难证明我们方法的优势。
  - 结论 4 中的压缩问题只作为观察记录，不通过调 λ2 来解决。
- **定稿前把 seed 扩到 20–30 个**，因为目前 10 个 seed 的配对差标准误约 0.03–0.04。

### 2026-12-06 smoothed bottleneck β=50 results (same 15 seeds)
- Old gate and max-min results were moved to `nonlinear_nocurl_exist_path_pairs_maxmin/`. Comparison script: scratchpad `three_way.py`.

  | | Mean F1 | Mean SHD | Mean time (s) |
  |---|---|---|---|
  | gate | 0.649 | 43.2 | 1085 |
  | max-min | 0.634 | 39.6 | 712 |
  | b50 | 0.655 | 38.5 | 929 |
  | RESIT | 0.568 | — | — |

- b50 − gate: dF1 +0.006 ± 0.012 (W/L 8/7), dSHD −4.7.
- b50 − max-min: dF1 +0.021 ± 0.018. It recovers d20 (+0.057) and d40 (+0.065), but is −0.025 at d50 (0/4).
- No blow-ups: maxW ≤ 1.2 and edge jumps are small. d50 s1 is 0.580 (gate 0.507, max-min 0.629). Max ρ is still 1e7 (1e9 for d50 s8).
- **Bias problem:** d50 s2 is satisfied in the continuous constraint (142/142) but only 140/142 after thresholding.
  - Those pairs reach LSE = 0.2500 exactly at the boundary, while the true bottleneck is 0.1957 < t.
  - Overestimate 0.054 > margin 0.05.
  - My earlier +0.022 bound was measured on max-min solutions. When the optimizer uses LSE directly, it exploits the overestimate by spreading weight over many parallel paths, so the bias is larger.
  - Fix options: β=100; margin ≥ log(m)/β; or a final step that checks/polishes with the hard bottleneck.

### 2026-12-06 decision: one constraint (exact bottleneck) + smoothing AL as the solver
- Paper theory is defined only on the exact constraint B_ij(W) = max_path min_edge W ≥ t + m (m = 0.05). It has three properties:
  - exact characterization: B ≥ t ⇔ a path exists after thresholding;
  - boundedness: B ≤ max W;
  - unit subgradient.
- The fixed-β LSE (b50) is rejected as the constraint. It is an upper bound of B, so it can show false feasibility (d50 s2), which would contradict our critique of [1110].
- Solver: smoothing AL (Chen 2012 Math. Program.; smoothing ALM, e.g. Xu–Ye–Zhang 2015 J. Global Optim. — verify the citation).
  - Smoothing: soft-max and soft-min (log-sum-exp) at temperature β.
  - Error: |b^β − B| ≤ (d−1) log d / β. Gradient consistency holds as β → ∞.
  - β starts at 50 and is multiplied by 10 together with each ρ_i increase, up to β_max = 5000. At d50 the worst-case bound at β_max is 49·log50/5000 ≈ 0.038 < m.
  - Multiplier update uses the smoothed residual.
  - All feasibility decisions use the exact B: stall/ρ increase, revive, termination, logging, `continuous_priors_satisfied`.
  - Termination requires exact feasibility ≤ h_tol and β = β_max. If the exact constraint is already met but β < β_max, β is raised and the problem re-solved.
- Code: `--bottleneck_beta` (β0) and `--bottleneck_beta_max`. The sh defaults are 50 and 5000, tag `_bottleneck_b50to5000`. al_history records `bottleneck_beta` and `max_violation_smoothed`.
- Backups in scratchpad: `*.bak_b50fixed`.

### 2026-12-06 smoothing AL (β 50→5000) results, 15 seeds (`nonlinear_nocurl_exist_path_pairs/`, scratchpad `four_way.py`)

| Method | Mean F1 | Mean SHD | Seeds at 100% satisfaction | Median max ρ | Mean time (s) |
|---|---|---|---|---|---|
| gate | 0.649 | 43.2 | 15/15 | 1e8 | 1085 |
| max-min | 0.634 | 39.6 | 15/15 | 1e7 | 712 |
| b50 fixed | 0.655 | 38.5 | 14/15 | 1e7 | 929 |
| **anneal** | **0.665** | **37.5** | **15/15** | **1e5** | 1437 |
| RESIT | 0.568 | — | — | — | — |

- anneal − gate: +0.016 ± 0.011 (W/L 10/5), dSHD −5.7.
- anneal − max-min: +0.031 ± 0.017 (8/4).
- anneal − b50: +0.010 ± 0.005 (6/2); d50 4/0.
- d50 s2 false satisfaction fixed: 100%, F1 0.724.
- No blow-ups: maxW ≤ 1.2.
- **Defect:** 3 seeds (d50 s2, d50 s8, d40 s2) end with the smoothed residual at 0 at β_max, but the exact residual is 2e-5 to 1.5e-4 (> h_tol = 1e-8). LSE bias at β = 5000 is about 1e-3, so the smoothed gradient vanishes and ρ climbs to 1e16. That costs about 100 useless solves each (edge set unchanged, lbfgs fails) and marks the run `success = False`. Thresholded satisfaction is still 100% because B ≥ 0.2499 > t. So F1 is unaffected; only time and the success flag are hurt.
- Proposed fix (principled): termination = smoothed residual ≤ h_tol at β_max, together with the bound sup|b^β − B| ≤ (d−1) log d / β_max < m. This gives a theorem: exact B ≥ t + m − ε_β > t, so every prior survives thresholding. Choose β_max ≥ 2(d−1) log d / m. The exact B is then a reported check only.
- **Termination changed (2026-12-06).** The AL now solves the smoothed problem.
  - Stall/ρ, revive, and termination all use the smoothed residual. It stops when β = β_max = 5000 and the smoothed residual ≤ h_tol.
  - The guarantee comes from (d−1) log d / β_max < m (d50: 0.038 < 0.05).
  - The exact B is only logged: `max_violation_exact` in al_history, plus the new result field `bottleneck_min_slack_over_threshold` = min(B − t), which should be > 0.
  - `continuous_priors_satisfied` still uses exact ≤ h_tol, so it can read e.g. 141/142 while every prior holds.
  - d10 s9 smoke: F1 0.645, 100%, success = True, slack 0.050, 43 s.
  - The 3 stuck seeds became smoothed-feasible at β_max when ρ was 1e10–1e12, so they should now stop there.
  - Backup: scratchpad `nonlinear_nocurl.py.bak_exactterm`.

### 2026-12-07 full run: smoothing AL (β 50→5000, smoothed termination), d10–50 × 10 seeds (scratchpad `full_cmp.py`)
F1 (anneal / gate / RESIT / soft masked):

| d | anneal | gate | RESIT | soft masked |
|---|---|---|---|---|
| 10 | 0.712 | 0.710 | 0.713 | 0.687 |
| 20 | 0.674 | 0.697 | 0.587 | 0.624 |
| 30 | 0.695 | 0.714 | 0.553 | 0.578 |
| 40 | 0.700 | 0.700 | 0.502 | 0.480 |
| 50 | 0.619 | 0.582 | 0.457 | 0.268 |

- **anneal − gate, all 50:** −0.001 ± 0.006 (W/L 22/24, p = 0.60). Tie overall.
  - d20 −0.024 (1/8, p = 0.03); d30 −0.019 (2/7, n.s.); d50 +0.037 (8/2, p = 0.02), SHD 69 vs 85.
- **anneal − RESIT:** +0.117 (42/7).
- **The 15-seed subset** (+0.017 vs gate) overstated the gain: those seeds were picked as gate problem cases (selection / regression to the mean).
- **Mechanism:** anneal adds fewer edges than gate (nnz d50 86 vs 105; d20 26.0 vs 27.3). Gate's walk series strengthens many edges, while bottleneck strengthens only the path edges.
  - At d20/30, gate's extra edges are mostly TP: TPR +0.03, same FDR.
  - At d50 they are mostly FP: FDR 0.42 vs 0.33.
- **Robustness (anneal):**
  - 50/50 success; 100% satisfaction; min slack B − t ≥ 0.0497.
  - 0 blow-ups (gate 1).
  - No ρ cap: the 3 previously stuck seeds now finish at ρ 1e7–1e8.
- **Not solved:** median max ρ is still 1e6–1e8. The smoothed termination at h_tol = 1e-8 brings it back.
- **Time:** anneal is about 1.3–1.7× gate (d50 3798 vs 2882 s). Plus RESIT order time (d50 about 1060 s for full RESIT); not yet in the totals.
