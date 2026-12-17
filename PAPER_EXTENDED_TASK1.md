# Why Quantum Neural Networks Are Hard to Train: An Empirical Study of Barren Plateaus

**Author / Researcher:** Akbar Sharipov

## 1  Related Work
Before we describe our own study, we first explain how we organize the earlier work. We split it into four groups, and each group answers one simple question: why do gradients vanish, what makes them vanish faster, how can we avoid it, and how can we tell in advance that a circuit will fail? We use this order because it is also the order in which the field grew, and it is the same order in which we build our experiment.

The first question came from McClean et al. (2018), who showed that in a random quantum circuit the gradient gets exponentially smaller as the number of qubits grows. They proved this with a tool from probability called concentration of measure, and then checked it with computer simulations. As a result, the loss landscape becomes almost completely flat, which is why people call it a “barren plateau”: the optimizer stands on a flat floor and has no direction to follow. However, a random circuit is the worst case, and real models are not built at random. Holmes et al. (2022) took the next step and linked the problem to expressibility, showing that the more states a circuit can reach, the smaller its gradients become. Ortiz Marrero et al. (2021) then found a second cause, which is strong entanglement between the part of the network we measure and the part we ignore. These papers tell us what can go wrong, but each one looks at a single cause. Because of this, we keep the random-circuit result of McClean et al. as a reference line in our study, and we measure how far real circuits stay from it as we change their size and depth.

Once the cause was known, the next question was what makes the plateau appear sooner or later. Cerezo et al. (2021) showed that the choice of cost function matters a lot: a global cost, which looks at all qubits at once, gives a plateau even in a shallow circuit, while a local cost, which looks at one qubit at a time, stays trainable as long as the circuit is shallow. Then Wang et al. (2021) showed that noise on real hardware is a separate cause, because noise washes out the gradient more and more as the circuit gets deeper, whatever cost function or starting point we choose. Both papers combine proofs with numerical checks, but each one changes a single factor and holds the others fixed. This is the first thing we do differently: we put cost type, depth, size and noise into the same experiment, so we can see how they work together instead of one by one.

If plateaus are so common, the third question is how to avoid them, and here the papers offer practical tricks. Grant et al. (2019) start the circuit close to the identity, so the gradient is not tiny at the first step, and Zhang et al. (2022) reach a similar goal by drawing the starting values from a narrow Gaussian distribution. Skolik et al. (2021) take another route, called layerwise learning, in which the circuit starts shallow and gets new layers one by one during training. Pesah et al. (2021) then show that the design of the circuit itself can help, because quantum convolutional networks do not suffer from plateaus. This last result is one reason why we test structured circuits next to expressive ones. Still, these ideas are judged mostly at the start of training, so it is unclear whether their benefit lasts when the parameters move away from their starting values and the plateau comes back. This is the second thing we cover: we do not stop at the first step but follow the whole training run, and we compare near-identity, narrow Gaussian and random starts under exactly the same conditions.

The last group asks whether we can predict a plateau before training begins. Larocca et al. (2022) answered with a tool from control theory, the dynamical Lie algebra, which is the set of all operations that the gates of a circuit can create together. If this set is huge, the circuit can reach almost anything and the gradients vanish, but if it stays small, the circuit stays trainable. Later, Ragone et al. (2024) and Fontana et al. (2024) turned this idea into exact formulas for the gradient variance, and showed that earlier results about expressibility, entanglement and the choice of observable fit into one theory. However, these formulas are hard to use in practice, because the algebra is costly to compute for large circuits and the results describe very deep circuits rather than a small model trained on real data. Two more papers add a note of caution. Anschuetz and Kiani (2022) show that even circuits without plateaus can get stuck in many poor local minima, and Cerezo et al. (2023) discuss that circuits which are provably free of plateaus are often easy to simulate on a classical computer. For a wider picture of the whole area, we refer to the review by Larocca et al. (2024). Against this background, the third thing we do is to compute the size of the Lie algebra for every circuit we test, and then check whether it predicts the gradients that we actually measure during training.

Taken together, the earlier work tells one story, but it tells it in pieces. Theory explains why plateaus appear, other papers show what makes them better or worse, and a few tools try to predict them, yet each piece was studied alone, mostly by proof, and often only at the start of training. In this paper we put the pieces together. We train quantum neural networks of different sizes, depths and structures, with local and global costs, with different starting points, with and without noise, and we record the gradient variance and the loss at every step of training. In this way we cover what the earlier studies did not: all these factors in one experiment, the full training run instead of the first step, and a direct test of the Lie algebra prediction on real training. The outcome we aim for is a clear, measured picture of which design choices keep gradients alive, how far real circuits are from the worst-case theory, and how much of the abstract algebra holds up in practice, so that anyone who builds a quantum neural network gets a practical guide.

## 2  Methodology
Our goal is to find out what makes a quantum neural network hard to train, so we build one controlled experiment instead of several small ones. The idea is simple: we take a family of circuits, change one thing at a time, and watch how the gradient behaves. We choose the things we change from the earlier work, so that each choice answers a question that a previous paper left open. Table 1 shows the five factors we vary and the paper that each one comes from.

| Factor | What we change | Earlier work behind it |
| :--- | :--- | :--- |
| Size and depth | 4 to 16 qubits, 1 to 32 layers | McClean et al. (2018) |
| Cost function | global or local | Cerezo et al. (2021) |
| Starting point | random, near-identity, narrow Gaussian | Grant et al. (2019); Zhang et al. (2022) |
| Noise | none, or three noise models at several strengths | Wang et al. (2021) |
| Circuit structure | four circuit families with different Lie algebra size | Larocca et al. (2022); Ragone et al. (2024) |

We start with the circuits themselves. Every circuit is a stack of layers, and each layer rotates the qubits and then entangles them. We test four families. The first two, the hardware-efficient circuit and a circuit with random Pauli rotations, are expressive, which means they can reach almost any state, so theory says they should be hard to train. The other two, a problem-inspired circuit built from the transverse-field Ising model and a circuit restricted by a symmetry, can reach only a small part of the space, so theory says they should stay trainable. We choose them in this way because it lets us put the Lie algebra prediction to a direct test. We simulate 4, 6, 8, 10, 12, 14 and 16 qubits without noise, and 4, 6, 8 and 10 qubits with noise, and we try depths of 1, 2, 4, 8, 16 and 32 layers, which covers both shallow and deep circuits.

Next, the circuits need something to learn, and we use two tasks so that our answer does not depend on a single problem. In the first task, the circuit has to learn to return the all-zero starting state. This task is simple enough to analyze, and it lets us define a global cost and a local cost that share the same goal. The global cost asks whether all qubits are in the right state together, while the local cost asks the same question for each qubit alone and averages the answers:
$$C_G(\theta) = 1 - |\langle 0^{\otimes n} | U(\theta) | 0^{\otimes n}\rangle|^2$$
$$C_L(\theta) = \frac{1}{n}\sum_{j=1}^n P_j(1)$$

In both formulas, $U(\theta)$ is the circuit with parameters $\theta$ and $n$ is the number of qubits. In the second task, the circuit classifies two kinds of handwritten digits from the MNIST data set. Because a circuit cannot read a full image, we first shrink each image to $n$ numbers with principal component analysis, and then feed these numbers into the circuit as rotation angles. We read the answer with either a global or a local measurement and train with a cross-entropy loss, so the cost comparison is the same as in the first task, but now on real data.

To see the effect of noise, we run each circuit in two ways. First, we simulate it without any noise, which gives the ideal gradients that theory talks about. Then we simulate it again with noise: a depolarizing noise and an amplitude damping noise at error rates of 0.1%, 0.5% and 1% per gate, and a third model whose error rates are taken from published data of superconducting quantum devices. Because noisy simulation needs much more memory, we limit it to 10 qubits.

Our main measurement is the gradient variance at the start of training. For each setup we draw 400 random sets of parameters, compute the gradient of the cost with respect to one fixed parameter by the parameter-shift rule, and take the variance of these 400 values. As a check, we repeat this for a randomly chosen parameter. If the barren plateau theory holds, the variance should shrink as $2^{-n}$, so we plot the logarithm of the variance against the number of qubits and read $\alpha$ from the slope of the best-fit line, together with a 95% bootstrap confidence interval. We compare this $\alpha$ with the value we get from deep random circuits (depth at least four times the number of qubits), which stand in for the random case of McClean et al. (2018), and in this way we see how far each design is from the worst case.

![](vintage_figures/fig1_barren_plateau_vintage.png)

However, the variance at the start tells only half of the story, so we also train every circuit. We use the Adam optimizer with a learning rate of 0.01 for 500 epochs, with full-batch gradients in the first task and mini-batches of 32 in the second, and we repeat each run with 30 random seeds. At every epoch we record the loss and the size of the gradient. We say that a run has entered a plateau when the rolling average of the gradient size stays below 0.001 for more than 20 epochs in a row, and we record how many epochs the run needs to bring the loss below 0.1. With these records we can compare the three starting points over the whole training run, and we can see whether the near-identity start only delays the plateau or really avoids it. As a sensitivity check, we repeat the key runs with plain gradient descent.

For the noisy runs we add one more measurement. For each noise strength we look for the depth at which the average gradient becomes smaller than what 1,000 measurement shots can resolve, and we call it the critical depth. Then we fit an exponential decay of the gradient with depth and compare the fitted decay rate with the noise strength, which tests the prediction of Wang et al. (2021) in a direct way.

The last step connects our measurements to the Lie algebra theory. For circuits with up to 8 qubits we compute the algebra exactly: we take the generators of the gates, form their commutators $[g_1, g_2] = g_1 g_2 - g_2 g_1$, and stop when no new independent element appears, and the number of independent elements is the size of the algebra. For larger circuits we use known results for the structured families and the largest possible size for the expressive ones. Finally, we measure how well the size of the algebra predicts the gradient variance, using the Spearman rank correlation between their logarithms.

To judge whether differences are real, we report effect sizes with 95% bootstrap confidence intervals. We compare local with global cost, and the starting points with each other, using the Mann–Whitney U test, because gradient values have heavy tails and are not normally distributed, and we correct for multiple comparisons with the Holm–Bonferroni method. To see how all five factors work together, we fit a linear regression of the log variance on size, depth, cost, starting point and noise, including their interactions. We write the circuits in PennyLane with JAX for gradients, use Optax for the noisy simulations, and save all random seeds, library versions and noise settings in one configuration file, so that every figure can be rebuilt from our public code.

Our design has limits, and we state them openly. All experiments run on one laptop with an Intel Core Ultra 7 155H processor and an NVIDIA RTX 3050 graphics card with 6 GB of memory, so classical simulation keeps us at 16 qubits without noise and 10 with noise, which means that we learn about very large systems only through extrapolation. Our noise models are simpler than real devices, because they leave out effects such as crosstalk, so the critical depths we find are a guide and not exact hardware numbers. Two tasks cannot cover every use of quantum neural networks, and the exact Lie algebra is available only for small circuits. Even so, this design does what the earlier studies did not: it changes all five factors in the same pipeline, measures the same quantities everywhere, and follows training from the first step to the last.

## 3  Empirical Results: Task 1 (Ground-State Learning)
Following the experimental protocol outlined in Section 2, we execute Task 1 across all five experimental factors: 30-seed optimization dynamics on $n=4$ qubits (plus 15-seed plain SGD sensitivity), noiseless scaling across $n \in \{4,6,8,10,12,14,16\}$ qubits and $L \in \{1..32\}$ layers, exact Dynamical Lie Algebra (DLA) verification across all four circuit families, and noisy density-matrix simulations on $n \in \{4,6,8,10\}$ qubits.

### 3.1  30-Seed Optimization & The Anschuetz & Kiani Local Minimum Trap
Table 2 summarizes the 30-seed empirical benchmark on a 4-qubit Hardware-Efficient Ansatz ($L=2$, Adam $\eta=0.01$, 500 epochs) under exact state-vector simulation and realistic finite-shot sampling ($N_{shots} = 1000$).

| Configuration | Cost Function | Init Strategy | Shots | Ep 1 Grad Norm | Conv. Rate ($C<0.1$) | Conv. Epoch | Plateau Ep. | Final Loss ($t=500$) | Trainability Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G-Rand-Exact** | Global | Random | Analytic | $0.1420 \pm 0.0823$ | **100.0%** (30/30) | $139.9 \pm 35.1$ | $316.0$ | $0.0000$ | Full Convergence |
| **G-Id-Exact** | Global | Near-Identity | Analytic | $0.0136 \pm 0.0034$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $87.1$ | $0.0000$ | Fast Convergence |
| **G-Gauss-Exact** | Global | Narrow Gauss | Analytic | $0.1337 \pm 0.0334$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $127.0$ | $0.0000$ | Fast Convergence |
| **L-Rand-Exact** | Local | Random | Analytic | $0.1583 \pm 0.0529$ | **70.0%** (21/30) | $201.5 \pm 92.0$ | $318.5$ | **$0.0708$** | **9/30 Trapped ($0.25$)** |
| **L-Id-Exact** | Local | Near-Identity | Analytic | $0.0096 \pm 0.0026$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $77.4$ | $0.0002$ | Fast Convergence |
| **L-Gauss-Exact** | Local | Narrow Gauss | Analytic | $0.0939 \pm 0.0253$ | **100.0%** (30/30) | **$1.0 \pm 0.0$** | $125.9$ | $0.0001$ | Fast Convergence |
| **G-Rand-Shots** | Global | Random | 1000 | $0.1445 \pm 0.0819$ | **100.0%** (30/30) | $137.2 \pm 34.6$ | None (Floor) | $0.0002$ | Noise-Limited |
| **L-Rand-Shots** | Local | Random | 1000 | $0.1587 \pm 0.0525$ | **63.3%** (19/30) | $191.1 \pm 82.8$ | None (Floor) | **$0.0826$** | **11/30 Trapped & Noisy** |

Table 2. Quantitative 30-seed empirical benchmark for Task 1 ground-state learning across 8 configurations under 500 epochs of Adam optimization.

![](vintage_figures/fig2_loss_trajectories_vintage.png)

While local cost observables prevent vanishing gradient variance in shallow circuits (Cerezo et al., 2021), our 30-seed runs uncover the practical trade-off predicted by Anschuetz and Kiani (2022). Whereas `G-Rand-Exact` converged in $100\%$ of trials ($139.9 \pm 35.1$ epochs), `L-Rand-Exact` **failed to converge in 30% of runs** ($9/30$), becoming permanently trapped at the spurious local attractor:
$$C_L(\theta) = \frac{1}{4} \sum_{j=1}^4 P(q_j = 1) = 0.2500$$
where three qubits align with $|0\rangle$ and one remains locked in $|1\rangle$. Under $N_{shots}=1000$, trapping increases to **36.7%** ($11/30$). In our 15-seed plain SGD sensitivity check ($\eta=0.05$), Global Random converged in **$86.7\%$ ($13/15$)** of runs, whereas Local Random converged in only **$13.3\%$ ($2/15$)** with mean final loss $0.2173 \pm 0.0979$.

![](vintage_figures/fig3_hatched_bars_vintage.png)

### 3.2  Mitigation Efficacy & Classical Geometry Baseline
Structured initializations (Grant et al., 2019; Zhang et al., 2022) completely eliminate both barren plateaus and local traps on Task 1, achieving **100% convergence at Epoch $1.0 \pm 0.0$** with no late-epoch scrambling. Mann–Whitney U tests with Holm–Bonferroni correction ($n=8, L=4$, 400 samples) confirm highly significant separation over Haar-Random starts ($p_{\text{Holm}} = 2.87 \times 10^{-23}$ for Near-Identity; $p_{\text{Holm}} = 1.57 \times 10^{-109}$ for Narrow Gaussian).

By contrast, an identical 16-parameter classical MLP across 30 seeds converged in **$8.8 \pm 8.7$ epochs** with $100\%$ reliability and initial gradient norm $0.6734 \pm 0.2963$—roughly **16× fewer epochs** than QNN Global Random—isolating barren plateaus as a Hilbert-space geometric phenomenon.

![](vintage_figures/fig4_classical_vs_quantum_vintage.png)

### 3.3  Qubit Scaling ($n=4..16$) & Dynamical Lie Algebra (DLA) Verification
Computing exact commutator closures up to $n=8$ confirms the exponential/polynomial divide: `hea` and `random_pauli` saturate $\mathfrak{su}(2^n)$ ($\dim(\mathfrak{g}) = 4^n-1$: $15, 63, 255$ for $n=2,3,4$), whereas `tfim` scales quadratically as $n(2n-1)$ ($6, 15, 28, 45, 66, 120$ for $n=2..8$) and $S_n$-Equivariant `symmetry` scales cubically ($9, 19, 33, 54, 81, 161$).

| Circuit Family | Cost | Exact $\dim(\mathfrak{g})$ ($n=4, 8$) | Shallow $\alpha$ ($L=2$) | Deep $\alpha$ ($L=4n$) | $R^2$ (Deep) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hardware-Efficient (`hea`)** | Global ($C_G$) | $255,\; 65{,}535$ | $1.690$ | **$1.993$** $[1.96, 2.04]$ | $0.9998$ |
| **Hardware-Efficient (`hea`)** | Local ($C_L$) | $255,\; 65{,}535$ | **$0.397$** | $1.157$ $[1.13, 1.19]$ | $0.9970$ |
| **Random Pauli (`random_pauli`)** | Global ($C_G$) | $255,\; 65{,}535$ | $1.737$ | **$2.003$** $[1.97, 2.05]$ | $0.9999$ |
| **Random Pauli (`random_pauli`)** | Local ($C_L$) | $255,\; 65{,}535$ | **$0.384$** | $1.151$ $[1.13, 1.18]$ | $0.9982$ |
| **TFIM (`tfim`)** | Global ($C_G$) | $28,\; 120$ | $1.831$ | $1.880$ $[1.82, 1.98]$ | $0.9996$ |
| **TFIM (`tfim`)** | Local ($C_L$) | $28,\; 120$ | **$0.333$** | **$0.409$** $[0.38, 0.44]$ | $0.9100$ |
| **$S_n$-Equivariant (`symmetry`)** | Global ($C_G$) | $33,\; 161$ | **$0.058$** | **$0.112$** $[0.08, 0.15]$ | $0.9329$ |
| **$S_n$-Equivariant (`symmetry`)** | Local ($C_L$) | $33,\; 161$ | **$-0.005$** | **$0.025$** $[-0.00, 0.06]$ | $0.6013$ |

Table 3. Dynamical Lie Algebra dimensions and empirical variance decay exponents $\alpha$ ($\mathrm{Var} \propto 2^{-\alpha n}$, $n=4..16$) with 95% bootstrap CIs.

In expressive families, global variance decays as $\alpha \approx 2.00$ ($R^2 = 0.9998$), collapsing to $1.08 \times 10^{-10}$ at $n=16$. Meanwhile, `tfim` Local stays trainable at $5.23 \times 10^{-5}$ ($n=16, L=32$) and $S_n$-Symmetry remains completely plateau-free at $4.28 \times 10^{-2}$ ($\alpha = 0.025$). Across all four families, $\log_{10}\dim(\mathfrak{g})$ strongly anti-correlates with $\log_{10}\mathrm{Var}[\partial_\theta C_L]$ (**Spearman $\rho = -0.7919, p = 5.16 \times 10^{-7}$**), directly validating Lie-algebraic barren plateau theory (Larocca et al., 2022; Ragone et al., 2024).

![](vintage_figures/fig5_dla_vs_variance_vintage.png)

### 3.4  Hardware Realism: Finite Shot Noise & Critical Depth Under Device Noise
Under finite sampling ($N_{shots} = 1000$), parameter-shift gradient estimates incur a fundamental physical standard error floor:
$$\sigma_{\hat{g}} = \frac{\sigma_{shot}}{\sqrt{2}} = \frac{1}{\sqrt{2 N_{shots}}} \approx 0.0224$$
Evaluating noisy density matrices ($n \in \{4,6,8,10\}$, $L \in \{1..32\}$) reveals exponential gradient decay $\mathrm{Var}(L) \propto e^{-\beta L}$ (Wang et al., 2021). Under Depolarizing noise ($1.0\%$), Local Cost decay accelerates from $\beta = 0.3506$ ($n=4, L_{\mathrm{crit}}=32$) to $\beta = 0.7043$ ($n=8, L_{\mathrm{crit}}=4$) and $\beta = 1.4018$ ($n=10, L_{\mathrm{crit}}=4$). Amplitude Damping ($1.0\%$) produces roughly half the decay rate ($\beta = 0.3891, L_{\mathrm{crit}}=16$ at $n=8$). Under our Superconducting Hardware noise model, Local Cost gradients cross below the 1000-shot noise floor at $L_{\mathrm{crit}} = 32$ ($n=6$), $16$ ($n=8$), and $4$ ($n=10$), while Global Cost gradients drop below $\sigma_{\hat{g}}$ immediately at $L_{\mathrm{crit}} = 1$ for $n \ge 8$.

Multi-factor OLS regression of $\log_{10}\mathrm{Var}$ across all noiseless and noisy runs ($R^2 = 0.6233$) confirms negative slopes for qubit count ($-0.712$), depth ($-0.062$), and noise percentage ($-1.275$), offset by positive interactions for local observables ($+0.332$) and structured DLA ($+0.372$).

![](vintage_figures/fig6_noisy_critical_depth_vintage.png)

## References
Anschuetz, E. R., & Kiani, B. T. (2022). Quantum variational algorithms are littered with traps. Nature Communications, 13, 7760.

Cerezo, M., Arrasmith, A., Babbush, R., Benjamin, S. C., Endo, S., Fujii, K., McClean, J. R., Mitarai, K., Yuan, X., Cincio, L., & Coles, P. J. (2021). Variational quantum algorithms. Nature Reviews Physics, 3, 625–644.

Cerezo, M., Sone, A., Volkoff, T., Cincio, L., & Coles, P. J. (2021). Cost function dependent barren plateaus in shallow parametrized quantum circuits. Nature Communications, 12, 1791.

Fontana, E., Herman, D., Chakrabarti, S., Niroula, P., Shou, C., & Mezzacapo, A. (2024). Characterizing barren plateaus in quantum ansatzes with the adjoint representation. Nature Communications, 15, 7171.

Grant, E., Wiersema, R., & Carrasquilla, J. (2019). An initialization strategy for addressing barren plateaus in parametrized quantum circuits. Quantum, 3, 214.

Holmes, Z., Sharma, K., Cerezo, M., & Coles, P. J. (2022). Connecting ansatz expressibility to gradient variances and barren plateaus. PRX Quantum, 3, 010313.

Larocca, M., Czarnik, P., Sharma, K., Muraleedharan, G., Coles, P. J., & Cerezo, M. (2022). Diagnosing barren plateaus with tools from quantum optimal control. Quantum, 6, 824.

Larocca, M., Thanasilp, S., Wang, S., Sharma, K., Biamonte, J., Coles, P. J., Lukin, M. D., & Cerezo, M. (2024). A review of barren plateaus in variational quantum computing. arXiv:2405.00781.

McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018). Barren plateaus in quantum neural network training landscapes. Nature Communications, 9, 4812.

Mitarai, K., Negoro, M., Kitagawa, M., & Fujii, K. (2018). Quantum circuit learning. Physical Review A, 98, 032309.

Ortiz Marrero, C., Kieferová, M., & Wiebe, N. (2021). Entanglement-induced barren plateaus. PRX Quantum, 2, 040316.

Pesah, A., Cerezo, M., Wang, S., Volkoff, T., Sornborger, A. T., & Coles, P. J. (2021). Absence of barren plateaus in quantum convolutional neural networks. Physical Review X, 11, 041011.

Ragone, M., Bakalov, B. N., Sauvage, F., Kemper, A. F., Ortiz Marrero, C., Larocca, M., & Cerezo, M. (2024). A Lie algebraic theory of barren plateaus for deep parameterized quantum circuits. Nature Communications, 15, 878.

Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019). Evaluating analytic gradients on quantum hardware. Physical Review A, 99, 032331.

Skolik, A., McClean, J. R., Mohseni, M., van der Smagt, P., & Leib, M. (2021). Layerwise learning for quantum neural networks. Quantum Machine Intelligence, 3, 5.

Wang, S., Fontana, E., Cerezo, M., Sharma, K., Sone, A., Cincio, L., & Coles, P. J. (2021). Noise-induced barren plateaus in variational quantum algorithms. Nature Communications, 12, 7961.

Zhang, K., Hsieh, M.-H., Liu, L., & Tao, D. (2022). Escaping from the barren plateau via Gaussian initialization in deep variational quantum algorithms. Advances in Neural Information Processing Systems, 35.
