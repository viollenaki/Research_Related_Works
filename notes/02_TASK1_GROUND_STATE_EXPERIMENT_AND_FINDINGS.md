# 02. Task 1: Ground State Learning Experiment & Findings

## 1. Experimental Protocol
- **Target State:** Ground state $|0^{\otimes n}\rangle$ ($n=4$ qubits).
- **Ansatz:** Hardware-Efficient Ansatz with 2 layers of single-qubit rotations followed by cyclic CNOT entanglers:
  - 2-angle ($R_Y, R_Z$) or 3-angle ($R_Y, R_Z, R_Y$ / `qml.Rot`).
- **Optimizer:** Adam with strictly fixed learning rate $\eta = 0.01$.
- **Training Horizon:** Exactly 500 epochs per trial.
- **Batching:** Full-batch analytical state / 1000-shot expectation values.
- **Seeds:** 30 to 50 distinct random seeds (recorded: e.g. 70430, 42, etc.).

---

## 2. Quantitative Empirical Results (Benchmark Table)

| Configuration | Cost Function | Init Strategy | Shots | Ep 1 Loss | Ep 1 Grad Norm | Conv Ep ($C<0.1$) | Plateau Ep ($\bar{g}<10^{-3}$) | Final Loss ($t=500$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **G-Rand-Exact** | Global | Random | Analytic | 0.9915 | 0.00892 | **Epoch 140** | Epoch 265 | **0.000000** |
| **G-Id-Exact** | Global | Near-Identity | Analytic | 0.0001 | 0.01499 | **Epoch 1** | Epoch 73 | **0.000000** |
| **G-Gauss-Exact** | Global | Narrow Gauss | Analytic | 0.0117 | 0.14405 | **Epoch 1** | Epoch 118 | **0.000000** |
| **L-Rand-Exact** | Local | Random | Analytic | 0.4779 | 0.11702 | **Failed** | **Epoch 364** | **0.249999** (Trapped) |
| **L-Id-Exact** | Local | Near-Identity | Analytic | 0.0001 | 0.01013 | **Epoch 1** | Epoch 67 | **0.000000** |
| **L-Gauss-Exact** | Local | Narrow Gauss | Analytic | 0.0088 | 0.09564 | **Epoch 1** | Epoch 111 | **0.000000** |
| **G-Rand-Shots** | Global | Random | 1000 | 0.9810 | 0.09181 | Delayed | At min | Fluctuating (~0.02) |
| **L-Rand-Shots** | Local | Random | 1000 | 0.5040 | 0.17652 | **Failed** | Trapped | Fluctuating (~0.25) |

---

## 3. Major Scientific Discoveries

### Discovery A: The Anschuetz & Kiani Local Minimum Trap
In theoretical literature (Cerezo et al., 2021), Local Cost functions are praised for eliminating barren plateaus in shallow circuits.
**Our empirical finding reveals the real-world consequence:**
- While the initial gradient for Local Random was 13x larger than Global Random (0.1170 vs 0.0089), training **failed to converge**.
- The model settled at a loss of **exactly $0.2500$** ($C_L = 1/4$).
- **Physical Reason:** The local cost $C_L = \frac{1}{4}\sum_{j=1}^4 P(q_j = 1)$ is minimized if individual qubits reach $|0\rangle$. If 3 qubits reach $|0\rangle$ while 1 qubit is trapped in $|1\rangle$ (e.g. state $|0001\rangle$), $C_L = 0.25$.
- In a shallow 2-layer circuit, flipping that remaining qubit requires traversing an entangled energy barrier. The gradient decayed to $1.2 \times 10^{-4}$, trapping the model permanently (Anschuetz & Kiani, 2022).
- **Conclusion:** *Local cost functions avoid barren plateaus by introducing local minima traps.*

### Discovery B: Distinguishing Plateau Types
The standard operational definition of a barren plateau is a rolling gradient norm $\bar{g}_{20} < 0.001$.
However, when a model converges to the true global minimum ($C = 0.0000$), the gradient also vanishes because $\nabla C(\theta^*) = 0$.
**Our Taxonomy:**
1. **Convergence Plateau (Beneficial):** $\bar{g} < 0.001$ while $C < 0.01$ (Global minimum reached).
2. **Barren Plateau / Optimization Trap (Pathological):** $\bar{g} < 0.001$ while $C \ge 0.1$ (Stuck in desert or local pothole).

### Discovery C: The Finite Shots Accuracy Paradox
- Enforcing `shots=1000` dramatically increases computational workload ($2 \times 24 = 48$ circuit runs of 1000 shots per epoch).
- **Does it increase model accuracy?** No. Physical measurement noise sets a fundamental resolution limit $\sigma \approx 1/\sqrt{1000} \approx 0.0316$. Near the minimum, loss and gradients jitter within this noise envelope.
- **Does it increase research quality?** Yes. It eliminates simulator artifacts and exposes the SNR boundary where barren plateaus meet physical hardware noise.
