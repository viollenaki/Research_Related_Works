# 03. Classical vs. Quantum Neural Network Benchmark

## 1. Objective for Presentation & Paper
Non-specialist audiences frequently ask:
> *"Why is a Quantum Neural Network harder to train than a regular Classical Neural Network on the same computer?"*

This note provides the rigorous 30-seed empirical comparison and the intuitive geometrical explanation.

---

## 2. Experimental Setup
We designed a classical Multi-Layer Perceptron (MLP) baseline matching the QNN:
- **Input / Target:** 4-dimensional vector $\mathbf{x} = [1, 1, 1, 1] \to \mathbf{y} = [0, 0, 0, 0]$.
- **Architecture:** 4 input $\to$ 2 bottleneck $\to$ 4 output with $\tanh$ activations (16 parameters).
- **Optimizer:** Adam with learning rate $\eta = 0.01$ for 500 epochs across **30 random seeds**.
- **Cost Function:** Mean Squared Error (MSE) loss normalized to $[0, 1]$.

---

## 3. 30-Seed Comparative Benchmark Table

| Property / Metric | Classical Baseline (MLP, 30 seeds) | QNN Global Cost (30 seeds) | QNN Local Cost (30 seeds) | QNN Narrow Gaussian (30 seeds) |
| :--- | :--- | :--- | :--- | :--- |
| **State Space Geometry** | Continuous Euclidean $\mathbb{R}^{16}$ | Complex Hilbert $\mathbb{C}^{16}$ | Complex Hilbert $\mathbb{C}^{16}$ | Complex Hilbert $\mathbb{C}^{16}$ |
| **Initial Parameter Distribution** | Uniform $\mathcal{U}[-1, 1]$ | Haar-uniform $\mathcal{U}[0, 2\pi)$ | Haar-uniform $\mathcal{U}[0, 2\pi)$ | Narrow Gauss $\mathcal{N}(0, 0.1^2)$ |
| **Epoch 1 Gradient Norm** | **$0.6734 \pm 0.2963$** | $0.1420 \pm 0.0823$ (4 qubits) | $0.1583 \pm 0.0529$ | $0.1337 \pm 0.0334$ |
| **Convergence Rate ($<0.1$)** | **100.0%** (30/30) | **100.0%** (30/30) | **70.0%** (21/30; 9 trapped) | **100.0%** (30/30) |
| **Mean Convergence Epoch** | **$8.8 \pm 8.7$** (Seed 42: Ep 15) | **$139.9 \pm 35.1$** (~16x slower) | $201.5 \pm 92.0$ (if converged) | **$1.0 \pm 0.0$** |
| **Final Loss ($t=500$)** | $0.0000$ | $0.0000$ | **$0.0708 \pm 0.1101$** (Trap $0.25$) | $0.0000$ |
| **Scaling at $n=16$ ($L=16$)** | Polynomial $\mathcal{O}(1/d)$ | Exponential $\alpha = 1.9987$ | Transitioning $\alpha = 1.1704$ | Mitigated near $\mathbb{I}$ |

---

## 4. Key Takeaways for Audience Presentation

### The "Bowling Green" vs. "Sahara Desert" Metaphor
1. **Classical ML (The Bowling Green):**
   - Weights shift activations in Euclidean space; random weights still carry a strong, directional gradient ($0.6734 \pm 0.2963$).
   - The loss surface resembles a smooth sloping bowl: the ball reaches the minimum in **$8.8 \pm 8.7$ epochs** with 100% reliability.
2. **Quantum ML (The Sahara Desert):**
   - Unitary matrices act on a $2^n$-dimensional sphere. As $n$ grows from 4 to 16, gradient variance shrinks exponentially as $2^{-2.00 n}$ (down to $1.08 \times 10^{-10}$ at $n=16$).
   - Even at 4 qubits, QNN Global takes **$139.9 \pm 35.1$ epochs** (~16× longer than the classical MLP).
3. **The Local Cost Pitfall:**
   - Switching to a local cost $C_L$ helps shallow variance ($\alpha = 0.397$ at $L=2$), but creates suboptimal local "potholes" ($C_L = 0.25$ where 3 qubits align and 1 stays inverted), trapping **30% of Adam runs** and **86.7% of plain SGD runs**.
