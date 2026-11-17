# 01. Theoretical Foundations & Mathematical Formulations

## 1. The Barren Plateau Phenomenon
In parameterized quantum circuits (PQCs), parameters $\theta \in \mathbb{R}^M$ control rotation gates:
$$U(\theta) = \prod_{l=1}^L U_l(\theta_l) W_l$$
where $U_l(\theta_l) = e^{-i \theta_l H_l / 2}$ and $W_l$ are fixed entangling unitaries (e.g., CNOTs).

McClean et al. (2018) proved that when the ensemble of unitaries $\{U(\theta)\}$ forms a unitary 2-design (which occurs under random parameter initialization for sufficiently deep circuits), the cost function gradient exhibits concentration of measure:
$$\mathbb{E}_\theta \left[ \frac{\partial C}{\partial \theta_k} \right] = 0$$
$$\text{Var}_\theta \left[ \frac{\partial C}{\partial \theta_k} \right] \in \mathcal{O}\left( \frac{1}{2^n} \right)$$
As the number of qubits $n$ increases, the variance vanishes exponentially. This means the optimization landscape is almost entirely flat—a **Barren Plateau**.

---

## 2. Global vs. Local Cost Functions (Cerezo et al., 2021)

### Global Cost Function ($C_G$)
Measures the projection onto the full target state $|0^{\otimes n}\rangle$:
$$C_G(\theta) = 1 - |\langle 0^{\otimes n} | U(\theta) | 0^{\otimes n}\rangle|^2 = 1 - \langle \psi(\theta) | (|0\rangle\langle 0|)^{\otimes n} | \psi(\theta)\rangle$$
- **Observable:** Global rank-1 projector $O_G = (|0\rangle\langle 0|)^{\otimes n}$.
- **Scaling:** Leads to barren plateaus **even in shallow circuits** ($\mathcal{O}(\log n)$ depth) because the overlap with a random state in $2^n$-dimensional Hilbert space is exponentially small:
  $$\text{Var}_\theta [\partial_k C_G] \in \mathcal{O}\left( 2^{-n} \right)$$

### Local Cost Function ($C_L$)
Measures the marginal projection of each individual qubit onto state $|0\rangle$, then averages them:
$$C_L(\theta) = 1 - \frac{1}{n} \sum_{j=1}^n \langle \psi(\theta) | (|0\rangle\langle 0|_j \otimes I_{\bar{j}}) | \psi(\theta)\rangle$$
Using the relation $|0\rangle\langle 0|_j = \frac{I_j + Z_j}{2}$:
$$C_L(\theta) = \frac{1}{2} - \frac{1}{2n}\sum_{j=1}^n \langle Z_j \rangle = \frac{1}{n}\sum_{j=1}^n \frac{1 - \langle Z_j \rangle}{2}$$
- **Observable:** Sum of 1-local operators $O_L = \frac{1}{n}\sum_j (|0\rangle\langle 0|_j \otimes I_{\bar{j}})$.
- **Scaling:** For shallow circuits ($L \in \mathcal{O}(\log n)$), Cerezo et al. proved that gradients decay only **polynomially**:
  $$\text{Var}_\theta [\partial_k C_L] \in \mathcal{O}\left( \frac{1}{\text{poly}(n)} \right)$$

---

## 3. Parameter Initialization Strategies

### A. Haar-Random Initialization
$$\theta_k \sim \mathcal{U}[0, 2\pi)$$
Samples unitaries uniformly from the Haar measure over $\mathbb{SU}(2^n)$. Maximizes expressibility at the cost of immediate concentration of measure and barren plateaus.

### B. Near-Identity Initialization (Grant et al., 2019)
$$\theta_k \sim \mathcal{N}(0, \sigma^2), \quad \sigma = 0.01$$
Since $R_Y(0) = R_Z(0) = \mathbb{I}$, setting all angles close to zero means $U(\theta) \approx \mathbb{I}$. The network starts in a perturbative neighborhood of the identity, maintaining non-zero local curvature.

### C. Narrow Gaussian Initialization (Zhang et al., 2022)
$$\theta_k \sim \mathcal{N}(0, \sigma^2), \quad \sigma = 0.1$$
Restricts the initial unitary distribution to a localized volume around the identity without setting it strictly to zero. Avoids sampling from the full Haar measure, allowing gradient descent to navigate the landscape before scrambling occurs.

---

## 4. Parameter-Shift Rule for Physical Gradient Estimation
Because quantum measurements collapse the state, backpropagation via intermediate state copying is physically forbidden by the No-Cloning Theorem. On physical QPUs, gradients are computed via the **Parameter-Shift Rule** (Mitarai et al., 2018; Schuld et al., 2019):
$$\frac{\partial C}{\partial \theta_k} = \frac{C\left(\theta + \frac{\pi}{2} e_k\right) - C\left(\theta - \frac{\pi}{2} e_k\right)}{2}$$
- For $M$ parameters, exactly **$2M$ quantum circuit evaluations** are required per optimization step.

---

## 5. Finite Shot Noise and the Signal-to-Noise Ratio (SNR) Catastrophe
On hardware with $N_{shots}$ measurements per circuit:
$$\hat{\langle O \rangle} \sim \mathcal{N}\left(\langle O \rangle, \frac{\text{Var}[O]}{N_{shots}}\right)$$
The empirical shot noise standard deviation is:
$$\sigma_{shot} \approx \frac{1}{\sqrt{N_{shots}}}$$
For $N_{shots} = 1000$, $\sigma_{shot} \approx 0.0316$.
Since parameter-shift evaluates two circuits:
$$\sigma_{\hat{g}} = \frac{\sqrt{\sigma_+^2 + \sigma_-^2}}{2} \approx \frac{\sigma_{shot}}{\sqrt{2}} \approx 0.0224$$

### The SNR Condition for Trainability:
For a gradient to be physically resolvable on quantum hardware:
$$\text{SNR} = \frac{\|\nabla C\|}{\sigma_{\hat{g}}} \ge 1 \implies \|\nabla C\| \ge \frac{1}{\sqrt{2 N_{shots}}}$$
If a barren plateau pushes the true gradient to $\|\nabla C\| \sim 2^{-n}$, resolving it requires:
$$N_{shots} \sim \mathcal{O}(2^{2n})$$
This exponential shot requirement renders QNN training physically intractable on NISQ devices without mitigation strategies.
