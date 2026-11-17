# 04. Task 2 Roadmap: MNIST Digit Classification

## 1. Context and Objective
In Task 1, the quantum circuit learned a static, synthetic target state $|0^{\otimes n}\rangle$.
- In Task 1, Near-Identity initialization ($\theta \approx 0$) had a structural advantage because $U(0) = \mathbb{I}$ matches the target state.
- **Task 2** introduces real-world data: binary classification of handwritten digits (e.g. 0 vs 1, or 3 vs 8) from the MNIST dataset.
- In Task 2, input data must be encoded into quantum states via an encoding circuit $S(\mathbf{x})$. The target unitary $U(\theta^*)$ is non-trivial and far from identity.
- This provides the ultimate test: **Can Narrow Gaussian initialization and structured ansatzes mitigate barren plateaus when the solution is NOT the identity?**

---

## 2. Technical Pipeline for Task 2

```mermaid
flowchart TD
    A["MNIST Images (28x28 = 784 pixels)"] --> B["Binary Filter (e.g. Digits 0 & 1)"]
    B --> C["PCA Feature Reduction (784 -> n dimensions)"]
    C --> D["Angle Encoding S(x) on n Qubits"]
    D --> E["Variational Ansatz U(θ) [1 to 32 Layers]"]
    E --> F1["Global Measurement (Parity / Projector)"]
    E --> F2["Local Measurement (Z_0 Expectation)"]
    F1 --> G["Binary Cross-Entropy Loss"]
    F2 --> G
    G --> H["Mini-Batch Adam (batch_size=32, lr=0.01)"]
    H -->|Parameter-Shift Gradients| E
```

---

## 3. Key Research Questions for Task 2

1. **Expressibility vs. Trainability (Holmes et al., 2022):**
   - Does higher expressibility improve classification accuracy, or does it trigger barren plateaus earlier?
2. **Noise-Induced Barren Plateaus (Wang et al., 2021):**
   - How do depolarizing noise and amplitude damping scale with circuit depth?
   - What is the **critical depth** where the gradient signal decays below the shot noise floor ($N_{shots}=1000$)?
3. **Mini-batching vs. Full-batching:**
   - In Task 1 we used full-batch exact states. In Task 2, mini-batches of 32 introduce classical sampling noise on top of quantum measurement shot noise.
4. **Dynamical Lie Algebra (DLA) Validation:**
   - Compute the Lie algebra dimension $\dim(\mathfrak{g})$ for each circuit family (Hardware-Efficient, Random Pauli, TFIM, Symmetry-restricted) and evaluate whether $\log(\dim(\mathfrak{g}))$ predicts empirical gradient variance on real MNIST classification.
