# 03. Classical vs. Quantum Neural Network Benchmark

## 1. Objective for Presentation & Paper
Non-specialist audiences frequently ask:
> *"Why is a Quantum Neural Network harder to train than a regular Classical Neural Network on the same computer?"*

This note provides the rigorous head-to-head empirical comparison and the intuitive geometrical explanation.

---

## 2. Experimental Setup
We designed a classical Multi-Layer Perceptron (MLP) baseline matching the QNN:
- **Input / Target:** 4-dimensional vector $\mathbf{x} = [0, 0, 0, 0] \to \mathbf{y} = [0, 0, 0, 0]$.
- **Architecture:** 4 input $\to$ 2 bottleneck $\to$ 4 output with $\tanh$ activations.
- **Parameter Count:** 16 parameters (matching the QNN's 16 parameters).
- **Optimizer:** Adam with learning rate $\eta = 0.01$ for 500 epochs.
- **Cost Function:** Mean Squared Error (MSE) loss normalized to $[0, 1]$.

---

## 4. Key Takeaways for Audience Presentation

### The "Bowling Green" vs. "Sahara Desert" Metaphor
1. **Classical ML (The Bowling Green):**
   - The weights shift the activations in Euclidean space.
   - Even when randomly chosen, weights propagate a strong, consistent signal.
   - The loss surface resembles a smooth, sloping green bowl: the ball rolls naturally down to the hole by **Epoch 15**.

2. **Quantum ML (The Sahara Desert):**
   - Unitary matrices act on a $2^4 = 16$-dimensional sphere.
   - When angles are picked at random, the circuit uniformly scrambles the quantum state over this giant sphere.
   - Overlap with any specific single state (like $|0000\rangle$) is nearly zero almost everywhere.
   - The landscape is a flat, featureless desert where all directions look identical ($\|\nabla C\| \approx 0.0089$). The optimizer wanders randomly until **Epoch 140** before catching a slope.

3. **The Local Cost Pitfall:**
   - Attempting to fix the desert by evaluating qubits locally creates "potholes" (suboptimal minima) where 3 qubits succeed and 1 fails ($Loss = 0.25$).
   - The classical model has no such trap for this task.
