# ANN, Loss Functions & Optimizers — Cheat Sheet

## 1. ANN (Artificial Neural Network)

**Definition:** An ANN is a machine learning model inspired by biological neurons that learns patterns from data.

### Main Layers

1. Input Layer – Receives input features.
2. Hidden Layer – Processes information and learns patterns.
3. Output Layer – Produces predictions.

### Important Terms

| Term | Meaning |
|---|---|
| Neuron | Basic processing unit |
| Weights | Control the importance of inputs |
| Bias | Helps adjust the neuron's output |
| Activation Function | Adds non-linearity |
| Forward Propagation | Passes input through the network to generate predictions |

**Key Point:** ANN learns by adjusting weights and biases during training.

---

## 2. Loss Function

**Definition:** A loss function measures the difference between a model's prediction and the actual answer.

**Objective:** Minimize the loss.

### Common Loss Functions

| Loss Function | Use |
|---|---|
| MSE | Regression |
| Binary Cross-Entropy | Binary Classification |
| Categorical Cross-Entropy | Multi-class Classification |

**Remember:**
- High Loss = Large prediction error.
- Low Loss = Small prediction error.

---

## 3. Optimizers

**Definition:** An optimizer updates model weights using gradients to reduce the loss.

### Common Optimizers

| Optimizer | Meaning |
|---|---|
| SGD | Updates weights using gradients |
| Momentum | Uses previous update direction |
| Adam | Adaptive learning rates for parameters |

### Gradient Descent

An optimization algorithm that adjusts model parameters in the direction that reduces loss.

### Backpropagation

Calculates gradients of the loss with respect to model parameters using the chain rule.

**Remember:**
- Backpropagation calculates gradients.
- Optimizer uses gradients to update weights.

---

## 4. How Everything Works Together

```text
Input Data
    |
    v
ANN
    |
    v
Prediction
    |
    v
Loss Function
    |
    v
Calculate Error
    |
    v
Backpropagation
    |
    v
Calculate Gradients
    |
    v
Optimizer
    |
    v
Update Weights
    |
    v
Repeat Training
```

---

## 5. Connection with Word2Vec

Word2Vec uses a neural network to learn word embeddings.

In CBOW:

1. Context words are provided as input.
2. Their embeddings are combined.
3. The model predicts the target word.
4. Loss measures prediction error.
5. Backpropagation calculates gradients.
6. The optimizer updates weights, including embedding weights.

**Result:** The model learns useful numerical representations of words.

---

## 6. Important Differences

| Concept | Main Responsibility |
|---|---|
| ANN | Learns patterns and makes predictions |
| Loss Function | Measures prediction error |
| Backpropagation | Calculates gradients |
| Optimizer | Updates model parameters |
| Gradient Descent | Optimization algorithm |

---

## 7. One-Line Revision

- ANN → Learns patterns.
- Neuron → Basic processing unit.
- Weights → Importance of inputs.
- Bias → Adjusts neuron output.
- Forward Propagation → Generates prediction.
- Loss Function → Measures error.
- Backpropagation → Calculates gradients.
- Optimizer → Updates weights.
- Gradient Descent → Minimizes loss.