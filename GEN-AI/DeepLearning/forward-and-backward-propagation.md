# Forward Propagation and Backward Propagation

## 1. Introduction

Forward Propagation and Backward Propagation are two fundamental processes used to train Artificial Neural Networks (ANNs).

* **Forward Propagation:** Passes input data through the neural network to generate predictions.
* **Backward Propagation:** Calculates how much each learnable parameter contributed to the prediction error and computes gradients.
* **Optimizer:** Uses these gradients to update the network's weights and biases to reduce the error.

Together, these processes allow a neural network to learn patterns from data.

---

## 2. Basic Neural Network Architecture

An Artificial Neural Network generally contains three types of layers:

1. **Input Layer**
2. **Hidden Layer(s)**
3. **Output Layer**

### Example: Exam Pass Prediction
* **Input features:** Study hours, Attendance, Previous marks
* **Processing:** Hidden layers weigh and combine the inputs.
* **Output:** Final prediction (Pass or Fail).

### Important Components

| Component | Definition |
| :--- | :--- |
| **Neuron** | A computational unit that receives inputs and produces an output. |
| **Weight** | A learnable parameter that determines the influence of an input. |
| **Bias** | A learnable parameter added to the weighted sum. |
| **Activation Function** | Introduces non-linearity into the neural network. |
| **Input Layer** | Receives the input features. |
| **Hidden Layer** | Learns patterns and representations from input data. |
| **Output Layer** | Produces the final prediction. |

---

## 3. Forward Propagation

### Definition
**Forward Propagation** is the process of passing input data through the neural network, layer by layer, to generate a prediction.

```text
Input Layer ──▶ Hidden Layer(s) ──▶ Output Layer
```

### How Forward Propagation Works

#### Step 1: Receive Input
The input layer receives numerical features.

```text
X = [Study Hours, Attendance]
X = [5, 90]
```

#### Step 2: Calculate Weighted Sum
Each neuron multiplies its inputs by their corresponding weights and adds a bias.

```text
z = (w1 × x1) + (w2 × x2) + b
```

* `x1, x2` = Input values
* `w1, w2` = Weights
* `b` = Bias
* `z` = Weighted sum

In vector notation: `z = W × X + b`

#### Step 3: Apply Activation Function
The weighted sum is passed through an activation function: `a = f(z)`

* `z` = Weighted sum
* `f` = Activation function
* `a` = Neuron output (activation)

| Activation | Purpose |
| :--- | :--- |
| **ReLU** | Commonly used in hidden layers. |
| **Sigmoid** | Produces an output between `0` and `1`. |
| **Tanh** | Produces an output between `-1` and `1`. |
| **Softmax** | Converts multiple logits into a probability distribution. |

#### Step 4: Pass Output to the Next Layer
The output of one layer becomes the input to the next layer. This continues until the output layer produces the final prediction.

#### Step 5: Generate Prediction
For binary classification, the output layer may use Sigmoid.
* **Example:** Predicted probability = `0.85` (85% probability of the student passing).

---

## 4. Loss Function

### Definition
A **Loss Function** measures the difference between the model's predicted output and the actual expected output. It quantifies how incorrect the prediction is for a given example or batch.

* **Example:** Actual Output = `1`, Predicted Output = `0.85`. The loss function computes the prediction error.

### Common Loss Functions

| Loss Function | Common Use |
| :--- | :--- |
| **Mean Squared Error (MSE)** | Regression |
| **Mean Absolute Error (MAE)** | Regression |
| **Binary Cross-Entropy** | Binary classification |
| **Categorical Cross-Entropy** | Multi-class classification |

### Binary Cross-Entropy
For a single binary classification example:

```text
L = -[y · log(p) + (1 - y) · log(1 - p)]
```

* `y` = Actual label (`0` or `1`)
* `p` = Predicted probability
* `L` = Loss

> **Important:** The objective of training is to minimize the loss. While lower loss generally indicates better predictions on the evaluated data, training loss alone does not guarantee good performance on unseen data.

---

## 5. Backward Propagation

### Definition
**Backward Propagation (Backpropagation)** is the process of calculating gradients of the loss with respect to the network's learnable parameters. It works backward from the output layer toward earlier layers to determine how each weight and bias should change to reduce the loss.

### Why Do We Need Backpropagation?
Forward Propagation produces predictions, but it cannot tell us how to improve the network. Backpropagation calculates gradients describing how the loss changes when parameters change. These gradients are then passed to an optimizer to update the parameters.

### How Backpropagation Works

1. **Calculate Prediction Error:** Compare the prediction (`0.85`) with the actual output (`1`) using a loss function.
2. **Calculate Gradients:** Compute partial derivatives of the loss with respect to weights (`∂L/∂w`) and biases (`∂L/∂b`). A gradient indicates how the loss changes when a parameter changes slightly.
3. **Apply the Chain Rule:** Compute gradients through multiple layers. For a simple chain `x ──▶ z ──▶ a ──▶ L`:
   ```text
   dL/dx = (dL/da) × (da/dz) × (dz/dx)
   ```
4. **Propagate Gradients Backward:** Move from the output layer toward the input layer. Each layer receives gradients from the next layer and uses them to compute gradients for its own parameters.
5. **Send Gradients to the Optimizer:** Pass the computed gradients to an optimizer (e.g., SGD, Adam) to update weights and biases.

> **Key Distinction:** Backpropagation **calculates gradients**. The optimizer **performs parameter updates**.

---

## 6. Weight and Bias Updates

### Gradient Descent
Gradient Descent is an optimization algorithm that updates model parameters in the direction that reduces the loss.

```text
Weight Update:  w_new = w_old - η × (∂L/∂w)
Bias Update:    b_new = b_old - η × (∂L/∂b)
```

* `w_old`, `b_old` = Previous weight / bias
* `w_new`, `b_new` = Updated weight / bias
* `η` = Learning rate
* `∂L/∂w`, `∂L/∂b` = Gradients with respect to weight / bias

### Learning Rate Effects

| Learning Rate (`η`) | Effect on Training |
| :--- | :--- |
| **Too High** | Training may become unstable or fail to converge. |
| **Too Low** | Training becomes very slow. |
| **Appropriate** | Helps the optimizer make steady, useful progress. |

---

## 7. Complete Training Workflow

1. Initialize weights and biases.
2. Provide input data to the network.
3. Perform Forward Propagation.
4. Generate predictions.
5. Calculate loss using a loss function.
6. Perform Backpropagation.
7. Calculate gradients for weights and biases.
8. Use an optimizer to update parameters.
9. Repeat over training batches and epochs.
10. Evaluate the trained model on validation or test data.

### Architecture Flow

```text
[ Input Data ]
      │
      ▼
[ Forward Propagation ] ──▶ [ Prediction (ŷ) ]
                                  │
                                  ▼
                          [ Loss Calculation ]
                                  │
                                  ▼
[ Backward Propagation ] ◀── (Compare ŷ vs. y)
      │
      ▼
[ Gradient Calculation (∂L/∂w, ∂L/∂b) ]
      │
      ▼
[ Optimizer (SGD / Adam) ]
      │
      ▼
[ Weight & Bias Updates ] ──▶ (Repeat for N Epochs)
```

---

## 8. Forward Propagation vs. Backward Propagation

| Feature | Forward Propagation | Backward Propagation |
| :--- | :--- | :--- |
| **Direction** | Input to output | Output toward input |
| **Purpose** | Generate predictions | Calculate gradients |
| **Main Operation** | Weighted sums and activations | Chain rule and derivatives |
| **Input** | Features and current parameters | Loss and intermediate values |
| **Output** | Prediction | Gradients |
| **Used For** | Prediction and training | Training only |
| **Updates Parameters?** | No | No (optimizer handles updates) |

---

## 9. Role of Optimizers

| Optimizer | How It Works |
| :--- | :--- |
| **SGD (Stochastic Gradient Descent)** | Updates parameters using gradients calculated from a single example or mini-batch. |
| **Momentum** | Uses a moving accumulation of past gradients to smooth and accelerate updates. |
| **Adam (Adaptive Moment Estimation)** | Uses estimates of first and second moments of gradients to adapt parameter updates. |

---

## 10. Important Training Terminology

| Term | Definition |
| :--- | :--- |
| **Epoch** | One complete pass through the entire training dataset. |
| **Batch** | A subset of training examples processed together. |
| **Batch Size** | Number of training examples in one batch. |
| **Iteration** | One optimizer update step. |
| **Learning Rate** | Controls the size of parameter updates. |
| **Gradient** | Measures how the loss changes with respect to a parameter. |
| **Convergence** | The process of approaching a stable solution during optimization. |
| **Training Loss** | Loss calculated on training data. |
| **Validation Loss** | Loss calculated on validation data. |

---

## 11. Common Problems During Training

| Problem | Description |
| :--- | :--- |
| **Vanishing Gradients** | Gradients become extremely small across layers, making earlier layers hard to train. |
| **Exploding Gradients** | Gradients become excessively large, causing unstable parameter updates. |
| **Overfitting** | Model learns training data too closely and performs poorly on unseen data. |
| **Underfitting** | Model fails to learn sufficient patterns from the training data. |

---

## 12. Connection to Deep Learning and Transformers

Forward and backward propagation are fundamental to training modern neural networks, including **Transformers**:

1. Input tokens are converted into embeddings.
2. Forward propagation passes representations through attention and feed-forward layers.
3. The final layer generates logits.
4. A loss function compares predictions against target tokens.
5. Backpropagation calculates gradients throughout the network.
6. The optimizer updates model parameters.

> **Inference Note:** At inference time, the model only performs **forward computation** to generate predictions. It does not perform backpropagation or update its weights.

---

## 13. Key Takeaways

1. **Forward Propagation** generates predictions.
2. **Loss Function** measures prediction error.
3. **Backpropagation** calculates gradients using the chain rule.
4. **Gradients** indicate how parameters influence the loss.
5. **Optimizers** use gradients to update weights and biases.
6. **Learning Rate** controls the size of parameter updates.
7. Training repeats these steps over multiple **batches** and **epochs**.
8. Both Forward and Backward Propagation are essential for training modern neural networks.

---

## 14. Interview & Revision Questions

1. What is Forward Propagation?
2. What is Backward Propagation?
3. What is the difference between a weight and a bias?
4. Why do we need activation functions?
5. What is a Loss Function?
6. What is the role of the Chain Rule in Backpropagation?
7. What is a gradient?
8. What is the difference between Backpropagation and Gradient Descent?
9. What happens when the learning rate is too high?
10. What is the difference between an epoch, batch, and iteration?
11. Why do vanishing and exploding gradients occur?
12. Does Backpropagation happen during normal model inference?

---

### Final Concept Summary

| Stage | Question It Answers |
| :--- | :--- |
| **Forward Propagation** | *"What prediction does the network make?"* |
| **Loss Calculation** | *"How far is the prediction from the target?"* |
| **Backward Propagation** | *"How should the parameter gradients be calculated to reduce the loss?"* |
| **Optimizer** | *"How should the parameters be updated using those gradients?"* |