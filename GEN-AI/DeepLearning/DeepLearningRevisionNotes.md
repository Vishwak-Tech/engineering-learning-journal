# Deep Learning — Complete Revision Notes

## 1. Artificial Neural Networks (ANN)

### What is an ANN?
An Artificial Neural Network is a machine-learning model inspired by interconnected neurons. It learns patterns from data by adjusting weights and biases.

### Architecture
- Input layer: Receives input features.
- Hidden layers: Learn patterns and representations.
- Output layer: Produces predictions.

### Artificial neuron
A neuron calculates a weighted sum, adds bias and applies an activation function.

$$
z = \sum_{i=1}^{n} w_i x_i+b
$$

$$
a=f(z)
$$

Where:
- $x$: Input
- $w$: Weight
- $b$: Bias
- $f$: Activation function
- $a$: Output

### Activation functions

| Function | Formula / Range | Usage |
|---|---|---|
| Sigmoid | $1/(1+e^{-x})$, (0,1) | Binary classification |
| Tanh | (-1,1) | Hidden-state representation |
| ReLU | $\max(0,x)$ | Hidden layers |
| Softmax | Normalized exponentials | Multiclass classification |

### Forward propagation
The process of passing input through the network to generate predictions.

Steps:
1. Receive input.
2. Calculate weighted sums.
3. Add biases.
4. Apply activation functions.
5. Generate output.

### Loss functions

Loss measures the difference between predicted and actual values.

**Mean Squared Error (MSE)**

$$
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2
$$

Used commonly in regression.

**Binary Cross-Entropy**

$$
BCE=-\frac{1}{n}\sum_{i=1}^{n}
[y_i\log(\hat y_i)+(1-y_i)\log(1-\hat y_i)]
$$

Used in binary classification.

**Categorical Cross-Entropy**

$$
CCE=-\sum_i y_i\log(\hat y_i)
$$

Used in multiclass classification with one-hot targets.

### Backpropagation
Backpropagation calculates gradients of the loss with respect to weights and biases using the chain rule.

Steps:
1. Perform forward propagation.
2. Calculate loss.
3. Calculate gradients from output towards earlier layers.
4. Update weights using an optimizer.

### Gradient Descent

$$
w_{new}=w_{old}-\eta\frac{\partial L}{\partial w}
$$

Where $\eta$ is the learning rate.

### Optimizers

- SGD: Updates parameters using gradients from batches.
- Momentum: Uses accumulated gradient direction to smooth updates.
- Adam: Uses adaptive estimates of first and second gradient moments.

### Training terminology

- Epoch: One complete pass through the training dataset.
- Batch: A subset of training samples.
- Iteration: One parameter update.
- Learning rate: Controls update size.

### Overfitting and underfitting

- Overfitting: Performs well on training data but poorly on unseen data.
- Underfitting: Fails to learn the underlying patterns adequately.

Common techniques to reduce overfitting:
- Regularization
- Dropout
- Early stopping
- More representative training data

---

## 2. Recurrent Neural Networks (RNN)

### What is an RNN?
An RNN is a neural network designed to process sequential data by maintaining information from previous time steps through a hidden state.

Examples:
- Text
- Speech
- Time-series data
- Sequential sensor readings

### Why RNN?
A standard feed-forward ANN does not inherently maintain sequential memory. RNNs use previous hidden states to process the current input.

### RNN architecture

At each time step:
- Current input: $x_t$
- Previous hidden state: $h_{t-1}$
- Current hidden state: $h_t$

$$
h_t=\tanh(W_xx_t+W_hh_{t-1}+b_h)
$$

Output:

$$
y_t=f(W_yh_t+b_y)
$$

### Important concepts

- Hidden state: Carries information from previous time steps.
- Recurrent connection: Passes information between time steps.
- Shared weights: The same recurrent parameters are reused across time steps.
- BPTT: Backpropagation Through Time; gradients are propagated through the unrolled sequence.

### Problems with basic RNNs

1. Vanishing gradients: Gradients become very small, making long-term dependencies difficult to learn.
2. Exploding gradients: Gradients become excessively large.
3. Long-term dependency problem: Earlier information may be difficult to retain.
4. Sequential computation: Time steps depend on previous states, limiting parallelism.

---

## 3. Word Embeddings and Embedding Layers

### What are word embeddings?
Word embeddings represent words or tokens as dense numerical vectors in a continuous vector space.

Unlike one-hot encoding, embeddings can capture semantic and contextual relationships in the learned representation.

### Traditional representation vs embeddings

| Representation | Characteristics |
|---|---|
| One-Hot Encoding | Sparse, high-dimensional |
| Bag of Words | Word-frequency representation |
| TF-IDF | Frequency adjusted by document importance |
| Word Embeddings | Dense, low-dimensional vectors |

### Embedding matrix

An embedding layer maintains a trainable matrix:

$$
E \in \mathbb{R}^{V\times D}
$$

Where:
- $V$: Vocabulary size
- $D$: Embedding dimension

Each token ID selects its corresponding row from the embedding matrix.

### Embedding layer workflow

1. Convert text into token IDs.
2. Pass token IDs to the embedding layer.
3. Retrieve the corresponding dense vectors.
4. Pass vectors to the subsequent neural-network layers.

### Tensor shapes

Input:

$$
(batch\_size, sequence\_length)
$$

Output:

$$
(batch\_size, sequence\_length, embedding\_dimension)
$$

### Trainable embedding layer

An embedding layer can learn task-specific representations through backpropagation.

Example:

```python
tf.keras.layers.Embedding(
    input_dim=vocab_size,
    output_dim=embedding_dim
)
```

`mask_zero=True` can mark token ID zero as padding for compatible downstream layers.

---

## 4. Long Short-Term Memory (LSTM)

### Why LSTM?
LSTM was introduced to improve the ability of recurrent networks to learn long-term dependencies and mitigate the vanishing-gradient problem.

### Main components

- Cell state $C_t$: Long-term memory pathway.
- Hidden state $h_t$: Current exposed representation.
- Forget gate: Controls what information to retain or discard.
- Input gate: Controls what new information to store.
- Output gate: Controls what information to expose.

### 1. Forget gate

Decides how much previous cell-state information should be retained.

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f)
$$

### 2. Input gate

Controls how much new information should enter the cell state.

$$
i_t=\sigma(W_i[h_{t-1},x_t]+b_i)
$$

Candidate memory:

$$
\tilde C_t=\tanh(W_C[h_{t-1},x_t]+b_C)
$$

### 3. Cell-state update

$$
C_t=f_t\odot C_{t-1}
+i_t\odot\tilde C_t
$$

### 4. Output gate

$$
o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

### 5. Hidden-state update

$$
h_t=o_t\odot\tanh(C_t)
$$

### Understanding the gates

| Gate | Main responsibility |
|---|---|
| Forget | Retain or discard old memory |
| Input | Control new information |
| Output | Control exposed hidden state |

Important: LSTM mitigates vanishing gradients but does not guarantee their complete elimination.

---

## 5. Gated Recurrent Unit (GRU)

### Why GRU?
GRU is a gated recurrent architecture designed to capture dependencies in sequential data with a simpler structure than a standard LSTM.

### Main characteristics

- Two gates: Update and Reset.
- No separate cell state.
- Hidden state acts as the memory representation.
- Fewer gate computations than a comparable LSTM.

### 1. Update gate

Controls the balance between retaining previous hidden state and using the candidate state.

$$
z_t=\sigma(W_z[h_{t-1},x_t]+b_z)
$$

### 2. Reset gate

Controls how much previous hidden-state information contributes to the candidate state.

$$
r_t=\sigma(W_r[h_{t-1},x_t]+b_r)
$$

### 3. Candidate hidden state

$$
\tilde h_t=
\tanh(W_h[r_t\odot h_{t-1},x_t]+b_h)
$$

### 4. Final hidden state

Using the convention where $z_t$ controls retention of the previous state:

$$
h_t=z_t\odot h_{t-1}
+(1-z_t)\odot\tilde h_t
$$

Note: Some implementations use the opposite update-gate convention. Always check the equation being used.

---

## 6. Bidirectional RNN

### What is a Bidirectional RNN?
A Bidirectional RNN uses two recurrent networks to process a sequence in opposite directions.

- Forward RNN: Processes the sequence from left to right.
- Backward RNN: Processes the sequence from right to left.

Their representations are combined, commonly through concatenation.

$$
\overrightarrow h_t=RNN_f(x_t,\overrightarrow h_{t-1})
$$

$$
\overleftarrow h_t=RNN_b(x_t,\overleftarrow h_{t+1})
$$

$$
h_t=[\overrightarrow h_t;\overleftarrow h_t]
$$

### Why use it?
It captures information from both previous and future positions in the input sequence.

Applications:
- Named Entity Recognition
- Part-of-Speech Tagging
- Sequence classification

### Limitation
A conventional bidirectional model needs future sequence information, making it unsuitable for strictly causal next-token generation.

---

## 7. Encoder–Decoder Architecture (Seq2Seq)

### What is Seq2Seq?
Sequence-to-Sequence models transform an input sequence into an output sequence. Input and output lengths may differ.

Applications:
- Machine translation
- Text summarization
- Conversational systems

### Encoder

The encoder reads the input sequence and generates hidden representations.

In a basic recurrent Seq2Seq model, the final encoder hidden state is commonly used to initialize or condition the decoder.

### Context vector

The context vector carries information from the encoder to the decoder.

In a basic architecture:

$$
c=h_{final}
$$

### Decoder

The decoder generates output tokens one at a time using:
- Context information
- Current decoder state
- Previous output token

### SOS and EOS

- SOS: Start-of-sequence token.
- EOS: End-of-sequence token.

These indicate the beginning and end of the generated sequence.

### Teacher forcing

During training, the decoder can receive the actual previous target token instead of its own previous prediction.

At inference, it generally uses its own previously generated token.

### Main limitation: Context-vector bottleneck

A basic Seq2Seq architecture compresses the complete input into a fixed-size vector. Important information may be difficult to preserve, especially for longer sequences.

---

## 8. Attention Mechanism

### Why Attention?
Attention helps the decoder focus on relevant encoder hidden states instead of depending only on one fixed context vector.

### Working process

1. Calculate relevance scores between the decoder state and encoder hidden states.
2. Apply Softmax to normalize scores.
3. Obtain attention weights.
4. Calculate a weighted sum of encoder hidden states.
5. Use the resulting context vector during decoding.

### Attention weights

$$
\alpha_i=
\frac{e^{e_i}}{\sum_j e^{e_j}}
$$

Where $e_i$ represents the raw attention score for position $i$.

### Context vector

$$
c_t=\sum_i\alpha_{t,i}h_i
$$

Where:
- $\alpha_{t,i}$: Attention weight for encoder position $i$ at decoder step $t$.
- $h_i$: Encoder hidden state.
- $c_t$: Context vector.

### Important properties

- Attention weights sum to 1.
- Higher scores generally produce higher Softmax weights.
- Different decoder steps can produce different attention weights.
- The context vector can change during generation.
- The context vector has the same feature dimension as the encoder hidden states when calculated as their weighted sum.

### Numerical example

Given:

$$
\alpha=[0.2,0.8]
$$

$$
h_1=[2,0],\quad h_2=[0,4]
$$

Then:

$$
c=0.2[2,0]+0.8[0,4]
$$

$$
\boxed{c=[0.4,3.2]}
$$

### Attention vs Self-Attention

| Recurrent encoder–decoder attention | Transformer self-attention |
|---|---|
| Decoder attends to encoder hidden states | Tokens attend to other tokens in the same sequence |
| Uses encoder and decoder representations | Uses Query, Key and Value projections |
| Context changes across decoder steps | Each token gets an attention representation |
| Used in recurrent Seq2Seq models | Central component of Transformers |

Cross-attention in Transformers is also distinct: decoder queries attend to encoder key/value representations.

---

## 9. Important Architecture Comparisons

### ANN vs RNN

| ANN | RNN |
|---|---|
| Feed-forward processing | Recurrent processing |
| No inherent sequential memory | Maintains hidden state |
| Suitable for tabular inputs | Suitable for sequential inputs |

### RNN vs LSTM vs GRU

| Feature | RNN | LSTM | GRU |
|---|---|---|---|
| Gates | None | Three | Two |
| Separate cell state | No | Yes | No |
| Long-term dependency handling | Limited | Improved | Improved |
| Architecture | Simple | More complex | Simpler than LSTM |

### LSTM vs GRU

- LSTM has separate cell and hidden states.
- GRU combines memory into its hidden state.
- LSTM has forget, input and output gates.
- GRU has update and reset gates.
- GRU often has fewer parameters, but actual performance depends on the task and implementation.

### Basic Seq2Seq vs Attention Seq2Seq

- Basic Seq2Seq: Relies on a fixed context representation.
- Attention Seq2Seq: Computes weighted access to encoder hidden states at each decoder step.

---

## 10. Final Revision Checklist

### ANN
- [ ] Explain forward propagation.
- [ ] Explain backpropagation and chain rule.
- [ ] Differentiate loss functions and optimizers.
- [ ] Explain overfitting and underfitting.

### RNN
- [ ] Explain hidden-state recurrence.
- [ ] Explain BPTT.
- [ ] Explain vanishing and exploding gradients.

### Embeddings
- [ ] Explain embedding matrix.
- [ ] Understand token IDs and embedding lookup.
- [ ] Explain embedding tensor shapes.

### LSTM and GRU
- [ ] Draw LSTM architecture.
- [ ] Derive all LSTM gate equations.
- [ ] Explain GRU update and reset gates.
- [ ] Compare LSTM and GRU.

### Bidirectional RNN
- [ ] Draw forward and backward paths.
- [ ] Explain concatenation.
- [ ] Explain causal-generation limitation.

### Seq2Seq and Attention
- [ ] Draw encoder–decoder architecture.
- [ ] Explain teacher forcing.
- [ ] Explain the context-vector bottleneck.
- [ ] Calculate attention weights.
- [ ] Calculate a weighted context vector.
- [ ] Distinguish recurrent attention from Transformer self-attention.