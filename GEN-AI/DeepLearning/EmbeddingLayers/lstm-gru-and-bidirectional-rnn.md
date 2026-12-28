# LSTM, GRU and Bidirectional RNN — Deep Learning Notes

## 1. Why LSTM Was Introduced

### 1.1 Understanding the Problem with Simple RNN

A Recurrent Neural Network (RNN) processes sequential data one time step at a time. At every time step, it receives:
- Current input
- Previous hidden state

It uses these to calculate a new hidden state, which carries information from previous time steps. However, simple RNNs struggle when sequences become very long.

**Example:**
> *"I grew up in India. I studied there for many years. I speak Telugu fluently."*

When processing the word **"Telugu"**, the model may need information from earlier parts of the sentence. A simple RNN may struggle to preserve useful information from distant time steps.

### 1.2 Problems with Simple RNN

1. **Vanishing Gradient Problem**
   - During Backpropagation Through Time (BPTT), gradients can become extremely small.
   - Earlier time steps receive very small gradient updates.
   - The network struggles to learn long-term dependencies.
2. **Exploding Gradient Problem**
   - Gradients can become excessively large.
   - Training becomes unstable.
   - *Gradient clipping* can help control this problem.
3. **Long-Term Dependency Problem**
   - The network struggles to learn relationships between distant elements in a sequence.
   - Important earlier information may not be effectively preserved.

### 1.3 What Is LSTM?

LSTM stands for **Long Short-Term Memory**. It is a special type of Recurrent Neural Network designed to handle long-term dependencies more effectively by improving the flow and preservation of information.

It introduces:
- Cell State
- Forget Gate
- Input Gate
- Output Gate

The gates regulate what information should be forgotten, stored, and passed forward.

> **Key Takeaway:** LSTM helps address the long-term dependency problem in simple RNNs by introducing a controlled memory mechanism.

---

## 2. LSTM Architecture

### 2.1 What Is an LSTM Cell?

An LSTM cell is the basic processing unit of an LSTM network.

| Inputs (at time step $t$) | Outputs (at time step $t$) |
| :--- | :--- |
| 1. Current input: $x_t$ | 1. New hidden state: $h_t$ |
| 2. Previous hidden state: $h_{t-1}$ | 2. New cell state: $C_t$ |
| 3. Previous cell state: $C_{t-1}$ | |

### 2.2 Two Important States

#### A. Cell State ($C_t$)
Acts as the main **long-term memory pathway** of an LSTM:
- Carries information across time steps.
- Helps preserve useful information over longer sequences.
- Updated using the forget gate and input gate.

#### B. Hidden State ($h_t$)
Represents the **current representation or exposed output** of the LSTM cell:
- Contains information relevant to the current time step.
- Passed to the next LSTM cell.
- Can be used to produce predictions.

### 2.3 Three Gates in LSTM

| Gate | Main Responsibility |
| :--- | :--- |
| **Forget Gate** | Decides what information to remove from previous cell state |
| **Input Gate** | Decides what new information to store |
| **Output Gate** | Decides what information to expose as hidden state |

### 2.4 Overall LSTM Workflow

1. Receive current input $x_t$.
2. Receive previous hidden state $h_{t-1}$.
3. Receive previous cell state $C_{t-1}$.
4. Calculate forget gate.
5. Calculate input gate and candidate memory.
6. Update cell state.
7. Calculate output gate.
8. Generate new hidden state.
9. Pass new states to the next time step.

> **Key Takeaway:** The cell state carries memory, while the gates regulate how that memory changes.

---

## 3. Forget Gate in LSTM

### 3.1 What Is the Forget Gate?

The Forget Gate decides what information should be retained and what information should be removed from the previous cell state. It examines $h_{t-1}$ and $x_t$, producing a value between $0$ and $1$ for each cell-state component.

### 3.2 Forget Gate Equation

$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$

Where:
- $f_t$ = Forget gate output
- $W_f$ = Forget gate weight matrix
- $h_{t-1}$ = Previous hidden state
- $x_t$ = Current input
- $b_f$ = Bias
- $\sigma$ = Sigmoid activation function

### 3.3 Why Sigmoid?

Sigmoid produces values between $0$ and $1$:

| Value | Meaning |
| :--- | :--- |
| Close to `0` | Forget most of the information |
| Close to `1` | Retain most of the information |
| Around `0.5` | Partially retain the information |

### 3.4 How Does It Work? (Illustrative Example)

Suppose:
- Previous cell state: $C_{t-1} = [0.8, 0.5, 0.9]$
- Forget gate output: $f_t = [1.0, 0.0, 0.5]$

Element-wise multiplication ($f_t \odot C_{t-1}$):

$$[1.0, 0.0, 0.5] \odot [0.8, 0.5, 0.9] = [0.8, 0.0, 0.45]$$

**Interpretation:**
- First value is **retained**.
- Second value is **removed**.
- Third value is **partially retained**.

*(Note: This is an illustrative numerical example, not a guarantee that the network learns these exact values.)*

> **Key Takeaway:** The Forget Gate controls how much of the previous cell-state information should survive.

---

## 4. Input Gate and Candidate Memory in LSTM

### 4.1 What Is the Input Gate?

The Input Gate determines how much new information should be added to the cell state. It works with two components:
1. Input Gate ($i_t$)
2. Candidate Cell State ($\tilde{C}_t$)

### 4.2 Input Gate Equation

$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$

The sigmoid function produces values between $0$ and $1$ to control how much candidate information should be added.

### 4.3 Candidate Cell State

Represents potential new information that could be stored:

$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$

Where:
- $\tilde{C}_t$ = Candidate cell state
- $\tanh$ = Hyperbolic tangent activation function (outputs values between $-1$ and $+1$)
- $W_C$ = Candidate-state weight matrix
- $b_C$ = Bias

### 4.4 Why Use Both Input Gate and Candidate Memory?

The candidate state generates potential new information, while the input gate controls how much of that information is actually stored.

**Example:**
- Candidate memory: $\tilde{C}_t = [0.8, -0.6, 0.4]$
- Input gate: $i_t = [1.0, 0.0, 0.5]$

$$i_t \odot \tilde{C}_t = [0.8, 0.0, 0.2]$$

**Interpretation:**
- First candidate value is **fully added**.
- Second is **not added**.
- Third is **partially added**.

### 4.5 Updating the Cell State

The new cell state combines retained previous memory and selected candidate information:

$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

- $f_t \odot C_{t-1}$ = Retained old information
- $i_t \odot \tilde{C}_t$ = Selected new information

> **Key Takeaway:** The Forget Gate decides what old information survives, while the Input Gate decides what new information gets stored.

---

## 5. Output Gate in LSTM

### 5.1 What Is the Output Gate?

After updating the cell state, the LSTM determines what information should be exposed as its hidden state.

### 5.2 Output Gate Equation

$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$

### 5.3 Calculating the New Hidden State

First apply $\tanh$ to the updated cell state (scaling values to $[-1, +1]$), then multiply element-wise by the output gate:

$$h_t = o_t \odot \tanh(C_t)$$

### 5.4 Complete LSTM Equations (Quick Reference)

$$\begin{aligned}
f_t &= \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) && \text{(Forget Gate)} \\
i_t &= \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) && \text{(Input Gate)} \\
\tilde{C}_t &= \tanh(W_C \cdot [h_{t-1}, x_t] + b_C) && \text{(Candidate Cell State)} \\
C_t &= f_t \odot C_{t-1} + i_t \odot \tilde{C}_t && \text{(Updated Cell State)} \\
o_t &= \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) && \text{(Output Gate)} \\
h_t &= o_t \odot \tanh(C_t) && \text{(New Hidden State)}
\end{aligned}$$

### 5.5 Complete Information Flow

1. **Forget Gate** selects what to remove from previous memory.
2. **Input Gate** selects how much candidate information to add.
3. **Cell State** is updated.
4. **Output Gate** controls what is exposed.
5. **New Hidden State** is generated.

> **Key Takeaway:** The three gates work together to control memory and information flow through an LSTM.

---

## 6. GRU — Gated Recurrent Unit

### 6.1 What Is GRU?

GRU stands for **Gated Recurrent Unit**. Like LSTM, it is a gated recurrent architecture designed to handle long-term dependencies, but it uses a simpler structure.

### 6.2 Why Was GRU Introduced?

GRU simplifies LSTM by:
- Using fewer gates (two instead of three).
- Combining memory and hidden-state functionality.
- Removing the separate cell-state pathway.

The two main gates are:
1. **Update Gate** ($z_t$)
2. **Reset Gate** ($r_t$)

### 6.3 Update Gate

Controls how much previous information should be retained versus how much new candidate information should be incorporated:

$$z_t = \sigma(W_z \cdot [h_{t-1}, x_t] + b_z)$$

- Higher $z_t$: retains more previous hidden-state information.
- Lower $z_t$: allows more candidate information to contribute.

### 6.4 Reset Gate

Controls how much previous hidden-state information is used when calculating the candidate hidden state:

$$r_t = \sigma(W_r \cdot [h_{t-1}, x_t] + b_r)$$

- Higher $r_t$: allows more previous information to contribute.
- Lower $r_t$: reduces the influence of previous information.

### 6.5 Candidate Hidden State

$$\tilde{h}_t = \tanh(W_h \cdot [r_t \odot h_{t-1}, x_t] + b_h)$$

### 6.6 New Hidden State

Using the convention where $z_t$ controls the retained previous state:

$$h_t = z_t \odot h_{t-1} + (1 - z_t) \odot \tilde{h}_t$$

*(Note: Some textbooks use the opposite update-gate convention, so always check how $z_t$ is defined.)*

### 6.7 LSTM vs GRU

| Feature | LSTM | GRU |
| :--- | :--- | :--- |
| **Full name** | Long Short-Term Memory | Gated Recurrent Unit |
| **Gates** | Forget, Input, Output | Update, Reset |
| **Cell state** | Separate cell state | No separate cell state |
| **Hidden state** | Yes | Yes |
| **Architecture** | More complex | Simpler |
| **Parameters** | Generally more | Generally fewer |
| **Computation** | Generally more | Often less |
| **Long-term dependencies** | Better than basic RNN | Better than basic RNN |

### 6.8 When to Use GRU?

GRU is useful when:
- A simpler recurrent architecture is desirable.
- Computational resources are limited.
- Faster training or inference is important.
- The task does not require the additional complexity of LSTM.

Neither GRU nor LSTM is universally better; performance depends on the dataset, model configuration, and task.

> **Key Takeaway:** GRU simplifies LSTM's gated memory mechanism by using an Update Gate and Reset Gate without maintaining a separate cell state.

---

## 7. Bidirectional RNN — Why to Use It?

### 7.1 What Is a Bidirectional RNN?

A Bidirectional RNN processes sequential data in two directions using two separate recurrent networks:
1. **Forward direction:** Past to future
2. **Backward direction:** Future to past

### 7.2 Why Do We Need It?

Consider the sentence:
> *"I went to the bank to deposit money."*

When understanding the word **"bank"**, the following words (**"deposit money"**) help clarify its meaning. A Bidirectional RNN incorporates context from both sides of a word.

### 7.3 Architecture

- **Forward RNN:** Processes the sequence from first token to last token ($\vec{h}_t$).
- **Backward RNN:** Processes the sequence from last token to first token ($\overleftarrow{h}_t$).
- Both representations are combined, commonly through **concatenation**.

### 7.4 Mathematical Representation

$$\begin{aligned}
\vec{h}_t &= \text{RNN}_{\text{forward}}(x_t, \vec{h}_{t-1}) \\
\overleftarrow{h}_t &= \text{RNN}_{\text{backward}}(x_t, \overleftarrow{h}_{t+1}) \\
h_t &= [\vec{h}_t \,;\, \overleftarrow{h}_t]
\end{aligned}$$

*(Here, the semicolon represents concatenation.)*

### 7.5 Advantages & Limitations

**Advantages:**
1. Captures context from both directions.
2. Improves understanding of ambiguous words.
3. Useful for sequence labelling tasks.
4. Provides richer contextual representations.

**Limitations:**
1. More computation and parameters than a single-direction RNN.
2. Requires access to the full sequence.
3. Not naturally suitable for strictly causal, real-time next-token generation.

### 7.6 Applications

- Named Entity Recognition (NER)
- Part-of-Speech (POS) Tagging
- Text classification
- Speech recognition
- Sequence labelling
- Text understanding

### 7.7 Bidirectional RNN vs Normal RNN

| Feature | Normal RNN | Bidirectional RNN |
| :--- | :--- | :--- |
| **Processing direction** | One direction | Both directions |
| **Context** | Past context | Past and future context |
| **Architecture** | One recurrent network | Two recurrent networks |
| **Computation** | Lower | Higher |
| **Real-time causal generation** | Possible | Not naturally suitable |

> **Key Takeaway:** Bidirectional RNNs use both past and future context to build richer representations of sequence elements.

---

## 8. Complete Comparison: Simple RNN vs LSTM vs GRU

| Feature | Simple RNN | LSTM | GRU |
| :--- | :--- | :--- | :--- |
| **Hidden state** | Yes | Yes | Yes |
| **Cell state** | No | Yes | No |
| **Gates** | No | Three | Two |
| **Long-term memory control** | Limited | Yes | Yes |
| **Architecture complexity** | Low | High | Medium |
| **Vanishing gradient mitigation** | Limited | Better | Better |

---

## 9. Important Concepts to Remember

- **RNN:** Sequential processing, Hidden state, Backpropagation Through Time, Vanishing/Exploding gradients
- **LSTM:** Cell state, Hidden state, Forget Gate, Input Gate, Candidate Cell State, Output Gate
- **GRU:** Update Gate, Reset Gate, Candidate Hidden State, No separate cell state
- **Bidirectional RNN:** Forward RNN, Backward RNN, Both-direction context, Concatenated representations

---

## 10. Interview and Revision Questions

### Basic Questions
1. What is an RNN?
2. Why does a simple RNN struggle with long sequences?
3. What is the vanishing gradient problem?
4. Why was LSTM introduced?
5. What is the difference between cell state and hidden state?
6. What are the three gates in LSTM?
7. Why is sigmoid used in LSTM gates?
8. Why is tanh used for candidate memory?
9. What is the responsibility of the Forget Gate?
10. What is the difference between the Input Gate and Candidate Cell State?

### Intermediate Questions
11. Explain the complete working of an LSTM cell.
12. How is the cell state updated?
13. How is the hidden state calculated?
14. What is GRU?
15. What are the two gates in GRU?
16. Explain the Update Gate.
17. Explain the Reset Gate.
18. What is the difference between LSTM and GRU?
19. What is a Bidirectional RNN?
20. Why is Bidirectional RNN useful for NLP tasks?

### Advanced Understanding
21. Why does the cell-state pathway help with gradient flow?
22. Does LSTM completely eliminate vanishing gradients?
23. Why does Bidirectional RNN need the complete sequence?
24. Why is Bidirectional RNN not a natural choice for autoregressive text generation?
25. When might GRU be preferable to LSTM?

---

## 11. Practical Learning Checklist

- [ ] Explain why LSTM was introduced.
- [ ] Draw the LSTM architecture.
- [ ] Explain the difference between cell state and hidden state.
- [ ] Explain all three LSTM gates.
- [ ] Write the complete LSTM equations.
- [ ] Explain how the cell state gets updated.
- [ ] Explain the GRU architecture.
- [ ] Explain Update Gate and Reset Gate.
- [ ] Compare LSTM and GRU.
- [ ] Explain forward and backward sequence processing.
- [ ] Give an example where Bidirectional RNN is useful.
- [ ] Explain why Bidirectional RNN is not suitable for causal next-token generation.

---

## 12. Final Summary

- **LSTM** improves upon basic RNNs by introducing a cell state and three gates that regulate information flow.
- **GRU** provides a simpler gated recurrent architecture with two gates and no separate cell state.
- **Bidirectional RNN** processes sequences in both forward and backward directions, capturing context from both sides.

These architectures are important stepping stones toward understanding attention mechanisms and Transformers.

**Next learning milestone:** *Attention Mechanism.*