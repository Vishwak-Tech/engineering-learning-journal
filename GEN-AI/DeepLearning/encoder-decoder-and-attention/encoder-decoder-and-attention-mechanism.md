# Encoder–Decoder and Attention Mechanism

> Deep Learning → Sequence-to-Sequence Learning → Attention  

## 1. Sequence-to-Sequence (Seq2Seq) Architecture

### What is Sequence-to-Sequence?

Sequence-to-Sequence (Seq2Seq) is a neural network architecture that converts an input sequence into an output sequence.

Both sequences can have different lengths.

**Examples:**

- Machine translation: English → Telugu
- Text summarization: Long paragraph → Short summary
- Chatbots: User message → Response
- Question answering: Question → Answer

Example:

```text
Input:  "How are you?"
Output: "మీరు ఎలా ఉన్నారు?"
```

Unlike ordinary classification, where the model predicts one class, Seq2Seq models generate an entire output sequence.

### Why do we need Seq2Seq?

Consider machine translation.

Input:

```text
I love learning artificial intelligence
```

Output:

```text
నాకు కృత్రిమ మేధస్సు నేర్చుకోవడం ఇష్టం
```

The input and output:
- Have different words.
- May have different sequence lengths.
- May have different word orders.
- Require understanding the input before generating the output.

A simple one-to-one mapping is insufficient.

This motivates the Encoder–Decoder architecture.

---

## 2. Encoder–Decoder Architecture

The architecture contains two major components:

1. Encoder
2. Decoder

### 2.1 Encoder

The encoder reads the input sequence and converts it into a representation that captures information about the input.

For a recurrent encoder, tokens are processed sequentially.

Example:

```text
Input Sequence:

I → love → AI
```

At each time step:

```text
x1 → RNN → h1
x2 → RNN → h2
x3 → RNN → h3
```

Each hidden state contains information learned from the sequence processed so far.

The final encoder hidden state is commonly used as the context representation in a basic Seq2Seq model.

### Encoder responsibilities

- Process input tokens.
- Extract contextual information.
- Update hidden states.
- Produce a representation for the decoder.

### 2.2 Context Vector

In a basic encoder–decoder architecture, the final encoder state is commonly used as the context vector.

```text
Context Vector = Final Encoder Hidden State
```

It acts as a compressed representation of the input sequence.

For example:

```text
Input:
I love artificial intelligence

Encoder:
h1 → h2 → h3 → h4

Context:
h4
```

The decoder receives this context to generate the output.

**Important:** Some Seq2Seq variants use both the final hidden state and cell state, especially when the encoder and decoder use LSTM.

### 2.3 Decoder

The decoder takes the encoded representation and generates the output sequence.

Example:

```text
Context Vector
      |
      v
   Decoder
      |
      v
    Token 1
      |
      v
    Token 2
      |
      v
    Token 3
```

The decoder generally generates tokens one at a time.

For example:

```text
Start Token: <SOS>

Decoder output:

I → love → AI → <EOS>
```

Where:

- `<SOS>`: Start of Sequence
- `<EOS>`: End of Sequence

At each step, the decoder predicts the next token based on its current state, previous token, and available context.

### Decoder responsibilities

- Receive encoder representation.
- Initialize or condition its internal state.
- Predict the next output token.
- Continue until the end token is generated or a generation limit is reached.

---

## 3. Complete Encoder–Decoder Flow

```text
                INPUT SEQUENCE
                      |
                      v
              +---------------+
              |    ENCODER    |
              +---------------+
                      |
              Hidden States
                      |
                      v
               Context Vector
                      |
                      v
              +---------------+
              |    DECODER    |
              +---------------+
                      |
                      v
                OUTPUT TOKENS
                      |
                      v
                FINAL OUTPUT
```

### Step-by-step execution

1. Input tokens are converted into numerical representations.
2. Encoder processes the input sequence.
3. Encoder generates hidden states.
4. The final representation is passed to the decoder.
5. Decoder receives the start token.
6. Decoder predicts the next token.
7. The predicted token is fed into the next decoding step.
8. Generation continues until `<EOS>`.

### Teacher Forcing

During training, the decoder can receive the actual previous target token instead of its own previous prediction.

This technique is called **Teacher Forcing**.

Example:

Target:

```text
<SOS> I love AI <EOS>
```

During teacher-forced training:

```text
Input:  <SOS> → I → love → AI
Target: I     → love → AI → <EOS>
```

During inference, the actual target sequence is unavailable. The decoder typically uses its own previous prediction.

This difference between training and inference can contribute to exposure bias.

---

## 4. Problems with Basic Encoder–Decoder Architecture

The major limitation is the **fixed-length context vector bottleneck**.

### 4.1 Fixed-Length Context Vector

In a basic Seq2Seq architecture, the entire input sequence is compressed into a fixed-size representation.

Example:

```text
Input:

The quick brown fox jumps over the lazy dog.
```

The encoder must summarize all relevant information in its final representation.

The decoder then relies on this representation to generate the output.

### 4.2 Information Bottleneck

When the input sequence becomes long or complex, compressing all relevant information into one fixed-size vector becomes difficult.

Potential problems:

- Important information may be lost.
- Long-range dependencies become difficult to preserve.
- The decoder may struggle to access specific input details.
- Translation quality may degrade for longer sequences.

### 4.3 Why does this happen?

Consider:

```text
Input:
The student who studied machine learning
and deep learning for several months
successfully completed the examination.
```

The encoder processes every token, but the basic decoder receives a compressed context representation.

It does not directly access every encoder hidden state independently.

This creates a bottleneck.

### 4.4 Main limitations

| Problem | Explanation |
|---|---|
| Context bottleneck | Entire input compressed into one vector |
| Information loss | Relevant details may not survive compression |
| Long sequences | Difficult to represent complex dependencies |
| Limited access | Decoder cannot dynamically select individual encoder states |

**Solution: Attention Mechanism.**

---

## 5. Attention Mechanism

### What is Attention?

Attention is a mechanism that allows a model to focus on the most relevant parts of the input while producing an output.

Instead of depending only on one fixed context vector, the decoder can use information from multiple encoder hidden states.

### Why was Attention introduced?

Consider translating:

```text
Input:
I am learning artificial intelligence.
```

When generating the output corresponding to "artificial", the decoder should focus more strongly on the relevant input tokens.

When generating another output token, it may focus on different input positions.

Attention makes this dynamic selection possible.

### 5.1 Encoder with Attention

Unlike the basic architecture, the encoder provides all its hidden states to the attention mechanism.

```text
Input Tokens:

x1 → x2 → x3 → x4

       ENCODER
          |
          v

h1, h2, h3, h4
```

The decoder can use these representations when generating each output token.

### 5.2 Attention Scores

At each decoding step, the attention mechanism calculates how relevant each encoder hidden state is to the current decoder state.

These relevance values are called attention scores.

Conceptually:

```text
Decoder State
      |
      v
Compare with Encoder States
      |
      v
Attention Scores
```

A higher score indicates stronger relevance under the selected scoring function.

### 5.3 Attention Weights

Raw attention scores are converted into normalized weights, commonly using Softmax.

For scores $e_1, e_2, \ldots, e_n$:

$$\alpha_i = \frac{\exp(e_i)}{\sum_{j=1}^{n}\exp(e_j)}$$

Properties:

- Each weight is between 0 and 1.
- The weights sum to 1.
- Higher scores generally receive larger weights.

Example:

```text
Attention Scores:

[1.0, 2.0, 0.5]

After Softmax:

[0.231, 0.629, 0.140]
```

The second encoder position receives the highest attention weight.

### 5.4 Context Vector using Attention

The attention context vector is a weighted sum of encoder hidden states.

$$c_t = \sum_{i=1}^{n}\alpha_{t,i}h_i$$

Where:

- $c_t$: Attention context vector at decoder step $t$.
- $\alpha_{t,i}$: Attention weight for encoder position $i$.
- $h_i$: Encoder hidden state at position $i$.
- $n$: Number of encoder positions.

Example:

Suppose:

$$h_1 = [1, 0], \quad h_2 = [0, 2]$$

Attention weights:

$$\alpha_1 = 0.25, \quad \alpha_2 = 0.75$$

Then:

$$c_t = 0.25[1, 0] + 0.75[0, 2]$$

$$\boxed{c_t = [0.25, 1.5]}$$

The context vector changes depending on the attention weights at each decoding step.

---

## 6. Complete Attention-Based Encoder–Decoder

```text
                   INPUT SEQUENCE
                         |
                         v
                     ENCODER
                         |
                         v
               All Encoder Hidden States
                  h1, h2, h3, ..., hn
                         |
                         |
                         v
                    ATTENTION
                         ^
                         |
                  Decoder State
                         |
                         v
                Attention Scores
                         |
                         v
                  Softmax Weights
                         |
                         v
                Weighted Context
                         |
                         v
                     DECODER
                         |
                         v
                   Output Token
```

At every decoding step:

1. Decoder produces its current state.
2. Attention compares the decoder state with encoder hidden states.
3. Attention scores are calculated.
4. Softmax converts scores into attention weights.
5. A weighted sum produces the context vector.
6. Decoder uses this context to help predict the next token.

This process repeats for each output token.

---

## 7. Basic Encoder–Decoder vs Attention-Based Encoder–Decoder

| Feature | Basic Seq2Seq | Attention-Based Seq2Seq |
|---|---|---|
| Input representation | Fixed context vector | All encoder states available |
| Information access | Compressed representation | Dynamic weighted access |
| Context | Generally fixed | Changes per decoding step |
| Long sequences | More difficult | Better access to relevant input details |
| Decoder | Uses fixed context | Uses attention-derived context |

Attention reduces the fixed-vector bottleneck, but it does not guarantee perfect retention or solve every long-sequence problem.

---

## 8. Important Distinction: Attention vs Self-Attention

Do not confuse these concepts.

### Encoder–Decoder Attention

The decoder attends to representations produced by the encoder.

### Self-Attention

A sequence attends to representations within the same sequence.

For example, in encoder self-attention, each input token can attend to other input tokens.

This distinction becomes important when studying Transformers.

---

## 9. Connection to Transformers

The original Transformer architecture replaces recurrent sequence processing with attention-based components.

Important components to learn next:

1. Query, Key and Value.
2. Scaled Dot-Product Attention.
3. Self-Attention.
4. Multi-Head Attention.
5. Positional Encoding.
6. Feed-Forward Network.
7. Residual Connections.
8. Layer Normalization.
9. Transformer Encoder.
10. Transformer Decoder.
11. Masked Self-Attention.
12. Encoder–Decoder Attention.

**Key connection:**

The attention mechanism learned here provides the conceptual foundation for understanding Transformer attention.

Do not assume that the simple recurrent attention mechanism and Transformer self-attention are identical. Their scoring and architecture details differ.

---

## 10. Interview Questions

### Q1. What is Seq2Seq?

An architecture that maps an input sequence to an output sequence, potentially with different lengths.

### Q2. What is the role of the encoder?

It processes input tokens and generates representations containing contextual information.

### Q3. What is the role of the decoder?

It generates the output sequence using the encoded information and previously generated tokens.

### Q4. What is the context vector?

A representation passed from the encoder to condition the decoder. In basic Seq2Seq, it is commonly derived from the final encoder state.

### Q5. What is the context-vector bottleneck?

The difficulty of compressing all relevant input information into one fixed-size representation, especially for long sequences.

### Q6. How does attention solve this problem?

It allows the decoder to dynamically calculate weights over encoder hidden states and build a context vector for each decoding step.

### Q7. What is the purpose of Softmax in attention?

It converts attention scores into normalized weights that sum to one.

### Q8. Why does the context vector change at every decoding step?

Because the decoder state changes, resulting in different attention scores and weights.

### Q9. What is Teacher Forcing?

A training technique where the decoder receives the actual previous target token rather than its own previous prediction.

### Q10. What is the difference between attention and self-attention?

In encoder–decoder attention, the decoder attends to encoder representations. In self-attention, tokens attend to representations within the same sequence.

---

## 11. Revision Checklist

### Encoder–Decoder

- [ ] Explain Seq2Seq architecture.
- [ ] Explain encoder and decoder.
- [ ] Explain hidden states and context vector.
- [ ] Explain `<SOS>` and `<EOS>`.
- [ ] Explain Teacher Forcing.

### Problems with Encoder–Decoder

- [ ] Explain fixed-length context-vector bottleneck.
- [ ] Explain information loss.
- [ ] Explain why long sequences are difficult.

### Attention Mechanism

- [ ] Explain why attention was introduced.
- [ ] Explain encoder hidden states and decoder state.
- [ ] Understand attention scores.
- [ ] Understand Softmax attention weights.
- [ ] Calculate a weighted context vector.
- [ ] Draw the complete attention-based architecture.
- [ ] Explain attention vs self-attention.

---

## 12. Final Takeaway

The progression is:

```text
RNN / LSTM Encoder–Decoder
          |
          v
Fixed-Length Context Vector
          |
          v
Context Bottleneck
          |
          v
Attention Mechanism
          |
          v
Dynamic Access to Encoder States
          |
          v
Transformer Architecture
```

**Remember:**

The encoder understands the input, the decoder generates the output, and attention helps the decoder focus on relevant input information while generating each output token.