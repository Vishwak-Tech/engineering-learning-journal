# Word Embeddings and Embedding Layers

## 1. Introduction

Machine Learning and Deep Learning models cannot directly understand textual data. Words and tokens must first be converted into numerical representations.

Traditional NLP techniques such as One-Hot Encoding, Bag of Words (BoW), and TF-IDF represent text numerically, but they do not inherently capture semantic relationships between words.

Word Embeddings solve this limitation by representing words as dense numerical vectors that can capture meaningful relationships based on their usage and training objective.

> **Definition:** Word Embeddings are dense, low-dimensional numerical vector representations of words that can capture semantic and syntactic relationships between words.

**Example:**
- King
- Queen
- Man
- Woman

A trained embedding model may learn useful relationships between these words based on their surrounding contexts.

---

## 2. Why Do We Need Word Embeddings?

Consider:
- **Sentence 1:** I love dogs.
- **Sentence 2:** I love puppies.

*Dogs* and *puppies* have related meanings, but traditional numerical representations do not inherently understand this relationship.

### Limitations of Traditional Techniques

**One-Hot Encoding**
- Creates a vector with the same dimension as the vocabulary size.
- Each word is represented by a unique position containing `1`.
- Does not capture semantic similarity.
- Produces sparse, high-dimensional vectors.

**Bag of Words (BoW)**
- Represents documents using word occurrence counts.
- Ignores word order and context.
- Does not inherently capture semantic relationships.

**TF-IDF**
- Represents words based on their importance in a document relative to a collection of documents.
- Does not inherently learn semantic similarity between words.

### Advantages of Word Embeddings
- Dense numerical representations.
- Lower-dimensional representation compared with One-Hot Encoding.
- Can capture semantic and syntactic relationships.
- Can be learned from large text datasets.
- Useful for downstream NLP tasks.

---

## 3. What Is a Vector Representation?

A vector is an ordered collection of numerical values.

**Example** *(illustrative values, not actual trained embeddings)*:
```text
King  = [0.21, 0.45, 0.78, 0.32]
Queen = [0.24, 0.48, 0.75, 0.35]
Apple = [0.81, 0.12, 0.34, 0.67]
```

Each numerical value represents one dimension of the embedding space. Words with similar learned representations may be closer together in this space.

### Embedding Dimension

Embedding dimension refers to the number of numerical values used to represent each word or token:

- **50-dimensional embedding:** 50 values per word.
- **100-dimensional embedding:** 100 values per word.
- **300-dimensional embedding:** 300 values per word.
- **768-dimensional embedding:** 768 values per token.

The embedding dimension is generally selected as a model hyperparameter or determined by the pretrained model architecture.

---

## 4. Dense vs Sparse Representations

### Sparse Representation
A sparse vector contains mostly zero values.

```text
King = [0, 0, 1, 0, 0, 0]  # One-Hot Encoding
```

Only one position contains `1`.

### Dense Representation
A dense vector contains many non-zero numerical values.

```text
King = [0.21, 0.45, 0.78, 0.32]
```

### Comparison

| Property | Sparse Representation | Dense Representation |
| :--- | :--- | :--- |
| **Values** | Mostly zeros | Usually many non-zero values |
| **Dimensions** | Often high | Often lower |
| **Memory** | Can be inefficient if stored densely | More compact at comparable vocabulary coverage |
| **Semantic information** | Not inherently captured | Can be learned |
| **Example** | One-Hot Encoding | Word Embeddings |

---

## 5. Types of Word Embeddings

Word embeddings can broadly be classified into two categories.

### A. Static Word Embeddings

Static embeddings assign one fixed vector to each word, regardless of its surrounding context.

**Examples:**
1. Word2Vec
2. GloVe
3. FastText

For example, the word **"bank"** receives the same vector in both sentences:
- *I deposited money in the **bank**.*
- *I sat near the river **bank**.*

Static embeddings do not dynamically change the representation based on the sentence context.

#### 1. Word2Vec
Word2Vec is a predictive neural-network-based method for learning word embeddings from surrounding word contexts. It has two major architectures:

- **CBOW (Continuous Bag of Words):**
  - Predicts a target word using its surrounding context words.
  - Example: *"I ___ machine learning."* → The model attempts to predict the missing target word.
- **Skip-gram:**
  - Predicts surrounding context words using a target word.
  - Example: Given *"love"*, predict nearby words such as *"I"* and *"coding"*, depending on the training sentence.

**Other Word2Vec concepts:**
- Context window
- Negative Sampling
- Hierarchical Softmax
- Subsampling frequent words
- Embedding matrix

#### 2. GloVe
**GloVe** stands for *Global Vectors for Word Representation*.
- Uses global word co-occurrence statistics.
- Learns word vectors from relationships between words across a corpus.
- Combines information from local context and global co-occurrence patterns.

#### 3. FastText
FastText extends word representation by considering character n-grams.
- Represents words using subword information.
- Can generate useful representations for some previously unseen words.
- Particularly useful for morphologically rich languages.

### B. Contextual Word Embeddings

Contextual embeddings generate token representations based on surrounding context. The same word can have different representations depending on how it is used.

**Examples:**
- ELMo
- BERT
- GPT-style Transformer models

In the sentences:
- *I deposited money in the **bank**.*
- *I sat near the river **bank**.*

Contextual models can produce different representations for *"bank"* based on the surrounding words.

### Static vs Contextual Embeddings

| Property | Static | Contextual |
| :--- | :--- | :--- |
| **Representation** | Fixed per word | Depends on context |
| **Context awareness** | Limited | Yes |
| **Examples** | Word2Vec, GloVe, FastText | ELMo, BERT, GPT |
| **Polysemy handling** | Limited | Better context-sensitive handling |
| **Computation** | Generally simpler | Generally more computationally expensive |

---

## 6. What Is an Embedding Layer?

An Embedding Layer is a trainable neural-network layer that converts discrete token IDs into dense, continuous numerical vectors. It is commonly used as an input layer in NLP neural networks.

### Why Do We Need an Embedding Layer?
Neural networks require numerical input. Instead of manually creating a vector for every word, an Embedding Layer learns a vector representation for each token during training. It provides:
- Dense numerical representations.
- Trainable token representations.
- A compact alternative to large One-Hot vectors.
- An input representation for downstream neural-network layers.

---

## 7. Embedding Layer Architecture

An Embedding Layer maintains a trainable matrix called the **Embedding Matrix**.

Suppose:
- Vocabulary size = `10,000`
- Embedding dimension = `100`

The embedding matrix shape is `10,000 × 100`. Mathematically:

$$E \in \mathbb{R}^{V \times D}$$

Where:
- $E$ = Embedding Matrix
- $V$ = Vocabulary Size
- $D$ = Embedding Dimension

Each row represents the embedding vector associated with one token ID *(illustrative values)*:

| Token ID | Embedding Vector |
| :---: | :--- |
| `0` | `[0.12, 0.45, 0.78]` |
| `1` | `[0.23, 0.67, 0.31]` |
| `2` | `[0.81, 0.22, 0.56]` |
| `3` | `[0.42, 0.19, 0.73]` |

---

## 8. How Does an Embedding Layer Work?

1. **Tokenization:** Convert text into tokens.
   - Input: `"I love machine learning"`
   - Tokens: `["I", "love", "machine", "learning"]`

2. **Assign Token IDs:** Each token receives a unique integer ID based on the vocabulary *(illustrative)*.
   - `I` → `1`, `love` → `2`, `machine` → `3`, `learning` → `4`

3. **Pass Token IDs to the Embedding Layer:**
   ```python
   [1, 2, 3, 4]
   ```

4. **Embedding Lookup:** The layer retrieves the corresponding rows from the embedding matrix.
   - Token ID `2` → Row `2` → `[0.23, 0.67, 0.31]`
   - *Note:* This is essentially a row lookup, not a multiplication of the token ID by the entire embedding matrix.

5. **Produce Dense Vectors:** The layer returns one dense vector for each input token, ready for subsequent layers.
   ```python
   [
     [0.12, 0.45, 0.78],
     [0.23, 0.67, 0.31],
     [0.81, 0.22, 0.56],
     [0.42, 0.19, 0.73]
   ]
   ```

---

## 9. How Does an Embedding Layer Learn?

An Embedding Layer contains trainable parameters. Initially, its vectors are generally initialized with small random values (unless pretrained weights or another initializer are supplied).

During training:
1. Input token IDs are passed to the Embedding Layer.
2. The layer retrieves the corresponding embedding vectors.
3. Subsequent layers process those vectors.
4. The model produces predictions.
5. A loss function calculates prediction error.
6. Backpropagation calculates gradients.
7. The optimizer updates the relevant embedding parameters along with other trainable model parameters.

Over repeated training steps, the embedding vectors become useful for the task being learned.

> **Important:** The embedding layer does not automatically understand word meanings. It learns representations through the training objective and available data.

---

## 10. Embedding Layer vs Word2Vec

| Property | Word2Vec | Embedding Layer |
| :--- | :--- | :--- |
| **Type** | Word representation learning method | Neural-network layer |
| **Purpose** | Learn word vectors from context | Map token IDs to trainable vectors |
| **Training** | CBOW or Skip-gram objectives | Learns through the model's training objective |
| **Usage** | Can be trained separately | Used inside a neural network |
| **Output** | Word embeddings | Dense token vectors |

A Word2Vec model can provide pretrained vectors to initialize or be used alongside an embedding layer, depending on the architecture and implementation.

---

## 11. TensorFlow Embedding Layer

TensorFlow provides `tf.keras.layers.Embedding` for converting integer token IDs into dense vectors.

### Syntax

```python
tf.keras.layers.Embedding(
    input_dim,   # Size of the vocabulary (number of possible integer token IDs)
    output_dim   # Dimension of each embedding vector
)
```

### Example

```python
import tensorflow as tf

embedding_layer = tf.keras.layers.Embedding(
    input_dim=10000,
    output_dim=100
)

input_data = tf.constant([[1, 2, 3, 4]])
output = embedding_layer(input_data)

print(output.shape)
```

**Expected Output:**
```text
(1, 4, 100)
```
- `1` = Batch size
- `4` = Number of input tokens
- `100` = Embedding dimension

The embedding matrix contains $10,000 \times 100 = 1,000,000$ trainable parameters.

---

## 12. Input Shape and Output Shape

Suppose:
- Batch size = `32`
- Sequence length = `50`
- Vocabulary size = `10,000`
- Embedding dimension = `128`

| Tensor | Shape | Meaning |
| :--- | :--- | :--- |
| **Input** | `(32, 50)` | 32 sequences, 50 token positions each |
| **Output** | `(32, 50, 128)` | Each token represented by 128 numerical values |

**General Rule:**
- **Input shape:** `(Batch Size, Sequence Length)`
- **Output shape:** `(Batch Size, Sequence Length, Embedding Dimension)`

---

## 13. Padding and Masking

Padding makes sequences in a batch the same length by adding special padding token IDs (e.g., `0`).

```text
Sentence 1: [1, 2, 3]
Sentence 2: [4, 5]      ──► After padding: [4, 5, 0]
```

In TensorFlow, set `mask_zero=True` to generate a mask for token ID `0`:

```python
tf.keras.layers.Embedding(
    input_dim=10000,
    output_dim=128,
    mask_zero=True
)
```

Mask-aware downstream layers can use this mask to avoid treating padding positions as meaningful input.

> **Note:** The mask does not automatically guarantee that every custom downstream operation ignores padding. Mask propagation and handling depend on the layers used.

---

## 14. Pretrained vs Trainable Embeddings

**Trainable Embeddings**
- Initialized randomly or using a chosen initializer.
- Learned during the current model's training.
- Adapted to the target task.

**Pretrained Embeddings**
- Learned previously using another training process or dataset (e.g., Word2Vec, GloVe, FastText).
- Can be reused to initialize embeddings for a downstream task in two ways:
  - **Frozen:** Embedding weights are *not* updated during downstream training.
  - **Fine-tuned:** Embedding weights *are* updated during downstream training.

---

## 15. Word Embeddings in Transformers

A simplified Transformer input pipeline:

```mermaid
flowchart TD
    A[Input Text] --> B[Tokenization]
    B --> C[Token IDs]
    C --> D[Token Embeddings]
    D --> E[Add Positional Information]
    E --> F[Transformer Encoder / Decoder]
    F --> G[Contextual Representations]
    G --> H[Downstream Task / Output Layer]
```

> **Important distinction:** The initial token embedding is not necessarily contextual. Transformer attention layers subsequently mix information across tokens to create context-dependent representations. Different Transformer architectures may implement positional information differently.

---

## 16. Advantages of Embedding Layers

1. Convert discrete token IDs into dense vectors.
2. Reduce the dimensionality compared with One-Hot representations.
3. Provide trainable input representations.
4. Can learn task-specific features.
5. Integrate naturally with RNNs, LSTMs, GRUs, and Transformers.
6. Can use pretrained embedding weights.

---

## 17. Limitations of Embedding Layers

1. Randomly initialized embeddings need sufficient training to learn useful representations.
2. Small datasets may not provide enough information to learn high-quality embeddings.
3. Static embedding tables assign one vector per token ID and do not inherently represent different meanings in different contexts.
4. Vocabulary-based models require an approach for unknown or out-of-vocabulary tokens.
5. Embedding tables can consume significant memory when vocabulary size or embedding dimension is large.
6. Learned representations can reflect biases present in training data.

---

## 18. Important Interview Questions

| # | Question | Answer |
| :---: | :--- | :--- |
| **Q1** | What are Word Embeddings? | Dense, low-dimensional numerical vector representations of words that can capture learned semantic and syntactic relationships. |
| **Q2** | Why are Word Embeddings better than One-Hot Encoding? | They provide dense, lower-dimensional representations and can learn meaningful relationships between words. |
| **Q3** | What is an Embedding Layer? | A trainable neural-network layer that maps discrete token IDs to dense numerical vectors. |
| **Q4** | What is an Embedding Matrix? | A matrix containing one embedding vector for each token ID in the vocabulary. |
| **Q5** | What is Embedding Dimension? | The number of numerical values used to represent each token. |
| **Q6** | How does an Embedding Layer learn? | Through backpropagation and optimizer updates based on the model's training objective. |
| **Q7** | What is the difference between static and contextual embeddings? | Static embeddings provide a fixed vector per word, while contextual embeddings depend on surrounding tokens. |
| **Q8** | What is the difference between Word2Vec and an Embedding Layer? | Word2Vec is a method for learning word vectors, whereas an Embedding Layer is a neural-network component that maps token IDs to vectors. |
| **Q9** | What is the output shape of an Embedding Layer? | For input shape `(Batch Size, Sequence Length)`, the output shape is `(Batch Size, Sequence Length, Embedding Dimension)`. |
| **Q10** | Why is an Embedding Layer used before an LSTM? | It converts integer token IDs into dense numerical vectors that can be processed by the LSTM. |

---

## 19. Key Takeaways

- Text must be converted into numerical representations before being processed by neural networks.
- Word Embeddings represent words as dense numerical vectors.
- Static embeddings include Word2Vec, GloVe, and FastText.
- Contextual embeddings include ELMo and Transformer-based representations such as BERT.
- An Embedding Layer maintains a trainable embedding matrix where token IDs retrieve their corresponding embedding vectors.
- Embedding vectors can be learned through backpropagation.
- Embedding layers are widely used in RNNs, LSTMs, GRUs, and Transformers.
- Transformer attention layers produce context-dependent representations from token representations.

**Final Learning Connection:**
```text
NLP Fundamentals → Text Representation → Word Embeddings → Embedding Layers → RNN / LSTM / GRU → Attention → Transformers → LLMs
```