# NLP Fundamentals – Complete Learning & Revision Notes

# Part 1: NLP Fundamentals

## 1. Natural Language Processing (NLP)

Natural Language Processing is a branch of Artificial Intelligence that enables computers to process, understand, interpret, and generate human language.

**Applications:**
- Chatbots and virtual assistants
- Machine translation
- Sentiment analysis
- Text classification
- Search engines
- Named Entity Recognition
- Question answering systems

## 2. Basic NLP Terminology

| Term | Meaning |
|---|---|
| Corpus | Collection of text documents |
| Document | Individual piece of text within a corpus |
| Sentence | Group of words expressing an idea |
| Token | Individual unit produced during tokenization |
| Word | Linguistic unit in text |
| Vocabulary | Collection of unique tokens in a corpus |

**Example:** A corpus may contain multiple documents, each containing sentences, which are divided into tokens.

## 3. Tokenization

Tokenization is the process of breaking text into smaller units called tokens.

**Types:**

1. **Word Tokenization:** Divides text into individual words.
2. **Character Tokenization:** Divides text into individual characters.
3. **Subword Tokenization:** Divides words into smaller meaningful units or subword pieces.

**Importance:**
- Converts raw text into manageable units.
- Helps build vocabulary.
- Acts as an important preprocessing step for NLP models.

## 4. Stemming

Stemming reduces words to their root stems by removing prefixes or suffixes using predefined rules.

The resulting stem may not be a valid dictionary word.

**Algorithms:**
- Porter Stemmer
- RegexpStemmer
- Snowball Stemmer

**Example:** Playing, played, plays may be reduced to a common stem such as `play`.

## 5. Lemmatization

Lemmatization converts words into their meaningful dictionary form, called a lemma, using vocabulary and grammatical information.

**Examples:**
- Running → Run
- Better → Good (depending on grammatical context)
- Studies → Study

**Important:** Lemmatization can use Part-of-Speech information to determine the correct base form.

## 6. Stopword Removal

Stopwords are commonly occurring words that may contribute little to a particular NLP task.

Examples include: the, is, am, are, an, a, and, in.

Stopword removal eliminates selected stopwords to reduce unnecessary text features.

**Advantages:**
- Reduces text size.
- Can reduce vocabulary size.
- May improve efficiency for some NLP tasks.

**Limitation:** Stopword removal should not be applied blindly because words such as "not" can change sentence meaning.

## 7. POS Tagging (Parts of Speech)

POS tagging identifies the grammatical category of each word in a sentence.

**Common categories:**

| Tag | Meaning |
|---|---|
| Noun | Person, place, thing or idea |
| Verb | Action or state |
| Adjective | Describes a noun |
| Adverb | Modifies a verb, adjective or another adverb |
| Pronoun | Replaces a noun |
| Determiner | Introduces or specifies a noun |
| Preposition | Expresses relationships between words |
| Conjunction | Connects words or clauses |

**Purpose:** Helps understand grammatical structure and supports tasks such as lemmatization and information extraction.

## 8. NER (Named Entity Recognition)

NER identifies and classifies named entities in text.

**Common entity types:**

| Entity | Meaning |
|---|---|
| PERSON | Person's name |
| ORG | Organization |
| GPE | Geopolitical entity, such as country, city or state |
| LOC | Location |
| DATE | Date |
| TIME | Time |
| MONEY | Monetary value |
| PERCENT | Percentage |
| FAC | Facility |
| PRODUCT | Product |
| EVENT | Event |
| NORP | Nationality, religious or political group |

**Example:** In "Google opened an office in Hyderabad", Google is an organization and Hyderabad is a geopolitical entity.

## 9. NLP Libraries

### NLTK (Natural Language Toolkit)

- Primarily used for NLP learning, research and experimentation.
- Provides tools for traditional NLP techniques.
- Useful for tokenization, stemming, lemmatization and linguistic analysis.

### spaCy

- Designed for fast and practical NLP applications.
- Provides efficient NLP processing pipelines.
- Supports POS tagging, NER, dependency parsing and more.

## 10. Stemming vs Lemmatization

| Stemming | Lemmatization |
|---|---|
| Uses rule-based word reduction | Uses vocabulary and linguistic information |
| May produce invalid words | Produces meaningful dictionary forms |
| Generally faster | Generally more computationally involved |
| May not consider grammatical context | Can consider grammatical context |

---

# Part 2: Text Representation and Feature Extraction

## 11. Feature Extraction

Feature extraction converts raw data, such as text, into numerical features that machine learning algorithms can process.

Computers cannot directly perform mathematical operations on raw human language in the same way they process numerical data. Text representation converts it into numerical form.

**Scikit-learn tools:**
- CountVectorizer
- TfidfVectorizer
- DictVectorizer
- HashingVectorizer

## 12. One-Hot Encoding (OHE)

One-Hot Encoding represents each unique word or category using a binary vector containing one `1` and the remaining values as `0`.

**Example:**

Vocabulary: Cat, Dog, Fish

| Word | Vector |
|---|---|
| Cat | [1, 0, 0] |
| Dog | [0, 1, 0] |
| Fish | [0, 0, 1] |

**Advantages:**
- Simple to understand and implement.
- Converts categorical data into numerical form.
- Does not create an artificial ranking between categories.

**Disadvantages:**
- Creates large vectors for large vocabularies.
- Produces sparse representations.
- Does not capture semantic relationships between words.
- Similar words have no inherent similarity in their representations.

## 13. Bag of Words (BoW)

Bag of Words converts text into numerical vectors based on the frequency or count of each vocabulary word in a document.

**Key characteristics:**
- Counts word occurrences.
- Uses a vocabulary built from the corpus.
- Ignores word order and grammar.
- Does not understand semantic meaning.

**Advantages:**
- Simple and easy to implement.
- Captures word frequency.
- Useful for traditional text classification.

**Disadvantages:**
- Ignores word order and context.
- Creates high-dimensional vectors.
- Produces sparse representations.
- Cannot understand semantic similarity.

**Scikit-learn:** CountVectorizer

## 14. N-Grams

N-Grams are continuous sequences of N words extracted from text to capture local word relationships and limited word-order information.

**Types:**

| Type | Meaning | Example |
|---|---|---|
| Unigram | One word | I, love, NLP |
| Bigram | Two consecutive words | I love, love NLP |
| Trigram | Three consecutive words | I love NLP |
| Four-gram | Four consecutive words | I love learning NLP |

**Advantages:**
- Captures relationships between neighbouring words.
- Preserves limited word-order information.
- Useful for traditional NLP tasks.

**Disadvantages:**
- Vocabulary size increases rapidly.
- Produces sparse, high-dimensional vectors.
- Cannot capture long-range context effectively.

## 15. TF-IDF (Term Frequency–Inverse Document Frequency)

TF-IDF is a text representation technique that assigns numerical weights to words based on their importance in a document relative to the entire collection of documents.

**Components:**

**TF (Term Frequency):**
Measures how frequently a word appears in a particular document.

**IDF (Inverse Document Frequency):**
Reduces the weight of words that appear in many documents and gives more importance to relatively rare words.

**Formula:**

TF-IDF = TF × IDF

**Advantages:**
- Identifies important words in documents.
- Reduces the influence of commonly occurring terms across documents.
- Useful for document retrieval and text classification.

**Disadvantages:**
- Does not understand semantic meaning.
- Ignores word order and context unless combined with N-Grams.
- Produces sparse, high-dimensional vectors.
- Cannot effectively understand synonyms.

**Scikit-learn:** TfidfVectorizer

## 16. Bag of Words vs TF-IDF

| Bag of Words | TF-IDF |
|---|---|
| Counts word occurrences | Calculates weighted word importance |
| Uses frequency counts | Uses frequency and document frequency |
| Frequent words can receive high counts | Common words across documents receive lower IDF |
| Does not consider document rarity | Considers how widely a word appears across documents |

## 17. Key Text Representation Comparisons

| Technique | Main Purpose |
|---|---|
| One-Hot Encoding | Binary representation of individual categories or words |
| Bag of Words | Word-frequency representation |
| N-Grams | Representation of consecutive word sequences |
| TF-IDF | Word-importance representation |

---

# Part 3: Word Embeddings

## 18. What Are Word Embeddings?

Word embeddings represent words as dense numerical vectors in a continuous vector space.

They allow machine learning models to work with numerical representations that can capture semantic and syntactic relationships between words.

**Basic idea:**

Words → Numerical vectors

Words with similar meanings or usage patterns can have similar vector representations.

**Example:** Words such as King and Queen may have related vector representations.

### Why Are Word Embeddings Needed?

Traditional representations such as One-Hot Encoding, BoW and TF-IDF have limitations:

- They do not inherently capture semantic similarity.
- They often produce high-dimensional sparse vectors.
- They cannot naturally represent relationships between similar words.

Word embeddings address these limitations by learning dense representations from data.

## 19. Types of Word Representation Techniques

There are two broad approaches.

### A. Count / Frequency-Based Methods

These represent text using word occurrence or frequency.

1. **One-Hot Encoding:** Binary representation of individual words.
2. **Bag of Words:** Word occurrence counts.
3. **TF-IDF:** Word importance scores.

### B. Learned / Dense Representations

These learn numerical representations from data.

Examples:

- Word2Vec
- GloVe
- FastText

These methods learn dense word vectors, but they differ in how they obtain those representations.

## 20. Word2Vec

Word2Vec is a neural-network-based technique that learns dense word vectors by using the surrounding context of words in a text corpus.

**Core idea:** Words appearing in similar contexts tend to have related vector representations.

### Two Word2Vec Architectures

#### A. CBOW (Continuous Bag of Words)

CBOW predicts a target word using its surrounding context words.

**Example:**

"The cat is sitting on the ___"

Context words → Predict target word.

**Key points:**
- Context words are the input.
- Target word is the output.
- Uses surrounding words to predict a missing or central word.
- Generally trains faster than Skip-gram.

#### B. Skip-gram

Skip-gram uses a target word to predict its surrounding context words.

**Example:**

Target word: "cat"

Predict nearby words such as "the", "is" and "sitting".

**Key points:**
- Target word is the input.
- Surrounding context words are the output.
- Generates training examples from target-context pairs.
- Often performs well for less frequent words when sufficient training data is available.

## 21. CBOW vs Skip-gram

| CBOW | Skip-gram |
|---|---|
| Context → Target | Target → Context |
| Predicts the central word | Predicts surrounding words |
| Generally faster to train | Can take longer to train |
| Uses surrounding context as input | Uses target word as input |

## 22. Word2Vec Embedding Matrix

Word2Vec learns an embedding matrix that stores a numerical vector for each word in its vocabulary.

**Shape:**

Vocabulary Size × Embedding Dimensions

**Example:**

- Vocabulary size = 10,000 words
- Embedding dimensions = 100

Embedding matrix shape = (10,000 × 100)

This means:
- There are 10,000 word vectors.
- Each word vector contains 100 numerical values.
- Total values = 1,000,000.

**Important distinction:**
- Vocabulary size determines how many word vectors exist.
- Embedding dimensions determine the size of each word vector.

## 23. Context Window

The context window determines how many surrounding words are considered when training Word2Vec.

**Example:**

Sentence: "The cat is sitting on the mat."

Target word: "sitting"

With a context window of 2, nearby words are considered from both sides, subject to sentence boundaries.

**Impact:**
- Smaller window: Often captures more local and syntactic relationships.
- Larger window: Can capture broader semantic relationships.

The best window size depends on the dataset and task.

## 24. Word2Vec Optimization Techniques

Training Word2Vec can be computationally expensive when the vocabulary is large.

Two commonly used techniques make training more efficient.

### A. Negative Sampling

Negative Sampling trains the model using:
- Positive examples: Actual target-context word pairs from the corpus.
- Negative examples: Randomly sampled word pairs that do not represent the observed context relationship.

Instead of calculating probabilities for every word in the vocabulary, the model learns to distinguish actual pairs from sampled negative pairs.

**Benefit:** Reduces computational cost during training.

### B. Hierarchical Softmax

Hierarchical Softmax represents the vocabulary using a binary tree.

Instead of calculating probabilities for every vocabulary word, the model calculates the probability of a target word through a path in the tree.

**Benefit:** Makes probability calculation more efficient for large vocabularies.

### C. Subsampling Frequent Words

Very frequent words such as "the", "is" and "and" may provide less useful training information.

Subsampling randomly discards some occurrences of very frequent words during training.

**Benefits:**
- Reduces unnecessary training examples.
- Improves training efficiency.
- Gives relatively more attention to informative words.

## 25. Softmax Function

Softmax converts a set of numerical scores, called logits, into probability values.

**Key properties:**
- Each probability is between 0 and 1.
- All output probabilities sum to 1.
- Higher logits generally receive higher probabilities.

**Formula:**

Softmax(zᵢ) = exp(zᵢ) / Σⱼ exp(zⱼ)

**Application in Word2Vec:**

In a full-softmax Word2Vec architecture, Softmax converts output scores into probabilities over possible vocabulary words.

**Limitation:** Calculating probabilities over a very large vocabulary can be expensive. Negative Sampling and Hierarchical Softmax provide alternatives.

## 26. Neural Network Fundamentals Behind Word2Vec

Word2Vec uses a neural-network-based learning process.

### Basic Neural Network Components

| Component | Purpose |
|---|---|
| Input Layer | Receives input features |
| Hidden Layer | Learns intermediate representations |
| Output Layer | Produces predictions |
| Weights | Learnable parameters that control connections |
| Bias | Learnable parameter that shifts a neuron's output |
| Activation Function | Introduces non-linearity |

### Forward Propagation

The process of passing input data through a neural network to generate predictions.

### Loss Function

Measures the difference between the model's prediction and the expected output.

### Backpropagation

Calculates gradients of the loss with respect to model parameters.

### Gradient Descent

Uses gradients to update model parameters in a direction that reduces the loss.

### Optimizers

Optimizers control how model parameters are updated.

Common examples:
- SGD (Stochastic Gradient Descent)
- Momentum
- Adam

**Learning flow:**

Input → Forward Propagation → Prediction → Loss Calculation → Backpropagation → Parameter Update

## 27. Average Word2Vec

Average Word2Vec creates a sentence or document representation by averaging the embeddings of its individual words.

**Process:**
1. Tokenize the sentence.
2. Retrieve the vector of each word present in the embedding vocabulary.
3. Calculate the average of those vectors.
4. Use the resulting vector as the sentence representation.

**Example:**

If every word embedding contains 300 dimensions, the average sentence embedding also contains 300 dimensions.

**Advantages:**
- Simple to implement.
- Produces a fixed-size sentence representation.
- Useful for basic similarity comparisons.

**Limitations:**
- Ignores word order.
- Gives equal importance to each included word.
- May lose important contextual information.
- Does not properly handle different meanings of the same word.

**Important:** Out-of-vocabulary words cannot contribute a pretrained Word2Vec vector unless an alternative representation is provided.

## 28. Cosine Similarity

Cosine Similarity measures the similarity between two vectors by calculating the cosine of the angle between them.

It is commonly used to compare word, sentence and document embeddings.

**Formula:**

Cosine Similarity(A, B) = (A · B) / (||A|| × ||B||)

**Interpretation:**

| Value | General Interpretation |
|---|---|
| +1 | Same direction |
| 0 | Perpendicular vectors |
| -1 | Opposite directions |

**Applications:**
- Word similarity
- Sentence similarity
- Document similarity
- Semantic search
- Retrieval in RAG systems

**Important:** A higher cosine similarity indicates that two vectors point in more similar directions. It does not automatically prove that two words have identical meanings.

---

# Part 4: Word2Vec Practical Learning – Gensim

## 29. Gensim

Gensim is a Python library used for unsupervised topic modelling and working with vector-space models, including Word2Vec.

It supports:
- Training Word2Vec models.
- CBOW and Skip-gram architectures.
- Accessing learned word vectors.
- Finding similar words.
- Calculating word similarity.
- Loading pretrained word vectors.

## 30. Training Word2Vec with a Corpus

Word2Vec learns its vocabulary and word representations from the training corpus.

**Training process:**
1. Prepare a text corpus.
2. Tokenize the text into words.
3. Build the vocabulary.
4. Generate context-based training examples.
5. Train the Word2Vec model.
6. Retrieve learned word vectors.

**Important:** The model can only learn words present in its training vocabulary.

## 31. Vocabulary and Out-of-Vocabulary (OOV) Words

**Vocabulary:** The collection of unique tokens learned by the Word2Vec model during training.

**Out-of-Vocabulary (OOV):** A word that is not present in the model's learned vocabulary.

When a word is not in the vocabulary, requesting its vector or similarity can raise a KeyError in Gensim.

### Practical Learning: KeyError

During the CBOW practical, comparing "cat" and "dog" resulted in a KeyError because the training corpus contained "cats" rather than "cat".

**Root cause:**

Word2Vec treats `cat` and `cats` as separate tokens.

It does not automatically perform:
- Stemming
- Lemmatization
- Singular-to-plural conversion
- Spelling correction

**How to handle OOV words:**
- Check whether a word exists in the model vocabulary before requesting its vector.
- Use the exact token learned during training.
- Include relevant words in the training corpus and retrain if needed.
- Apply appropriate preprocessing before training when the task requires it.

**Key takeaway:** Vocabulary coverage is important when working with word embeddings.

## 32. Word Similarity with Gensim

Gensim provides functionality to calculate cosine similarity between two words using their learned vectors.

**Example concept:**

Comparing "python" and "javascript" measures the cosine similarity between their learned vectors.

The result depends on the training corpus and the relationships learned by the model.

**Important:** A small or poorly designed corpus may not produce meaningful semantic similarities.

## 33. Limitations of Word2Vec

- Learns one fixed vector for each word.
- Cannot represent different meanings of the same word in different contexts.
- Requires sufficient training data.
- Cannot directly generate vectors for unseen words.
- Does not inherently preserve sentence word order.
- Similarity quality depends on corpus quality and training.

---

# Part 5: Important Revision Comparisons

## 34. Sparse vs Dense Representations

| Sparse Representation | Dense Representation |
|---|---|
| Most values are zero | Most values are non-zero |
| Often high-dimensional | Usually lower-dimensional |
| Examples: OHE, BoW, TF-IDF | Examples: Word2Vec, GloVe |
| Does not inherently capture semantic relationships | Can capture learned semantic relationships |

## 35. Traditional Text Representation vs Word Embeddings

| Traditional Methods | Word Embeddings |
|---|---|
| OHE, BoW, TF-IDF | Word2Vec, GloVe, FastText |
| Often sparse vectors | Dense vectors |
| Based on word identity or frequency | Learned from data |
| Limited semantic understanding | Can capture semantic relationships |

## 36. Complete NLP Learning Map

| Topic | Main Purpose |
|---|---|
| Tokenization | Break text into tokens |
| Stemming | Reduce words using rules |
| Lemmatization | Convert words to dictionary forms |
| Stopword Removal | Remove selected common words |
| POS Tagging | Identify grammatical categories |
| NER | Identify named entities |
| OHE | Binary representation |
| BoW | Word-frequency representation |
| N-Grams | Capture consecutive word sequences |
| TF-IDF | Measure word importance |
| Word Embeddings | Represent words as dense vectors |
| Word2Vec | Learn vectors using surrounding context |
| CBOW | Context predicts target |
| Skip-gram | Target predicts context |
| Negative Sampling | Efficient Word2Vec training |
| Hierarchical Softmax | Efficient vocabulary probability calculation |
| Cosine Similarity | Compare vector directions |
| Average Word2Vec | Create sentence vectors through averaging |

---

# Part 6: Key Takeaways and Next Topics

## 37. What You Should Remember

1. NLP enables computers to process and understand human language.
2. Tokenization breaks text into smaller units.
3. Stemming uses rules, whereas lemmatization uses linguistic information.
4. POS tagging identifies grammatical categories.
5. NER identifies named entities.
6. OHE, BoW and TF-IDF convert text into numerical representations.
7. N-Grams capture limited word-order information.
8. Word embeddings represent words using dense numerical vectors.
9. Word2Vec learns word representations from surrounding context.
10. CBOW predicts the target word from context words.
11. Skip-gram predicts context words from a target word.
12. Negative Sampling and Hierarchical Softmax improve training efficiency.
13. Cosine Similarity compares the direction of two vectors.
14. Average Word2Vec creates fixed-size sentence representations.
15. A Word2Vec model can only retrieve vectors for words in its vocabulary.
16. Gensim provides practical tools for training and using Word2Vec.

---