# NLP Fundamentals – Quick Revision Notes

## 1. NLP (Natural Language Processing)
A branch of Artificial Intelligence that enables computers to understand, process, and interpret human languages.

## 2. Basic Terminology
- **Corpus:** Collection of text documents.
- **Document:** Individual piece of text within a corpus.
- **Word:** Individual linguistic unit in text.
- **Vocabulary:** Collection of unique words in a corpus.

## 3. Tokenization
The process of breaking text into smaller units called tokens.

**Types:**
- Word Tokenization
- Character Tokenization
- Subword Tokenization

## 4. Stemming
Reduces words to their root stems by removing prefixes or suffixes. The resulting stem may not be a valid dictionary word.

**Algorithms:**
- Porter Stemmer
- RegexpStemmer
- Snowball Stemmer

## 5. Lemmatization
Converts words into their meaningful dictionary form (lemma) using vocabulary and grammatical information.

## 6. Stopword Removal
Removes commonly occurring words that contribute little to a specific NLP task.

**Note:** Stopword removal should not be applied blindly because it can change sentence meaning.

## 7. POS Tagging (Parts of Speech)
Identifies the grammatical category of each word in a sentence.

**Common Categories:**
- Noun
- Verb
- Adjective
- Adverb
- Pronoun
- Determiner
- Preposition
- Conjunction

## 8. NER (Named Entity Recognition)
Identifies and classifies named entities in text.

**Common Entity Types:**
- PERSON – Person
- ORG – Organization
- GPE – Country, city, or state
- LOC – Location
- DATE – Date
- TIME – Time
- MONEY – Monetary value
- PERCENT – Percentage
- FAC – Facility
- PRODUCT – Product
- EVENT – Event
- NORP – Nationality, religious, or political group

## 9. NLP Libraries

**NLTK (Natural Language Toolkit)**
- Primarily used for NLP learning, research, and experimentation.
- Provides tools for traditional NLP techniques.

**spaCy**
- Designed for fast and practical NLP applications.
- Provides efficient NLP processing pipelines.

## 10. Stemming vs Lemmatization

| Stemming | Lemmatization |
|---|---|
| Rule-based word reduction | Dictionary-based word reduction |
| May produce invalid words | Produces meaningful dictionary forms |
| Generally faster | Generally slower |

---

# Text Representation

## 11. Feature Extraction
The process of converting raw data, such as text, into numerical features that machine-learning algorithms can process.

**Scikit-learn tools:**
- CountVectorizer
- TfidfVectorizer
- DictVectorizer
- HashingVectorizer

## 12. One-Hot Encoding (OHE)
Converts each unique word or category into a binary vector containing one `1` and the remaining values as `0`.

**Advantages:**
- Simple to understand and implement.
- Converts categorical data into numerical form.
- Does not create an artificial ranking between categories.

**Disadvantages:**
- Creates large vectors for large vocabularies.
- Produces sparse representations.
- Does not capture semantic relationships between words.

## 13. Bag of Words (BoW)
Converts text into numerical vectors based on the frequency (count) of each vocabulary word in a document.

**Key Characteristics:**
- Counts word occurrences.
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

**Scikit-learn:** `CountVectorizer`

## 14. N-Grams
Continuous sequences of N words extracted from text to capture local word relationships and limited word order.

**Types:**
- Unigram – Single word
- Bigram – Two consecutive words
- Trigram – Three consecutive words
- Four-gram – Four consecutive words

**Advantages:**
- Captures relationships between neighbouring words.
- Preserves limited word-order information.
- Useful for traditional NLP tasks.

**Disadvantages:**
- Vocabulary size increases rapidly.
- Produces sparse, high-dimensional vectors.
- Cannot capture long-range context effectively.

**Scikit-learn:** `CountVectorizer(ngram_range=(1, 2))`

## 15. TF-IDF (Term Frequency–Inverse Document Frequency)
A text representation technique that assigns numerical weights to words based on their importance in a document relative to the entire collection of documents.

**Components:**

- **TF (Term Frequency):** Measures how frequently a word appears in a document.
- **IDF (Inverse Document Frequency):** Reduces the weight of words appearing in many documents.

**Formula:**

TF-IDF = TF × IDF

**Advantages:**
- Identifies important words in documents.
- Reduces the influence of commonly occurring terms.
- Useful for document retrieval and text classification.

**Disadvantages:**
- Does not understand semantic meaning.
- Ignores word order and context.
- Produces sparse, high-dimensional vectors.
- Cannot effectively understand synonyms.

**Scikit-learn:** `TfidfVectorizer`

## 16. BoW vs TF-IDF

| Bag of Words | TF-IDF |
|---|---|
| Counts word occurrences | Calculates word importance |
| Uses frequency counts | Uses weighted scores |
| Common words can have high counts | Common terms across documents receive lower IDF |
| Does not consider document rarity | Considers document frequency |

## 17. Key Comparisons

| Technique | Main Purpose |
|---|---|
| One-Hot Encoding | Binary representation of individual categories or words |
| Bag of Words | Word-frequency representation |
| N-Grams | Representation of consecutive word sequences |
| TF-IDF | Word-importance representation |

---