# 🧠 Model Design, Mathematics & Training Methodology

## 1. Mathematical Formulation

Transaction categorization is framed as a **multi-class classification problem**.

Given an input feature representation $\mathbf{x} \in \mathbb{R}^d$ derived from the cleaned transaction description and metadata (amount, temporal features), we learn a parameterized mapping:

$$f_\theta: \mathcal{X} \rightarrow \mathbb{R}^K$$

where $K$ is the number of distinct expense categories.

The predicted category $\hat{y}$ is chosen via the argmax of the normalized softmax probability distribution:

$$P(y = k \mid \mathbf{x}) = \frac{\exp(z_k)}{\sum_{j=1}^K \exp(z_j)}$$

where $z = f_\theta(\mathbf{x})$.

### Loss Function
Optimization minimizes the **Multinomial Cross-Entropy Loss** with class weighting $w_k$ to mitigate class imbalance:

$$\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K w_k \cdot y_{i,k} \ln\left(P(y_{i,k} = 1 \mid \mathbf{x}_i)\right) + \lambda \|\theta\|_2^2$$

where $\lambda \|\theta\|_2^2$ is the $L_2$ regularization penalty to prevent overfitting on rare merchant names.

---

## 2. Model Architecture Candidates

1. **Baseline Model: TF-IDF + Calibrated Linear Classifier (Logistic Regression / Linear SVM)**
   - **Advantages**: Fast inference (< 1ms per transaction), tiny memory footprint (< 10MB), highly explainable through feature coefficient inspection.
   - **Vectorization**: Word & Character n-grams (range: 1-3) to capture truncated merchant stems (e.g., `AMZN`, `MCDON`).

2. **Advanced Model: Ensemble Tree (LightGBM / Random Forest)**
   - Incorporates non-linear numeric signals (transaction amount, day of month, frequency) alongside dense text embeddings.

3. **Neural / Transformer Option (DistilBERT / MiniLM)**
   - Used for zero-shot or few-shot transfer learning when dealing with highly ambiguous transaction narratives.

---

## 3. Evaluation Metrics

Because financial datasets naturally suffer from class imbalance (e.g., more daily `Food & Dining` transactions than quarterly `Travel` bookings), standard accuracy is insufficient.

- **Macro-Averaged F1-Score**:
  $$\text{Macro } F_1 = \frac{1}{K} \sum_{k=1}^K F_{1, k}$$
- **Precision and Recall per Category**: Identifies specific category confusion (e.g., misclassifying Grocery as Shopping).
- **Confusion Matrix Analysis**: Visualizing systematic misclassifications.
- **Top-2 Accuracy / Confidence Thresholding**: Tracking how often the true category appears in the top-2 predictions.

---

## 4. Model Persistence and Versioning

- Artifacts (vectorizer, label encoder, trained model weights, configuration JSON) are serialized to a dedicated `models/` artifacts directory.
- Model versions adhere to semantic tags (`v1.0.0-baseline-tfidf`, etc.) containing metadata on training date, dataset hash, and validation metrics.

