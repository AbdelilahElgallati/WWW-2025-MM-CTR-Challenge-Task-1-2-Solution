# WWW 2025 MM-CTR Challenge: Task 1&2 Solution

## Competition Overview

The WWW 2025 Multimodal Click-Through Rate (MM-CTR) Challenge focuses on predicting user click behavior in short video recommendation systems. This solution addresses **Task 1&2**: a cascaded optimization approach combining multimodal embedding extraction with CTR prediction.

**Competition Link:** https://www.codabench.org/competitions/5372/

---

## Solution Architecture

### High-Level Architecture

```mermaid
flowchart TB
    subgraph Input["Input Data"]
        A1[Item Images<br/>91,718 items]
        A2[Item Text<br/>Titles/Features]
        A3[User-Item<br/>Interactions]
    end
    
    subgraph Task1["Task 1: Multimodal Embedding Extraction"]
        B1[CLIP Model<br/>openai/clip-vit-base-patch32]
        B2[Image Encoder<br/>512D]
        B3[Text Encoder<br/>512D]
        B4[Projection Layer<br/>512D → 128D]
        B5[Fusion & Normalization<br/>Averaged Embeddings]
    end
    
    subgraph Task2["Task 2: CTR Prediction Model"]
        C1[Embedding Layers<br/>Categorical Features]
        C2[Transformer Layers<br/>2 layers, 8 heads]
        C3[Deep Cross Network<br/>DCN, 3 layers]
        C4[Deep Neural Network<br/>512→256→128]
        C5[Final Prediction<br/>Sigmoid Output]
    end
    
    subgraph Output["Output"]
        D1[128D Item Embeddings<br/>Task 1]
        D2[CTR Predictions<br/>Task 1&2]
    end
    
    A1 --> B2
    A2 --> B3
    B2 --> B4
    B3 --> B4
    B4 --> B5
    B5 --> D1
    
    D1 --> C1
    A3 --> C1
    C1 --> C2
    C2 --> C3
    C2 --> C4
    C3 --> D2
    C4 --> D2
    
    style Task1 fill:#e1f5ff
    style Task2 fill:#fff3e0
    style Input fill:#f3f3f3
    style Output fill:#e8f5e9
```

---

## Detailed Approach

### Task 1: Multimodal Embedding Extraction

**Objective:** Extract fixed-size (128D) multimodal embeddings that capture both visual and textual information from items.

#### Components:

1. **CLIP Model (Vision-Language Pre-training)**
   - Base Model: `openai/clip-vit-base-patch32`
   - Output Dimension: 512D (standard CLIP embedding)
   - Pre-trained on 400M image-text pairs

2. **Image Processing Pipeline**
   ```
   Item Image → CLIP Image Encoder → 512D Vector → Projection → 128D
   ```
   - Processes 91,717 item images
   - Batch processing (32 items/batch) for GPU efficiency
   - Multi-GPU support via DataParallel

3. **Text Processing Pipeline**
   ```
   Item Title/Text → CLIP Text Encoder → 512D Vector → Projection → 128D
   ```
   - Tokenization with 77-token limit
   - Handles missing text gracefully

4. **Fusion Strategy**
   ```python
   if image_embedding exists AND text_embedding exists:
       combined = (image_emb + text_emb) / 2.0
       normalized = L2_normalize(combined)
   elif only one exists:
       use available embedding
   else:
       zero vector (fallback)
   ```

5. **Dimensionality Reduction**
   - Linear projection layer: 512D → 128D
   - Xavier initialization for stable training
   - L2 normalization for embedding space uniformity

#### Key Optimizations:
- **Multi-GPU Processing:** Utilizes 2 GPUs via DataParallel
- **Batch Processing:** 32 items per batch to balance speed and memory
- **Incremental Garbage Collection:** Every 10 batches to prevent OOM errors

---

### Task 2: CTR Prediction Model

**Objective:** Predict click probability using both categorical features and the 128D embeddings from Task 1.

#### Architecture Components:

1. **Input Features**
   - **Categorical:** user_id, item_id, likes_level, views_level
   - **Multimodal:** 128D embeddings from Task 1
   - Total embedding dimension: 64 × 4 + 128 = 384D

2. **Embedding Layer**
   ```python
   - user_id: 1,000,001 unique values → 64D
   - item_id: 82,573 unique values → 64D
   - likes_level: 11 levels → 64D
   - views_level: 11 levels → 64D
   - item_embedding: 128D (from Task 1)
   ```

3. **Transformer Module**
   - **Purpose:** Capture sequential and contextual relationships
   - **Architecture:** 2 layers, 8 attention heads
   - **Process:** 384D → 256D (4 × 64D projection)
   - Multi-head self-attention with residual connections

4. **Deep Cross Network (DCN)**
   - **Purpose:** Explicit feature crossing at each layer
   - **Layers:** 3 cross layers
   - **Operation:** `x_l+1 = x_0 * w_l^T x_l + x_l`
   - Captures high-order feature interactions efficiently

5. **Deep Neural Network**
   - **Architecture:** 512 → 256 → 128 with BatchNorm + ReLU + Dropout
   - **Purpose:** Learn implicit feature representations
   - **Regularization:** Dropout (0.1) to prevent overfitting

6. **Fusion & Prediction**
   ```
   Cross Output + Deep Output → Concatenation → Linear → Sigmoid → CTR
   ```

#### Training Configuration:
- **Optimizer:** Adam (lr=1e-3)
- **Loss:** Binary Cross-Entropy
- **Batch Size:** 2048
- **Epochs:** 10 with early stopping (patience=3)
- **Scheduler:** ReduceLROnPlateau (factor=0.5, patience=2)
- **Gradient Clipping:** Max norm = 1.0

---

## Implementation Details

### Data Processing Pipeline

```mermaid
flowchart LR
    A[Raw Data] --> B[Load Parquet Files]
    B --> C[Merge Item Embeddings]
    C --> D[Build Vocabulary]
    D --> E[Encode Features]
    E --> F[Create DataLoaders]
    F --> G[Training/Validation]
    
    style A fill:#f9f9f9
    style G fill:#e8f5e9
```

### Training Statistics

| Metric             | Value         |
|--------------------|---------------|
| Training Samples   | 3,600,000     |
| Validation Samples | 10,000        |
| Test Samples       | 379,142       |
| Total Items        | 91,718        |
| Items with Images  | 91,717 (100%) |
| Items with Text    | 91,717 (100%) |
| Valid Embeddings   | 91,717 (100%) |

### Model Performance

- **Best Validation AUC:** 0.9495 (94.95%)
- **Validation LogLoss:** 0.8847
- **Training Time:** ~50 minutes on 2× Tesla T4 GPUs
- **Embedding Extraction Time:** ~35 minutes

---

## Key Technical Innovations

### 1. **Cascaded Architecture**
- Task 1 and Task 2 are completely separate models
- No joint training (as per competition rules)
- Embeddings from Task 1 serve as input features for Task 2

### 2. **Multimodal Fusion**
- Simple averaging strategy proves effective
- Handles missing modalities gracefully
- L2 normalization ensures embedding space consistency

### 3. **Hybrid CTR Model**
- Combines explicit (DCN) and implicit (DNN) feature learning
- Transformer captures sequential patterns
- Multi-scale feature representation

### 4. **Efficient GPU Utilization**
- DataParallel for multi-GPU training
- Batch processing with memory management
- Periodic garbage collection prevents OOM

---

## Results Summary

### Task 1: Embedding Quality
- **Coverage:** 100% of items have valid embeddings
- **Dimensionality:** 128D (compressed from 512D CLIP)
- **Normalization:** L2-normalized for similarity search

### Task 2: CTR Prediction
- **AUC Score:** 0.9495 (excellent discrimination)
- **Convergence:** 7 epochs (early stopping at epoch 10)
- **Generalization:** Stable validation performance

---

## Code Structure

```
├── Task 1: MultimodalEmbeddingExtractor
│   ├── CLIP Model Loading
│   ├── Batch Image/Text Processing
│   ├── Projection & Normalization
│   └── Embedding Storage
│
├── Task 2: CTR Model
│   ├── CTRDataset (Data Loading)
│   ├── Task2_CTR_Model
│   │   ├── Embedding Layers
│   │   ├── TransformerLayer
│   │   ├── CrossNet (DCN)
│   │   ├── Deep Network
│   │   └── Prediction Head
│   └── Task2_Trainer
│       ├── Training Loop
│       ├── Validation
│       └── Model Checkpointing
│
└── Main Pipeline
    ├── Load & Merge Data
    ├── Extract Embeddings (Task 1)
    ├── Train CTR Model (Task 2)
    └── Generate Predictions
```

---

## Dependencies

- **Core:** PyTorch, Transformers (HuggingFace)
- **Data:** Pandas, NumPy
- **Vision:** Pillow (PIL)
- **Utilities:** tqdm, scikit-learn

---

## Submission Format

```csv
ID,Task1,Task2,Task1&2
0,0,0,0.008578
1,0,0,1.000000
2,0,0,0.000707
...
```

- **Task1 & Task2 columns:** Set to 0 (not used in combined task)
- **Task1&2 column:** Final CTR prediction probabilities

---

## Conclusion

This solution successfully combines state-of-the-art multimodal representation learning (CLIP) with sophisticated CTR prediction techniques (Transformers + DCN + DNN). The cascaded approach respects competition constraints while achieving strong performance (94.95% AUC) through effective feature engineering and model architecture design.

The key strengths are:
1. **Robust multimodal embeddings** that capture visual and textual semantics
2. **Powerful CTR model** that combines multiple interaction modeling techniques
3. **Efficient implementation** that leverages multi-GPU processing
4. **Strong generalization** with early stopping and regularization

---

**Author:** Abdelilah Elgallati
**Date:** December 2024  
**Competition:** WWW 2025 MM-CTR Challenge