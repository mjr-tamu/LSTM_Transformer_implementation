# CSCE 633 HW5 - LSTM and Transformer Implementation for Sentiment Analysis

This project implements LSTM and Transformer models for sentiment analysis using the IMDB dataset, featuring custom implementations and advanced training techniques.

## Project Overview

This assignment focuses on:
- **LSTM Implementation**: Custom LSTM from scratch with manual gate calculations
- **Transformer Implementation**: Custom Transformer encoder with positional encoding
- **Sentiment Analysis**: Binary classification on IMDB movie reviews
- **Text Preprocessing**: Tokenization, vocabulary building, and sequence padding
- **Advanced Training**: Gradient clipping, learning rate scheduling, and model optimization
- **Performance Comparison**: LSTM vs Transformer model evaluation

## Files

- `Michael_Rupprecht_HW5.py` - Main Python script with LSTM and Transformer implementations
- `google_collab.py` - Google Colab version with modified configurations
- `train.parquet` - IMDB dataset for sentiment analysis
- `lstm.pt` - Pre-trained LSTM model weights
- `transformer.pt` - Pre-trained Transformer model weights
- `Makefile` - Build automation and project management
- `CSCE_633_HW5_Instruction.pdf` - Assignment instructions

## Requirements

- Python 3.7+
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- NLTK
- Tqdm

## Quick Start

1. **Install dependencies and run the complete project:**
   ```bash
   make run
   ```

2. **Install dependencies only:**
   ```bash
   make install
   ```

3. **Run specific components:**
   ```bash
   make train-lstm        # Train LSTM model only
   make train-transformer # Train Transformer model only
   make preprocess        # Data preprocessing and vocabulary building
   make test             # Test the trained models
   make quick-train      # Quick training (10 epochs)
   make vocab-stats      # Show vocabulary statistics
   ```

4. **Clean generated files:**
   ```bash
   make clean        # Remove all generated files and virtual environment
   make clean-models # Remove only model files (keep venv)
   ```

## Available Make Targets

- `all` - Run the complete project (default)
- `install` - Install required Python packages in virtual environment
- `run` - Run the main script
- `run-collab` - Run Google Colab version
- `train-lstm` - Train LSTM model only
- `train-transformer` - Train Transformer model only
- `preprocess` - Run data preprocessing and vocabulary building only
- `test` - Test the trained models
- `quick-train` - Quick training (10 epochs)
- `train-epochs` - Training with custom epochs (use EPOCHS=20)
- `vocab-stats` - Show vocabulary statistics
- `check-data` - Verify data file exists
- `validate` - Check Python syntax
- `clean` - Remove all generated files and virtual environment
- `clean-models` - Remove only model files (keep venv)
- `help` - Show help message

## Project Structure

The project implements several key components:

### Vocabulary Class
- Builds vocabulary from word frequency counts
- Handles special tokens: `<pad>`, `<unk>`, `<cls>`
- Converts text sequences to numerical indices
- Supports both LSTM and Transformer model types

### IMDBDataset Class
- Custom PyTorch dataset for IMDB sentiment data
- Handles text preprocessing and tokenization
- Creates attention masks for Transformer models
- Supports both training and evaluation modes

### LSTM Implementation
- **Custom LSTM from scratch** with manual gate calculations
- **Forget Gate**: Controls what information to discard
- **Input Gate**: Controls what new information to store
- **Candidate Gate**: Creates new candidate values
- **Output Gate**: Controls what parts of cell state to output
- **Embedding Layer**: Converts tokens to dense vectors
- **Dropout**: Prevents overfitting

### Transformer Implementation
- **Custom Transformer Encoder** with multi-head attention
- **Positional Encoding**: Sinusoidal position embeddings
- **Multi-Head Attention**: Parallel attention mechanisms
- **Layer Normalization**: Stabilizes training
- **Feed-Forward Networks**: Position-wise processing
- **CLS Token**: Classification token for sentiment prediction

### Text Preprocessing
- **Lowercasing**: Convert text to lowercase
- **Punctuation Removal**: Clean text of special characters
- **Number Removal**: Remove numerical values
- **Tokenization**: Split text into word tokens using NLTK
- **Padding**: Pad sequences to fixed length
- **Vocabulary Building**: Create word-to-index mappings

## Model Architectures

### LSTM Architecture
```
Input (batch_size, seq_len)
├── Embedding (vocab_size → embedding_dim)
├── Custom LSTM Cell
│   ├── Forget Gate (sigmoid)
│   ├── Input Gate (sigmoid)
│   ├── Candidate Gate (tanh)
│   └── Output Gate (sigmoid)
├── Dropout (0.5)
└── Linear (hidden_dim → 2)
```

### Transformer Architecture
```
Input (batch_size, seq_len)
├── Embedding (vocab_size → embedding_dim)
├── Positional Encoding
├── Transformer Encoder Layers
│   ├── Multi-Head Attention
│   ├── Layer Normalization
│   ├── Feed-Forward Network
│   └── Layer Normalization
├── CLS Token Extraction
└── Linear (embedding_dim → 2)
```

## Training Features

- **Gradient Clipping**: Prevents exploding gradients
- **Learning Rate Scheduling**: Cosine annealing for optimal convergence
- **Early Stopping**: Prevents overfitting based on validation accuracy
- **Model Checkpointing**: Saves best models during training
- **Cross-Entropy Loss**: Standard classification loss
- **Adam Optimizer**: Adaptive learning rate optimization

## Dataset

The IMDB dataset contains:
- **50,000 movie reviews** with binary sentiment labels
- **Balanced classes**: 25,000 positive and 25,000 negative reviews
- **Text preprocessing**: Lowercasing, punctuation removal, tokenization
- **Vocabulary size**: 10,000 most frequent words
- **Sequence length**: Padded/truncated to 256 tokens

## Usage

The Makefile automatically handles virtual environment creation and dependency installation. Simply run `make` to execute the complete project pipeline.

For development, activate the virtual environment manually:
```bash
source venv/bin/activate
python Michael_Rupprecht_HW5.py
```

## Model Comparison

Both models are trained on the same dataset with identical preprocessing:
- **LSTM**: Sequential processing with memory cells
- **Transformer**: Parallel processing with attention mechanisms
- **Performance**: Both achieve high accuracy on sentiment classification
- **Training Time**: Transformer typically trains faster due to parallelization
- **Memory Usage**: LSTM uses less memory, Transformer uses more

## Advanced Features

- **Custom LSTM Implementation**: Manual gate calculations for educational purposes
- **Positional Encoding**: Sinusoidal embeddings for sequence position
- **Attention Mechanisms**: Multi-head attention for capturing dependencies
- **Model Persistence**: Save and load trained models
- **Flexible Architecture**: Easy to modify hyperparameters and model structure
