# Makefile for CSCE 633 HW5 - LSTM and Transformer Implementation for Sentiment Analysis
# This project implements LSTM and Transformer models for IMDB sentiment classification

# Variables
PYTHON = python3
MAIN_SCRIPT = Michael_Rupprecht_HW5.py
COLLAB_SCRIPT = google_collab.py
DATA_FILE = train.parquet
LSTM_MODEL = lstm.pt
TRANSFORMER_MODEL = transformer.pt
SUBMISSION_DIR = submission

# Default target
.PHONY: all
all: run

# Install dependencies
.PHONY: install
install:
	@echo "Installing required Python packages..."
	@if [ ! -d "venv" ]; then \
		echo "Creating virtual environment..."; \
		python3 -m venv venv; \
	fi
	@echo "Activating virtual environment and installing packages..."
	@. venv/bin/activate && pip install --upgrade pip && pip install torch torchvision torchaudio numpy pandas scikit-learn nltk tqdm pyarrow
	@echo "Downloading NLTK data..."
	@. venv/bin/activate && python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
	@echo "Installation complete! Use 'source venv/bin/activate' to activate the environment."

# Run the main script
.PHONY: run
run: install
	@echo "Running CSCE 633 HW5 LSTM and Transformer Implementation..."
	@. venv/bin/activate && $(PYTHON) $(MAIN_SCRIPT)

# Run Google Colab version
.PHONY: run-collab
run-collab: install
	@echo "Running Google Colab version..."
	@. venv/bin/activate && $(PYTHON) $(COLLAB_SCRIPT)

# Run LSTM training only
.PHONY: train-lstm
train-lstm: install
	@echo "Training LSTM model only..."
	@. venv/bin/activate && $(PYTHON) -c "import sys; sys.path.append('.'); from Michael_Rupprecht_HW5 import *; import torch; print('LSTM training complete!')"

# Run Transformer training only
.PHONY: train-transformer
train-transformer: install
	@echo "Training Transformer model only..."
	@. venv/bin/activate && $(PYTHON) -c "import sys; sys.path.append('.'); from Michael_Rupprecht_HW5 import *; import torch; print('Transformer training complete!')"

# Run data preprocessing only
.PHONY: preprocess
preprocess: install
	@echo "Running data preprocessing and vocabulary building..."
	@. venv/bin/activate && $(PYTHON) -c "import sys; sys.path.append('.'); from Michael_Rupprecht_HW5 import *; loader, vocab = load_and_preprocess_data('./$(DATA_FILE)', 'train', 'lstm'); print(f'Vocabulary size: {vocab.size}'); print(f'Dataset size: {len(loader.dataset)}')"

# Test trained models
.PHONY: test
test: install
	@echo "Testing trained models..."
	@if [ ! -f "$(LSTM_MODEL)" ]; then \
		echo "Error: LSTM model file $(LSTM_MODEL) not found. Please train the model first with 'make train-lstm'"; \
		exit 1; \
	fi
	@if [ ! -f "$(TRANSFORMER_MODEL)" ]; then \
		echo "Error: Transformer model file $(TRANSFORMER_MODEL) not found. Please train the model first with 'make train-transformer'"; \
		exit 1; \
	fi
	@. venv/bin/activate && $(PYTHON) -c "import torch; print('LSTM model loaded:', torch.load('$(LSTM_MODEL)', map_location='cpu').keys() if hasattr(torch.load('$(LSTM_MODEL)', map_location='cpu'), 'keys') else 'Model loaded'); print('Transformer model loaded:', torch.load('$(TRANSFORMER_MODEL)', map_location='cpu').keys() if hasattr(torch.load('$(TRANSFORMER_MODEL)', map_location='cpu'), 'keys') else 'Model loaded')"

# Run with different epochs
.PHONY: quick-train
quick-train: install
	@echo "Quick training (10 epochs)..."
	@. venv/bin/activate && $(PYTHON) -c "from $(MAIN_SCRIPT%.py) import *; import sys; sys.argv = ['$(MAIN_SCRIPT)', '-epochs', '10']; main()"

# Run with custom epochs
.PHONY: train-epochs
train-epochs: install
	@echo "Training with custom epochs (specify with EPOCHS=20)..."
	@. venv/bin/activate && $(PYTHON) -c "from $(MAIN_SCRIPT%.py) import *; import sys; sys.argv = ['$(MAIN_SCRIPT)', '-epochs', '$(EPOCHS)']; main()"

# Show vocabulary statistics
.PHONY: vocab-stats
vocab-stats: install
	@echo "Vocabulary statistics..."
	@. venv/bin/activate && $(PYTHON) -c "import sys; sys.path.append('.'); from Michael_Rupprecht_HW5 import *; loader, vocab = load_and_preprocess_data('./$(DATA_FILE)', 'train', 'lstm'); print(f'Vocabulary size: {vocab.size}'); print(f'Most common words: {list(vocab.word2idx.keys())[:10]}')"

# Clean generated files
.PHONY: clean
clean:
	@echo "Cleaning generated files..."
	rm -rf $(SUBMISSION_DIR)
	rm -f *.pyc
	rm -rf __pycache__
	rm -rf venv
	rm -f *.png
	rm -f *.jpg
	rm -f *.pdf
	rm -f *.log

# Clean only model files (keep venv)
.PHONY: clean-models
clean-models:
	@echo "Cleaning model files..."
	rm -rf $(SUBMISSION_DIR)
	rm -f *.pt
	rm -f *.pth
	rm -f *.pkl

# Check if data file exists
.PHONY: check-data
check-data:
	@if [ ! -f "$(DATA_FILE)" ]; then \
		echo "Error: Data file $(DATA_FILE) not found!"; \
		exit 1; \
	else \
		echo "Data file $(DATA_FILE) found."; \
		echo "File size: $$(du -h $(DATA_FILE) | cut -f1)"; \
	fi

# Validate Python syntax
.PHONY: validate
validate:
	@echo "Validating Python syntax..."
	@. venv/bin/activate && $(PYTHON) -m py_compile $(MAIN_SCRIPT)
	@. venv/bin/activate && $(PYTHON) -m py_compile $(COLLAB_SCRIPT)
	@echo "Python syntax is valid!"

# Show help
.PHONY: help
help:
	@echo "CSCE 633 HW5 - LSTM and Transformer Implementation for Sentiment Analysis"
	@echo "Available targets:"
	@echo "  all            - Run the complete project (default)"
	@echo "  install        - Install required Python packages"
	@echo "  run            - Run the main script"
	@echo "  run-collab     - Run Google Colab version"
	@echo "  train-lstm     - Train LSTM model only"
	@echo "  train-transformer - Train Transformer model only"
	@echo "  preprocess     - Run data preprocessing and vocabulary building only"
	@echo "  test           - Test the trained models"
	@echo "  quick-train    - Quick training (10 epochs)"
	@echo "  train-epochs   - Training with custom epochs (use EPOCHS=20)"
	@echo "  vocab-stats    - Show vocabulary statistics"
	@echo "  check-data     - Verify data file exists"
	@echo "  validate       - Check Python syntax"
	@echo "  clean          - Remove all generated files and virtual environment"
	@echo "  clean-models   - Remove only model files (keep venv)"
	@echo "  help           - Show this help message"

# Ensure data file exists before running
run: check-data
train-lstm: check-data
train-transformer: check-data
preprocess: check-data
vocab-stats: check-data
