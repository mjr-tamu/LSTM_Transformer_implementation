import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd 
from sklearn.model_selection import train_test_split
import nltk
from nltk.tokenize import word_tokenize
import string
import re
from tqdm import tqdm
import math
import os

def preprocess_text(text):
    """
    Clean and tokenize text
    """
    if isinstance(text, str):
        # Convert to lowercase
        text = text.lower()
        # Remove punctuation
        text = re.sub(f'[{string.punctuation}]', '', text)
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        # Tokenize
        tokens = word_tokenize(text)
        return tokens
    return []

class Vocabulary:
    """
    Build a vocabulary from the word count
    """
    def __init__(self, max_size):
        self.max_size = max_size
        # Add <cls> token for transformer classification
        self.word2idx = {"<pad>": 0, "<unk>": 1, "<cls>": 2}
        self.idx2word = {0: "<pad>", 1: "<unk>", 2: "<cls>"}
        self.word_count = {}
        self.size = 3  # Start with pad, unk, and cls tokens
        
    """
    This method must check if a particular token has already been 'seen' before and 
    subsequently has been added to our 'dictionary' of 'tokens' -- i.e. self.word_count
    """
    def add_word(self, word):

        # Condition to check if word has been 'seen' before
        if word in self.word_count:

            # If we have seen this word, we want to increase the number of times it has been 'seen' in our training dataset
            self.word_count[word] += 1
        
        else:   # If the word has not been 'seen' before

            # We add the word to our 'dictionary' of 'tokens'
            self.word_count[word] = 1
        

    """
    The 'vocabulary' that consist of the tokenized words found in the training dataset
    are of sentimental value. Therefore, the number of times a particular word appears
    in the given training dataset is important in order for our model to be able to 
    'learn' sentiment.
    """
    def build_vocab(self):

        # We will 'view' the created self.word_count dictionary in descending 'seen' count order
        descending_frequency = [pair[0] for pair in sorted(self.word_count.items(), key=lambda x: x[1], reverse=True)]   # This creates a list of just the tokenized words found in our training dataset based on the frequency that they are found at.

        # An index variable, initialized at 3, to create numerical equivalents for the tokenized text
        index = 3

        # Iterating through the descending_frequency list
        for token in descending_frequency[:(self.max_size - self.size)]:

            # Adding mapping for word2idx
            self.word2idx[token] = index

            # Adding mapping for idx2word
            self.idx2word[index] = token

            # Incrementing the size of our 'Vocabulary'
            self.size += 1

            # Incrementing index variable
            index += 1

    """
    This method will allows us to receive any sequence of tokens and convert the sequence 
    to its correct numeric representation. This will use the 'Vocabulary' or 'dictionary', 
    of sorts, that was created by 'build_vocab' method.
    """
    def text_to_indices(self, tokens, max_len, model_type='lstm'):
        
        # Output list to hold converted string token values
        output = []
        
        # Iterating through the tokens passed to the method call
        for token in tokens:

            # We first check if the token is in self.word2idx
            if token in self.word2idx:

                output.append(self.word2idx[token])
            
            else:   # If the token is not found within self.word2idx

                output.append(self.word2idx["<unk>"])
                
        # Condition to check to see what model_type is being used
        if model_type == 'transformer':

            # We append "<cls>" token to beginning of token sequence
            output = [self.word2idx["<cls>"]] + output
 
        # Check to see if max_len has been reached
        if len(output) > max_len:

            output = output[:max_len]
        
        # If max_len is not reached
        elif len(output) < max_len:
            
            # We pad the output list with "<pad>"
            output += [self.word2idx["<pad>"]] * (max_len - len(output))

        
        # Return converted numerically represented tokens to method call
        return output

class IMDBDataset(Dataset):
    """
    A dataset for the IMDB dataset
    """
    def __init__(self, dataframe, vocabulary, max_len, is_training=True, model_type='lstm'):
        
        # Capturing attributes passed to class constructor
        self.df = dataframe     # Storing the dataframe passed to object instantiaion

        self.vocabulary = vocabulary    # Stores the created 'Vocabulary' passed to object instantiaion

        self.max_len = max_len     # Stores the max_len passed to object instantiaion  

        self.training_mode = is_training     # Stores a bool value which indicates if we are 'training'

        self.model = model_type.lower().strip()     # Keeping track of model_type being used (i.e., 'lstm' or 'transformer')

    # Method returns the length of the dataframe passed to class object instantiation     
    def __len__(self):
        
        return(len(self.df))
    

    # Method returns a particular sample/label pair using a given index
    def __getitem__(self, idx):

        # Retrieve the sample (indexed tokens) and label using the index
        sample = self.df.iloc[idx]['text']  # 'text' is the column containing the indexed tokens
        label = self.df.iloc[idx]['label']  # 'label' is the column containing the labels

        # Converting to tensors
        sample_tensor = torch.tensor(sample, dtype=torch.long)
        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.model == 'transformer':
            attention_mask = (sample_tensor != self.vocabulary.word2idx["<pad>"]).long()
            return sample_tensor, attention_mask, label_tensor
        
        else :  # If self.model == 'lstm'
            
            # Return the sample and label as a tuple
            return sample_tensor, label_tensor

        

"""
1. "What is it?" -> they are designed to handle long-range dependencies and address the issues of
vanishing gradients.
"""
# LSTM model
class LSTM(nn.Module):
    
    def __init__(self, vocab_size=10000, embedding_dim=256, hidden_dim=512, output_dim=2, device='cpu'):

        # Inheriting from the parent class
        super(LSTM, self).__init__()

        # Saving the dimesnions
        self.embedding_dimension = embedding_dim
        self.hidden_dimension = hidden_dim
        self.batch_size = None
        self.device = device

        # We need to create an embedding table, matching the dimension of vocab_size, to create dense vector representation of each token in the created vocabulary
        self.embedding_table = nn.Embedding(vocab_size, embedding_dim)

        # We next need weight and bias vectors for the three (technically four) gates (forget, input, candidate, output)
        # Each weight matrix will need to be of shape (hidden_dim, embedding_dim + hidden_dim) because we concatenate the hidden_state vector and the token's embedding vector
        self.W_forget = nn.Parameter(torch.empty(hidden_dim, hidden_dim + embedding_dim))
        nn.init.xavier_uniform_(self.W_forget)
        self.b_forget = nn.Parameter(torch.zeros(hidden_dim))   # The bias vectors need to be of shape (hidden_dim, )

        self.W_input = nn.Parameter(torch.empty(hidden_dim, hidden_dim + embedding_dim))
        nn.init.xavier_uniform_(self.W_input)
        self.b_input = nn.Parameter(torch.zeros(hidden_dim))

        self.W_candidate = nn.Parameter(torch.empty(hidden_dim, hidden_dim + embedding_dim))
        nn.init.xavier_uniform_(self.W_candidate)
        self.b_candidate = nn.Parameter(torch.zeros(hidden_dim))

        self.W_output = nn.Parameter(torch.empty(hidden_dim, hidden_dim + embedding_dim))
        nn.init.xavier_uniform_(self.W_output)
        self.b_output = nn.Parameter(torch.zeros(hidden_dim))

        # We also need a linear layer for the binary sentiment classification
        self.fc = nn.Linear(hidden_dim, output_dim)

    # Forward method for LSTM
    def forward(self, sequence):

        # We first extract the sequence's dense vectors from the embedding table
        embedding_table_vectors = nn.Dropout(p=0.5)(self.embedding_table(sequence))

        # Next we create and initialize the hidden and cell state vectors
        self.batch_size = embedding_table_vectors.shape[0]
        h_t = torch.zeros(self.batch_size, self.hidden_dimension, device=self.device)
        c_t = torch.zeros(self.batch_size, self.hidden_dimension, device=self.device)

        # We then iterate through each token in the input sequence
        sequence_length = embedding_table_vectors.shape[1]

        for token in range(sequence_length):

            # --- FORGET GATE --- #
            # We first extract the corresponding token from the embedding_table across all batches
            x_t = embedding_table_vectors[:, token, :]

            # We then concatenate the extracted embedding table vector with the hidden state vector created
            combined = torch.cat((h_t, x_t), dim=1)     # since h_t has shape [batch_size, hidden_dim] and x_t has shape [batch_size, embedding_dim] we want to concatenate across dim=1 == hidden_dim + embedding_dim

            # Then we compute the forget gate
            forget_gate = torch.sigmoid(torch.matmul(combined, self.W_forget.T) + self.b_forget)  #torch.matmul does matrix multiplication between combined and the forget weight vector

            # --- INPUT GATE --- #
            input_gate = torch.sigmoid(torch.matmul(combined, self.W_input.T) + self.b_input)  #torch.matmul does matrix multiplication between combined and the forget weight vector

            # --- CANDIDATE GATE --- #
            candidate_gate = torch.tanh(torch.matmul(combined, self.W_candidate.T) + self.b_candidate)  #torch.matmul does matrix multiplication between combined and the forget weight vector

            # --- UPDATE CELL STATE --- #
            c_t = forget_gate * c_t + input_gate * candidate_gate

            # --- OUTPUT GATE --- #
            output_gate = torch.sigmoid(torch.matmul(combined, self.W_output.T) + self.b_output)

            # --- UPDATE HIDDEN STATE --- #
            h_t = output_gate * torch.tanh(c_t)

        # Computing logits
        logits = self.fc(h_t)

        # Returning logits for each class
        return(logits)

# Positional Encoding for Transformer
class PositionalEncoding(nn.Module):
    
    # Class constructor
    def __init__(self, embedding_dim, max_len):

        # Inheriting from parent module
        super(PositionalEncoding, self).__init__()

        # Creating an empty matrix of shape (max_len, embedding_dim)
        pe = torch.zeros(max_len, embedding_dim)    # This tensor stores positional encoding for each position [0, 256) across all embedding dimensions

        # Creating a positional index vector for each word in a padded sequence [0, 256)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)     # We use these indicies to compute where on the sin/cosine wave a given token position falls.

        # This computes the denominator term in the exponent of the sinusoidal frequency formula
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))

        # Filling all even-numbered columns of 'pe' with sin(pos/10000^{2i/dimension})
        pe[:, 0::2] = torch.sin(position * div_term)

        # Filling all even-numbered columns of 'pe' with cos(pos/10000^{2i/dimension})
        pe[:, 1::2] = torch.cos(position * div_term)

        # Adding a batch dimesnion at the front of 'pe' making the shape [1, max_len, embedding_dim]
        pe = pe.unsqueeze(0)

        # Registering our positional_encoding vector
        self.register_buffer("positional_encoding", pe)

    # Method to add positional information to token embeddings
    def forward(self, tokens):

        # We inject positional structor to the input tokenized sequence
        # We do this by slicing the positional encoding vector to match the shape of the tokenized input sequence
        tokens = tokens + self.positional_encoding[:, :tokens.size(1), :]  # This grabs all batches (first colon), slice from position 0 to sequcne_length (in dim=1), and all embedding dimensions in dim 2
        # This does output[B, I, J] = embedding_table[B, I, J] + positional_encoding[0, I, J]

        # Returning injected tokenized sequence vector to method call
        return(tokens)

# Transformer Encoder
class TransformerEncoder(nn.Module):
    
    def __init__(self, vocab_size=10000, embedding_dim=256, hidden_size=512, output_size=2, device='cpu', num_heads=8, num_layers=1, dropout=0.1, max_len=256):

        # Inheriting from parent module
        super(TransformerEncoder, self).__init__()

        # Capturing attributes
        self.device = device
        self.embedding_table = nn.Embedding(vocab_size, embedding_dim)
        self.positional_encoding = PositionalEncoding(embedding_dim=embedding_dim, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=num_heads, dim_feedforward=hidden_size, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(embedding_dim, output_size)

    def forward(self, tokens, attention_mask=None):

        # Injecting positional encoding to input tokens
        x_t = self.embedding_table(tokens)
        x_t = self.positional_encoding(x_t)

        if attention_mask is None:

            # Creating attention mask
            attention_mask = (tokens == 0)

        transformer_output = self.transformer_encoder(x_t, src_key_padding_mask=attention_mask)

        cls_output = transformer_output[:, 0, :]

        logits = self.classifier(cls_output)

        return(logits)

# Function to prepare dataset
def load_and_preprocess_data(data_path, data_type='train', model_type='lstm', shared_vocab=None):
    """
    Load and preprocess the IMDB dataset
    
    Args:
        data_path: Path to the data files
        data_type: Type of data to load ('train' or 'test')
        model_type: Type of model ('lstm' or 'transformer')
        shared_vocab: Optional vocabulary to use (for test data)
    
    Returns:
        data_loader: DataLoader for the specified data type
        vocab: Vocabulary object (only returned for train data)
    """
    # --- DATAFRAME CREATION/DATAFRAME PRE-PROCESSING --- #
    # The process begins by accessing the training dataset provided
    # We will use pd.read_parquet to read the .parquet file
    df = pd.read_parquet(data_path)

    # To ensure that the data is pre-processed correctly, we will use the predefined 'preprocess_text' function provided
    """
    'preprocess_text' -> takes a string of text input
                      -> converts the entire string input to lowercase equivalent
                      -> removes any punctuation from the lowercase string input
                      -> removes any numbers from the lowercase string input
                      -> tokenizes (splits) the lowercase pre-processed string input using nltk word_tokenize method
    """
    # Using list comprehension, we apply the 'preprocess_text' function to each of the string review samples in the 'text' column of our created dataframe
    tokenized_samples = [preprocess_text(sample) for sample in tqdm(df['text'])]  # This results in a list of lists (tokenized words respective to each sample in the dataset)

    # We create a list of the labels of all the samples in the dataset in the order they appear
    labels = df['label'].tolist()


    # --- DATA_TYPE DECISION --- #
    """
    We are told that we have two options -- 'train' and 'test'. If the data_type argument passed to the function call is:
    ~ 'train' -> We must fully build a Vocabulary object that contains all of the tokenized words that are found in the dataset
    ~ 'test' -> We must utilize the pre-built Vocabulary object, created during the 'train' portion of this function, to validate the tokenized vocabulary created
    """
    # Condition clause tests the data_type passed to function call
    if data_type == 'train':

        # We want to first define a Vocabulary object that will be foundational in creating our 'alphabet'
        vocab = Vocabulary(10000)   # We'll give it a max-size of 10000 unique tokens

        # We will then iterate through every sample
        for sample in tokenized_samples:

            # And subsequently iterate through every token in the particular sample
            for token in sample:

                # Calling the add_word method allows us to check if the word is already added to our 'alphabet'/'vocabulary'
                vocab.add_word(token)

        # We then create the vocabulary of our training dataset by calling the build_vocab method of Vocabulary class
        vocab.build_vocab()

        # We create a list of the tokens in all of the samples in 'tokenized_samples' using the 'Vocabulary' created
        # Recall that text_to_indices expects a sequence (list) of tokens that will be converted to a list of unique numeric string equivalents
        indexed_samples = [vocab.text_to_indices(sample, max_len=256, model_type=model_type) for sample in tokenized_samples]

        # Creating a dataframe to pass into IMDBDataset object instantiation
        indexed_df = pd.DataFrame()
        indexed_df['text'] = indexed_samples
        indexed_df['label'] = labels

        # Next we take the built vocabulary and create a IMDBDataset Class object
        training_dataset = IMDBDataset(indexed_df, vocab, max_len=256, is_training=True, model_type=model_type)

        # We then wrap the dataset in a DataLoader wrapper
        data_loader = DataLoader(training_dataset, batch_size=32, shuffle=True, num_workers=2)

        # Returning DataLoader and Vocabulary object
        return data_loader, vocab


    else:   # If we are testing the created 'Vocabulary'

        # Re-index the test dataset using the shared vocabulary
        indexed_samples = [shared_vocab.text_to_indices(sample, max_len=256, model_type=model_type) for sample in tokenized_samples]

        # Creating a DataFrame to pass into IMDBDataset object instantiation
        indexed_df = pd.DataFrame()
        indexed_df['text'] = indexed_samples
        indexed_df['label'] = labels  # The same labels from the test data

        # Create the IMDBDataset using the re-indexed samples
        test_dataset = IMDBDataset(indexed_df, shared_vocab, max_len=256, is_training=False, model_type=model_type)

        # We then wrap the dataset in a DataLoader wrapper
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

        # Returning created DataLoader to function call
        return test_loader

def train(model, iterator, optimizer, criterion, device, model_type='lstm'):
    
    # Setting model to train
    model.train()

    # Variable to compute loss
    epoch_loss = 0  # Accumulates the sum of loss values for each batch of sequences
    # For each batch, you add the batch's total loss (loss * batch_size) to epoch_loss

    epoch_correct = 0   # Counts the total number of correct predictions acorss all batches
    # Add the count of correct predictions in a particular batch to epoch_correct

    epoch_total = 0    # Keeps track of the tital number of samples processed in an epoch
    # Add the batch_size to epoch_total

    """
    After each epoch:
    -> Average loss: epoch_loss / epoch_total
    -> Accuracy: epoch_correct / epoch_total
    """
    # Iterating through all the batches in the input DataLoader wrapper
    for batch in iterator:

        # We then reset the optimizer gradients using zero_grad
        optimizer.zero_grad()

        if model_type == 'transformer':

            # We first unpack the sequences and labels from batch
            sequences, attention_mask, labels = batch

            # We then move the data to the correct device
            sequences, attention_mask, labels = sequences.to(device), attention_mask.to(device), labels.to(device)

            # We then perform a forward pass through transformer
            model_output = model(sequences, attention_mask=attention_mask)

        else:

            # We first unpack the sequences and labels from batch
            sequences, labels = batch

            # We then move the data to the correct device
            sequences, labels = sequences.to(device), labels.to(device)

            # We then perform a forward pass through the LSTM network and store the model's output
            model_output = model(sequences)

        # We then compute the model's loss using 'criterion'
        loss = criterion(model_output, labels)

        # Using the loss, we compute the gradient of the loss w.r.t. model parameters
        loss.backward()

        # We then perform an optimization step (update the model parameters using computed gradient(s))
        optimizer.step()

        # We also accumulate the loss for this particular batch
        epoch_loss += loss.item() * labels.size(0)
        # .item() gets the scalar value of the loss and sequences.size(0) gives batch size

        # We then compute the model's predictions by taking argmax over output logits
        model_predictions = torch.argmax(model_output, dim=1)

        # Counting the number of correct predictions 
        epoch_correct += (model_predictions == labels).sum().item()

        # Then we add the number of samples seen given the current epoch
        epoch_total += labels.size(0)

    # Computing average loss over the entire epoch
    average_loss = epoch_loss / epoch_total

    # Computing accuracy over the entire epoch
    average_accuracy = epoch_correct / epoch_total

    # Returning average loss and accuracy to function call
    return epoch_loss / epoch_total, epoch_correct / epoch_total

def evaluate(model, iterator, criterion, device, model_type='lstm'):
    
    # We first set the model passed to the function to 'eval'
    model.eval()

    # Variable to compute loss
    epoch_loss = 0  # Accumulates the sum of loss values for each batch of sequences
    # For each batch, you add the batch's total loss (loss * batch_size) to epoch_loss

    epoch_correct = 0   # Counts the total number of correct predictions acorss all batches
    # Add the count of correct predictions in a particular batch to epoch_correct

    epoch_total = 0    # Keeps track of the tital number of samples processed in an epoch
    # Add the batch_size to epoch_total

    # We then ensure to disable the gradient computation
    with torch.no_grad():

        # Iterating through all the batches in the input DataLoader wrapper
        for batch in iterator:

            if model_type == 'transformer':

                # We first unpack the sequences and labels from batch
                sequences, attention_mask, labels = batch

                # We then move the data to the correct device
                sequences, attention_mask, labels = sequences.to(device), attention_mask.to(device), labels.to(device)

                # We then perform a forward pass through transformer
                model_output = model(sequences, attention_mask=attention_mask)

            else:

                # We first unpack the sequences and labels from batch
                sequences, labels = batch

                # We then move the data to the correct device
                sequences, labels = sequences.to(device), labels.to(device)

                # We then perform a forward pass through the LSTM network and store the model's output
                model_output = model(sequences)

            # We then compute the model's loss using 'criterion'
            loss = criterion(model_output, labels)

            # We also accumulate the loss for this particular batch
            epoch_loss += loss.item() * labels.size(0)
            # .item() gets the scalar value of the loss and sequences.size(0) gives batch size

            # We then compute the model's predictions by taking argmax over output logits
            model_predictions = torch.argmax(model_output, dim=1)

            # Counting the number of correct predictions 
            epoch_correct += (model_predictions == labels).sum().item()

            # Then we add the number of samples seen given the current epoch
            epoch_total += labels.size(0)

        # Returning average loss and accuracy to function call
        return epoch_loss / epoch_total, epoch_correct / epoch_total

def main():

    # For Google Collab
    nltk.download('punkt')
    nltk.download('punkt_tab')
    print("Downloaded punkt\n")
    
    # Defining hyperparameters
    epochs = 10
    embedding_dim = 256
    hidden_dim = 512
    output_dim = 2
    if (torch.cuda.is_available()):
        # For Google Collab
        print(f"Using device: {'cuda'}")
        device = torch.device("cuda")
    else:

        device = "cpu"

    # Training both 'lstm' and 'transformer'
    for model_type in ['lstm', 'transformer']:

        # Printing which model is being trained/tested
        print(f"\n---   Training {model_type.upper()} Model    ---")

        # Loading data and building 'Vocabulary'
        full_loader, vocab = load_and_preprocess_data(data_path='./train.parquet', data_type='train', model_type='lstm')
        
        # Extracting the full dataset
        full_dataset = full_loader.dataset

        # Splitting into a test/val split
        train_df, val_df = train_test_split(full_dataset.df, test_size=0.1, random_state=42)

        # Wrapping train/test split in IMDBDataset class objects
        train_dataset = IMDBDataset(train_df, vocab, max_len=256, is_training=True, model_type='lstm')
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)

        val_dataset = IMDBDataset(val_df, vocab, max_len=256, is_training=False, model_type='lstm')
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

        
        # Initializing model
        if model_type == 'lstm':

            model = LSTM(vocab_size=vocab.size, embedding_dim=embedding_dim, hidden_dim=hidden_dim, output_dim=output_dim, device=device).to(device)

        else:

            model = TransformerEncoder(vocab_size=vocab.size, embedding_dim=embedding_dim, hidden_size=hidden_dim, output_size=output_dim, device=device).to(device)

        # Loss and optimizer initialization
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters())

        checkpoint_path = f"/content/trail_runs_continued_lstm/lstm_epoch10.pt"  # replace with desired checkpoint path
        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))

        # Prepare for saving the best model
        best_val_acc = 0.0
        best_epoch = 0
        save_dir = "./full_version_models"
        os.makedirs(save_dir, exist_ok=True)

        # Epochs
        for epoch in range(epochs):

            train_loss, train_acc = train(model, train_loader, optimizer, criterion, device, model_type)

            print(f"Epoch {epoch + 1}/{epochs}: ")
            print(f"    Train Loss: {train_loss:.4f} | Train Accuracy: {train_acc:.4f}")

            # Evaluate on validation data
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, model_type)
            print(f"    Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc:.4f}")

            # Save model only if validation accuracy is better
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                torch.save(model.state_dict(), os.path.join(save_dir, f"best_{model_type}_model.pt"))
                print(f"Saved best {model_type} so far (Val Acc = {val_acc:.4f})")

        # Final print after all epochs
        print(f"\nBest {model_type} saved from epoch {best_epoch} with val accuracy {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
