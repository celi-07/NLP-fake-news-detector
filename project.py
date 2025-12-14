##
## Import Necessary Libraries
##

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, f1_score

from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset
from typing import Dict, Any
import numpy as np
import os
import shutil
import kagglehub
import pickle


##
## Traditional Machine Learning Approach: TF-IDF + Naive Bayes
##

def load_or_train_tfidf_nb_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_path: str = "tfidf_nb_model.pkl",
) -> Dict[str, Any]:
    # Define the model directory
    model_path = os.path.join("models/", model_path)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    test_texts = (test_df['title'] + " " + test_df['text']).values

    # Check if model already exists
    if os.path.isfile(model_path):
        with open(model_path, 'rb') as f:
            saved_objects = pickle.load(f)
            tfidf = saved_objects["vectorizer"]
            nb_model = saved_objects["model"]
        print(f"Loaded existing TF-IDF and Naive Bayes model from {model_path}")
    else:
        # Split and vectorize text with TF-IDF
        tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
        train_texts = (train_df['title'] + " " + train_df['text']).values

        X_train_tfidf = tfidf.fit_transform(train_texts)

        # Train a Multinomial Naive Bayes Classifier
        nb_model = MultinomialNB()
        nb_model.fit(X_train_tfidf, train_df['label'])

        # Save the TF-IDF vectorizer and model if needed
        with open(model_path, 'wb') as f:
            pickle.dump(({
                "vectorizer": tfidf, 
                "model": nb_model
            }), f)
        print(f"TF-IDF and Naive Bayes model saved to {model_path}")

    # Evaluate the model (freshly trained or loaded)
    X_test_tfidf = tfidf.transform(test_texts)
    tfidf_pred = nb_model.predict(X_test_tfidf)
    print("TF-IDF + Naive Bayes Accuracy: {:.2f}%".format(accuracy_score(test_df['label'], tfidf_pred)*100))
    print()


##
## Advanced Approach: Transformer-based Model (DistilBERT fine-tuning)
##

def load_or_train_transformer_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_path: str = "transformer_model_2",
    num_labels: int = 2,
    num_train_epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 384,
) -> Dict[str, Any]:
    
    # Define the model directory
    model_path = os.path.join("models/", model_path)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    # Prepare datasets for HuggingFace Trainer with the 'datasets' library to create Dataset objects from pandas DataFrames
    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True)).rename_column(
        "label", "labels"
    )
    test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True)).rename_column(
        "label", "labels"
    )

    # Tokenization function for the dataset
    def tokenize_batch(batch):
        titles = [t if isinstance(t, str) else "" for t in batch.get("title", [])]
        texts = [x if isinstance(x, str) else "" for x in batch.get("text", [])]
        inputs = [f"{a} {b}".strip() for a, b in zip(titles, texts)]
        return tokenizer(
            inputs,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    # Decide whether to train or simply load an existing model
    train_required = not os.path.exists(model_path)
    if train_required:
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModelForSequenceClassification.from_pretrained(
            "distilbert-base-uncased", 
            num_labels=num_labels
        )
    else:
        # Load the tokenizer and model from disk
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        print(f"Loaded existing Transformer model from {model_path}")

    # Apply tokenization to the Dataset objects
    train_dataset = train_dataset.map(
        tokenize_batch, batched=True, remove_columns=["title", "text"]
    )
    test_dataset = test_dataset.map(
        tokenize_batch, batched=True, remove_columns=["title", "text"]
    )
    
    # Set the format for PyTorch
    train_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "labels"]
    )
    test_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "labels"]
    )

    # Define a single metric computation function that can be reused for both training (not used in this project) and final evaluation
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        preds = np.argmax(logits, axis=1)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds)
        return {"accuracy": acc, "f1": f1}

    # Define training arguments for the Trainer
    training_args = TrainingArguments(
        output_dir="./models",
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=50,
        logging_dir="./training_logs",
        load_best_model_at_end=False,
        metric_for_best_model=None,
        save_total_limit=1,
        dataloader_pin_memory=False,
        report_to="none",
    )
    
    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Train the model if required
    if train_required:
        trainer.train()
        
        # Save the fine-tuned model and tokenizer
        os.makedirs(model_path, exist_ok=True)
        trainer.save_model(model_path)
        tokenizer.save_pretrained(model_path)
        print(f"Transformer model saved to {model_path}")
    
    # Evaluate the model on the test set
    eval_results = trainer.evaluate()
    
    # Generate predictions for accuracy
    predictions = np.argmax(trainer.predict(test_dataset).predictions, axis=1)
    print(
        f"Transformer Model Accuracy: {eval_results.get('eval_accuracy', 0) * 100:.2f}%"
    )
    report = classification_report(
        test_df["label"], predictions, target_names=["Fake", "Real"], output_dict=True
    )
    
    # Save metrics to JSON for UI display
    import json
    metrics = {
        "accuracy": eval_results.get('eval_accuracy', 0),
        "f1_fake": report["Fake"]["f1-score"],
        "f1_real": report["Real"]["f1-score"],
        "precision_fake": report["Fake"]["precision"],
        "precision_real": report["Real"]["precision"],
        "recall_fake": report["Fake"]["recall"],
        "recall_real": report["Real"]["recall"],
    }
    
    metrics_path = os.path.join(model_path, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"\nModel metrics saved to {metrics_path}")

if __name__ == "__main__":
    ##
    ## Dataset Download and Setup
    ##

    # Dataset path in project folder
    target_dir = "datasets"

    if os.path.isdir(target_dir) and os.listdir(target_dir):
        # Already available in your project folder
        path = target_dir
        print("Dataset already exists locally.")
    else:
        print("Dataset not found locally. Downloading...")
        src = kagglehub.dataset_download("emineyetm/fake-news-detection-datasets")
        
        # Create target directory if it doesn't exist
        os.makedirs(target_dir, exist_ok=True)

        # Find and copy all CSV files (recursively)
        for root, dirs, files in os.walk(src):
            for file in files:
                if file.lower().endswith(".csv"):
                    src_file = os.path.join(root, file)
                    dst_file = os.path.join(target_dir, file)
                    shutil.copy2(src_file, dst_file)

        path = target_dir

    print("Path to dataset files:", path)
    print()


    ##
    ## Load and Preprocess Dataset
    ##

    # Load the csv files
    fake_df = pd.read_csv(os.path.join(path, 'Fake.csv'))
    true_df = pd.read_csv(os.path.join(path, 'True.csv'))

    # Add labels: 0 for fake, 1 for real
    fake_df['label'] = 0
    true_df['label'] = 1

    # Combine the datasets
    data_df = pd.concat([fake_df, true_df], ignore_index=True)

    # Shuffle the combined data to mix fake and real samples
    data_df = data_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Basic cleaning of text (remove extra whitespace)
    data_df['text'] = data_df['text'].fillna('')  # ensure no NaN
    data_df['text'] = data_df['text'].str.replace('\\s+', ' ', regex=True)
    
    # Remove news source citations and patterns like "(Reuters)", "Washington (Reuters)", "(BBC)", etc.
    # Remove text followed by parenthetical source citations like "City (Reuters)"
    data_df['text'] = data_df['text'].str.replace(r'\w+\s*\([A-Za-z\s&\-.,]+\)', '', regex=True)
    # Remove standalone parenthetical citations like "(Reuters)", "(BBC)"
    data_df['text'] = data_df['text'].str.replace(r'\([A-Za-z\s&\-.,]+\)', '', regex=True)
    # Remove common news sources at word boundaries
    data_df['text'] = data_df['text'].str.replace(r'\b(Reuters|BBC|AP|Associated Press|AFP|CNN|FOX|NBC|ABC|CBS|CNBC|ESPN|Guardian|Washington Post|NYT|New York Times|Huffington Post|Yahoo|BuzzFeed|Breitbart|Politico|Vice|ThinkProgress|Salon|Slate|Vox|Mashable|TechCrunch)\b', '', regex=True, flags=2)
    # Clean up any extra whitespace that results from removal
    data_df['text'] = data_df['text'].str.replace('\\s+', ' ', regex=True).str.strip()

    # 3. Split into train and test sets
    train_df, test_df = train_test_split(
        data_df[['title', 'text', 'label']], 
        test_size=0.2, stratify=data_df['label'], random_state=42
    )

    print(f"Training samples: {len(train_df)}, Testing samples: {len(test_df)}")
    print()
    
    load_or_train_tfidf_nb_model(
        train_df=train_df,
        test_df=test_df,
        model_path="tfidf_nb_model.pkl",
    )
    
    load_or_train_transformer_model(
        train_df=train_df,
        test_df=test_df,
        model_path="transformer_model_2",
        num_labels=2,
        num_train_epochs=3,
        batch_size=16,
        max_length=384,
    )

