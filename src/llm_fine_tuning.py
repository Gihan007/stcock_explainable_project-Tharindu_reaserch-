"""
LLM fine-tuning scripts for sentiment analysis and forecasting.
"""

import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding
)
from datasets import Dataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os

class LLMFineTuner:
    """Class for fine-tuning LLMs for financial tasks."""
    def __init__(self, model_name="ProsusAI/finbert", device='cpu'):
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.tokenizer = None
        self.model = None

    def load_model(self):
        """Load pre-trained model and tokenizer."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=3  # positive, negative, neutral
        ).to(self.device)

    def prepare_sentiment_dataset(self, texts, labels):
        """Prepare dataset for sentiment analysis fine-tuning."""
        # Convert labels to numeric
        label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
        numeric_labels = [label_map[label] for label in labels]

        # Create dataset
        dataset = Dataset.from_dict({
            'text': texts,
            'label': numeric_labels
        })

        # Tokenize
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'],
                truncation=True,
                padding='max_length',
                max_length=512
            )

        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        return tokenized_dataset

    def fine_tune_sentiment(self, train_dataset, val_dataset, output_dir="./models/finbert_finetuned"):
        """Fine-tune model for sentiment analysis."""
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=self.tokenizer),
            compute_metrics=self.compute_metrics,
        )

        trainer.train()
        trainer.save_model(output_dir)
        return trainer

    def compute_metrics(self, eval_pred):
        """Compute metrics for evaluation."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)

        accuracy = (predictions == labels).mean()
        return {"accuracy": accuracy}

    def predict_sentiment(self, texts):
        """Predict sentiment using fine-tuned model."""
        if not self.model or not self.tokenizer:
            raise ValueError("Model not loaded")

        self.model.eval()
        predictions = []

        for text in texts:
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                pred_class = torch.argmax(probs, dim=-1).item()

            label_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
            predictions.append({
                'text': text,
                'sentiment': label_map[pred_class],
                'confidence': probs[0][pred_class].item()
            })

        return predictions

class ForecastingLLMFineTuner:
    """Fine-tune LLMs for direct forecasting."""
    def __init__(self, model_name="gpt-3.5-turbo", api_key=None):
        self.model_name = model_name
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')

    def create_forecasting_prompts(self, historical_data, news_data, targets):
        """Create prompts for forecasting fine-tuning."""
        prompts = []

        for i in range(len(historical_data)):
            hist_data = historical_data[i]
            news = news_data[i] if i < len(news_data) else ""
            target = targets[i]

            prompt = f"""
            Based on the following historical stock data and recent news, predict the next day's closing price.

            Historical data (last 30 days):
            {hist_data}

            Recent news summary:
            {news}

            The next day's closing price is: {target}
            """

            prompts.append({"prompt": prompt.strip(), "completion": str(target)})

        return prompts

    def fine_tune_gpt(self, training_data, model_suffix="stock-forecasting"):
        """Fine-tune GPT model (requires OpenAI API)."""
        # This would use OpenAI's fine-tuning API
        # For now, return placeholder
        print("GPT fine-tuning would be implemented here using OpenAI API")
        return {"model_id": f"ft:{model_suffix}"}

    def predict_with_fine_tuned_gpt(self, prompt, model_id):
        """Make predictions with fine-tuned GPT."""
        # This would use the fine-tuned model
        print("Fine-tuned GPT prediction would be implemented here")
        return 100.0  # placeholder

class LlamaFineTuner:
    """Fine-tune LLaMA models for financial tasks."""
    def __init__(self, model_name="meta-llama/Llama-2-7b-hf"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

    def load_model(self):
        """Load LLaMA model (requires significant resources)."""
        # This would load LLaMA model
        # For now, placeholder
        print("LLaMA model loading would be implemented here")
        print("Note: Requires significant computational resources")

    def prepare_forecasting_dataset(self, market_data, news_data, targets):
        """Prepare dataset for forecasting fine-tuning."""
        # Create instruction-tuning format
        instructions = []

        for i in range(len(market_data)):
            instruction = {
                "instruction": "Predict the next day's stock closing price based on historical data and news.",
                "input": f"Historical data: {market_data[i]}\nNews: {news_data[i]}",
                "output": f"Predicted price: {targets[i]}"
            }
            instructions.append(instruction)

        return instructions

    def fine_tune_llama(self, dataset, output_dir="./models/llama_finetuned"):
        """Fine-tune LLaMA model."""
        # This would implement LLaMA fine-tuning
        print("LLaMA fine-tuning would be implemented here")
        print("This requires PEFT, DeepSpeed, or similar frameworks")
        return output_dir

# Example usage
if __name__ == "__main__":
    # Sentiment fine-tuning example
    finetuner = LLMFineTuner()
    finetuner.load_model()

    # Sample data
    sample_texts = [
        "Apple's stock surged after strong earnings report.",
        "Market crashed due to economic uncertainty.",
        "Tech stocks showed mixed performance today."
    ]
    sample_labels = ["positive", "negative", "neutral"]

    dataset = finetuner.prepare_sentiment_dataset(sample_texts, sample_labels)
    print(f"Prepared dataset with {len(dataset)} samples")

    print("LLM fine-tuning module loaded")