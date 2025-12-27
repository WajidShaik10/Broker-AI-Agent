"""
Fine-tune Qwen3-embedding-0.6B model on broker documentation.
Uses contrastive learning with query-positive-negative triplets.
"""
import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModel,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
import warnings
warnings.filterwarnings("ignore")


class EmbeddingDataCollator:
    """Custom data collator for embedding training."""
    
    def __call__(self, features):
        # Batch the nested structure
        batch = {
            "query": {},
            "positive": {},
            "negative": {}
        }
        
        # Collect all keys from first feature
        query_keys = features[0]["query"].keys()
        pos_keys = features[0]["positive"].keys()
        neg_keys = features[0]["negative"].keys()
        
        # Stack tensors for each key
        for key in query_keys:
            batch["query"][key] = torch.stack([f["query"][key] for f in features])
        for key in pos_keys:
            batch["positive"][key] = torch.stack([f["positive"][key] for f in features])
        for key in neg_keys:
            batch["negative"][key] = torch.stack([f["negative"][key] for f in features])
        
        return batch


class EmbeddingDataset(Dataset):
    """Dataset for embedding model fine-tuning."""
    
    def __init__(self, data_file: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load training data
        self.data = []
        with open(data_file, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))
        
        print(f"📚 Loaded {len(self.data)} training examples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Tokenize query, positive, and negative
        query = self.tokenizer(
            item["query"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        positive = self.tokenizer(
            item["positive"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        negative = self.tokenizer(
            item["negative"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "query": {k: v.squeeze(0) for k, v in query.items()},
            "positive": {k: v.squeeze(0) for k, v in positive.items()},
            "negative": {k: v.squeeze(0) for k, v in negative.items()}
        }


class EmbeddingTrainer(Trainer):
    """Custom trainer for contrastive learning."""
    
    def _prepare_inputs(self, inputs):
        """Override to handle our nested structure."""
        # Move nested dicts to device
        prepared = {}
        for key in ["query", "positive", "negative"]:
            if key in inputs:
                prepared[key] = {}
                for k, v in inputs[key].items():
                    if isinstance(v, torch.Tensor):
                        prepared[key][k] = v.to(self.args.device)
                    else:
                        prepared[key][k] = v
        return prepared
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Get embeddings
        query_emb = model(**inputs["query"]).last_hidden_state.mean(dim=1)
        pos_emb = model(**inputs["positive"]).last_hidden_state.mean(dim=1)
        neg_emb = model(**inputs["negative"]).last_hidden_state.mean(dim=1)
        
        # Normalize embeddings
        query_emb = torch.nn.functional.normalize(query_emb, p=2, dim=1)
        pos_emb = torch.nn.functional.normalize(pos_emb, p=2, dim=1)
        neg_emb = torch.nn.functional.normalize(neg_emb, p=2, dim=1)
        
        # Compute cosine similarities
        pos_sim = (query_emb * pos_emb).sum(dim=1)
        neg_sim = (query_emb * neg_emb).sum(dim=1)
        
        # Contrastive loss: maximize positive similarity, minimize negative
        loss = -torch.log(torch.sigmoid(pos_sim - neg_sim) + 1e-8).mean()
        
        return (loss, {"loss": loss}) if return_outputs else loss


def finetune_embedding_model(
    model_name: str = "Qwen/Qwen3-embedding-0.6B",
    training_data: str = "training/training_data.jsonl",
    output_dir: str = "models/finetuned_embedding",
    num_epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 2e-5
):
    """
    Fine-tune the embedding model.
    """
    print(f"🚀 Starting fine-tuning of {model_name}")
    print(f"   Training data: {training_data}")
    print(f"   Output directory: {output_dir}")
    
    # Load model and tokenizer
    print("\n📥 Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    
    # Use LoRA for efficient fine-tuning
    print("🔧 Setting up LoRA for efficient training...")
    lora_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Prepare dataset
    print("\n📚 Preparing dataset...")
    dataset = EmbeddingDataset(training_data, tokenizer)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=100,
        logging_steps=10,
        save_steps=500,
        eval_strategy="steps",
        eval_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,  # Set to 0 for Windows compatibility
        remove_unused_columns=False,  # Important: don't remove our custom columns
    )
    
    # Custom data collator
    data_collator = EmbeddingDataCollator()
    
    # Initialize trainer
    trainer = EmbeddingTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("\n🎯 Starting training...")
    trainer.train()
    
    # Save final model
    print(f"\n💾 Saving fine-tuned model to {output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    print("✅ Fine-tuning complete!")
    return output_dir


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune embedding model")
    parser.add_argument("--model", default="Qwen/Qwen3-embedding-0.6B", help="Base model name")
    parser.add_argument("--data", default="training/training_data.jsonl", help="Training data file")
    parser.add_argument("--output", default="models/finetuned_embedding", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    
    args = parser.parse_args()
    
    finetune_embedding_model(
        model_name=args.model,
        training_data=args.data,
        output_dir=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
