import numpy as np
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.sentence_transformer.training_args import BatchSamplers


class DenseRetriever:
    def __init__(self, papers, model_path, batch_size=64):
        self.ids = papers["cord_uid"].tolist()
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_path)

        # normalized, so dot = cosine
        self.doc_emb = self.model.encode(
            papers["paper_text"].tolist(),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        # print(self.doc_emb.shape)

    def search(self, queries, top_k=100):
        q_emb = self.model.encode(
            list(queries),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        sims = q_emb @ self.doc_emb.T
        top = np.argsort(-sims, axis=1)[:, :top_k]
        return [[self.ids[i] for i in row] for row in top]


def fine_tune(base_model, train_tweets, papers, out_dir, epochs=1, batch_size=32, lr=2e-5, seed=42):
    text_by_id = dict(zip(papers["cord_uid"], papers["paper_text"]))
    train_data = Dataset.from_dict(
        {
            "tweet": train_tweets["tweet_text"].tolist(),
            "paper": [text_by_id[uid] for uid in train_tweets["cord_uid"]],
        }
    )

    model = SentenceTransformer(base_model)
    # in-batch negatives
    loss = losses.MultipleNegativesRankingLoss(model)

    train_args = SentenceTransformerTrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        warmup_steps=0.1,  # a float is a ratio in transformers v5 (10% warmup)
        # no duplicate papers in a batch
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        seed=seed,
        save_strategy="no",
        logging_steps=50,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(model=model, args=train_args, train_dataset=train_data, loss=loss)
    trainer.train()
    model.save(out_dir)
