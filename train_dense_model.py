import argparse

from src.data_loading import load_papers, load_tweets
from src.dense_retrieval import fine_tune

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", default="data")
    parser.add_argument("--base_model", default="sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
    parser.add_argument("--output_folder", default="models/dense_finetuned")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    papers = load_papers(args.data_folder)
    train = load_tweets("train", args.data_folder)
    print(f"Fine-tuning {args.base_model} on {len(train)} train tweets")

    fine_tune(
        base_model=args.base_model,
        train_tweets=train,
        papers=papers,
        out_dir=args.output_folder,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        seed=args.seed,
    )
    print(f"Saved the fine-tuned model to {args.output_folder}")
