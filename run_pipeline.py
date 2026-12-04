import argparse
import os
import random

import numpy as np
import pandas as pd
import torch

from evaluate_4b import mrr_at_k
from src.bm25_retrieval import BM25Retriever
from src.data_loading import load_papers, load_tweets
from src.dense_retrieval import DenseRetriever
from src.rank_fusion import fuse_all
from src.reranking import CrossEncoderReranker

TOP_N = 5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_preds(tweets, rankings, path):
    df = pd.DataFrame({"post_id": tweets["post_id"], "preds": [r[:TOP_N] for r in rankings]})
    df[["post_id", "preds"]].to_csv(path, sep="\t", index=False)
    print(f"Saved {path}")


def print_scores(name, tweets, rankings):
    gold = dict(zip(tweets["post_id"], tweets["cord_uid"]))
    pred = dict(zip(tweets["post_id"], rankings))
    print(f"{name:<10} dev MRR@1: {mrr_at_k(gold, pred, 1):.4f}   MRR@5: {mrr_at_k(gold, pred, 5):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--data_folder", default="data")
    parser.add_argument("--output_folder", default="predictions")
    parser.add_argument("--dense_model", default="models/dense_finetuned")
    parser.add_argument("--reranker_model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    # best values from tune_on_dev.py
    parser.add_argument("--bm25_k1", type=float, default=0.9)
    parser.add_argument("--bm25_b", type=float, default=0.9)
    parser.add_argument("--candidates_per_retriever", type=int, default=200)
    parser.add_argument("--rrf_k", type=int, default=10)
    parser.add_argument("--rerank_depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_folder, exist_ok=True)

    papers = load_papers(args.data_folder)
    tweets = load_tweets(args.split, args.data_folder)
    queries = tweets["tweet_text"].tolist()
    n_cand = args.candidates_per_retriever
    print(f"{len(papers)} papers, {len(tweets)} {args.split} tweets")

    print("Step 1: BM25")
    bm25_ranks = BM25Retriever(papers, k1=args.bm25_k1, b=args.bm25_b).search(queries, top_k=n_cand)
    # print(bm25_ranks[0][:5])

    print("Step 2: dense retrieval")
    dense_ranks = DenseRetriever(papers, args.dense_model).search(queries, top_k=n_cand)

    print("Step 3: reciprocal rank fusion")
    fused = fuse_all(bm25_ranks, dense_ranks, k=args.rrf_k, top_k=n_cand)

    print("Step 4: cross-encoder re-ranking")
    reranked = CrossEncoderReranker(papers, args.reranker_model).rerank(queries, fused, depth=args.rerank_depth)

    # fusion is final, rest are ablations
    systems = {"bm25": bm25_ranks, "dense": dense_ranks, "predictions": fused, "rerank": reranked}
    for name, ranks in systems.items():
        save_preds(tweets, ranks, os.path.join(args.output_folder, f"{args.split}_{name}.tsv"))
        if args.split == "dev":
            print_scores(name, tweets, ranks)
