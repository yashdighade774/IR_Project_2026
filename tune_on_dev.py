import argparse
import itertools

from evaluate_4b import mrr_at_k
from src.bm25_retrieval import BM25Retriever
from src.data_loading import load_papers, load_tweets
from src.dense_retrieval import DenseRetriever
from src.rank_fusion import fuse_all
from src.reranking import CrossEncoderReranker

K1_VALUES = [0.9, 1.2, 1.5, 2.0]
B_VALUES = [0.5, 0.75, 0.9]
CAND_VALUES = [50, 100, 200]
RRF_K_VALUES = [1, 5, 10, 20, 30, 40, 60, 80]
DEPTH_VALUES = [5, 10, 20, 30, 50]


def dev_scores(dev, rankings):
    gold = dict(zip(dev["post_id"], dev["cord_uid"]))
    pred = dict(zip(dev["post_id"], rankings))
    return mrr_at_k(gold, pred, 1), mrr_at_k(gold, pred, 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", default="data")
    parser.add_argument("--dense_model", default="models/dense_finetuned")
    parser.add_argument("--reranker_model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()

    papers = load_papers(args.data_folder)
    dev = load_tweets("dev", args.data_folder)
    queries = dev["tweet_text"].tolist()
    max_cand = max(CAND_VALUES)

    # tune one stage at a time
    print("BM25: k1, b -> dev MRR@1, MRR@5")
    best_bm25 = None
    for k1, b in itertools.product(K1_VALUES, B_VALUES):
        ranks = BM25Retriever(papers, k1=k1, b=b).search(queries, top_k=max_cand)
        m1, m5 = dev_scores(dev, ranks)
        print(f"  k1={k1:<4} b={b:<5} {m1:.4f}  {m5:.4f}")
        if best_bm25 is None or m5 > best_bm25["mrr5"]:
            best_bm25 = {"k1": k1, "b": b, "mrr5": m5, "ranks": ranks}
    print(f"best BM25: k1={best_bm25['k1']} b={best_bm25['b']}")

    dense_ranks = DenseRetriever(papers, args.dense_model).search(queries, top_k=max_cand)

    print("Fusion: candidates per retriever, rrf_k -> dev MRR@1, MRR@5")
    best_fusion = None
    for n, k in itertools.product(CAND_VALUES, RRF_K_VALUES):
        fused = fuse_all(
            [r[:n] for r in best_bm25["ranks"]],
            [r[:n] for r in dense_ranks],
            k=k,
            top_k=n,
        )
        m1, m5 = dev_scores(dev, fused)
        print(f"  candidates={n:<4} rrf_k={k:<3} {m1:.4f}  {m5:.4f}")
        if best_fusion is None or m5 > best_fusion["mrr5"]:
            best_fusion = {"n": n, "k": k, "mrr5": m5, "ranks": fused}
    print(f"best fusion: candidates={best_fusion['n']} rrf_k={best_fusion['k']}")

    print("Re-ranking on top of the best fusion: depth -> dev MRR@1, MRR@5")
    reranker = CrossEncoderReranker(papers, args.reranker_model)
    for depth in DEPTH_VALUES:
        reranked = reranker.rerank(queries, best_fusion["ranks"], depth=depth)
        m1, m5 = dev_scores(dev, reranked)
        print(f"  depth={depth:<3} {m1:.4f}  {m5:.4f}")
