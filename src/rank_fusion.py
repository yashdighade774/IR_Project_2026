from collections import defaultdict


def rrf(rankings, k=60, top_k=100):
    # 1 / (k + rank)
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, uid in enumerate(ranking, start=1):
            scores[uid] += 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)[:top_k]


def fuse_all(bm25_ranks, dense_ranks, k=60, top_k=100):
    return [rrf([a, b], k=k, top_k=top_k) for a, b in zip(bm25_ranks, dense_ranks)]
