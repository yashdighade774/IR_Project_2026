from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(self, papers, model_name, max_length=512, batch_size=32):
        self.text_by_id = dict(zip(papers["cord_uid"], papers["paper_text"]))
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length)

    def rerank(self, queries, rankings, depth=30):
        pairs = []
        for q, ranking in zip(queries, rankings):
            for uid in ranking[:depth]:
                pairs.append((q, self.text_by_id[uid]))

        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=True)

        results = []
        j = 0
        for ranking in rankings:
            candidates = ranking[:depth]
            cand_scores = scores[j : j + len(candidates)]
            j += len(candidates)
            # print(cand_scores)
            top = [uid for _, uid in sorted(zip(cand_scores, candidates), key=lambda x: x[0], reverse=True)]
            # rest keep fusion order
            results.append(top + ranking[depth:])
        return results
