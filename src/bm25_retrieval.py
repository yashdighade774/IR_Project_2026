import math
import re
from collections import Counter, defaultdict

import numpy as np


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, papers, k1=1.5, b=0.75, epsilon=0.25):
        self.paper_ids = papers["cord_uid"].tolist()
        tokenized_papers = [tokenize(paper_text) for paper_text in papers["paper_text"]]
        number_of_papers = len(tokenized_papers)

        paper_lengths = np.array([len(tokens) for tokens in tokenized_papers], dtype=float)
        length_normalization = k1 * (1 - b + b * paper_lengths / paper_lengths.mean())

        # inverted index: word -> (papers that contain it, how often it appears in each)
        postings = defaultdict(lambda: ([], []))
        for paper_position, tokens in enumerate(tokenized_papers):
            for word, term_frequency in Counter(tokens).items():
                postings[word][0].append(paper_position)
                postings[word][1].append(term_frequency)

        idf_by_word = {
            word: math.log(number_of_papers - len(positions) + 0.5) - math.log(len(positions) + 0.5)
            for word, (positions, _) in postings.items()
        }
        # same as rank_bm25's BM25Okapi: very common words get a small positive idf instead of a negative one
        average_idf = sum(idf_by_word.values()) / len(idf_by_word)
        idf_by_word = {
            word: idf if idf >= 0 else epsilon * average_idf for word, idf in idf_by_word.items()
        }

        self.weighted_postings = {}
        for word, (positions, term_frequencies) in postings.items():
            positions = np.array(positions)
            term_frequencies = np.array(term_frequencies, dtype=float)
            weights = idf_by_word[word] * term_frequencies * (k1 + 1) / (
                term_frequencies + length_normalization[positions]
            )
            self.weighted_postings[word] = (positions, weights)
        self.number_of_papers = number_of_papers

    def search(self, tweet_texts, top_k=100):
        ranked_paper_ids_per_tweet = []
        for tweet_text in tweet_texts:
            paper_scores = np.zeros(self.number_of_papers)
            for word in tokenize(tweet_text):
                if word in self.weighted_postings:
                    positions, weights = self.weighted_postings[word]
                    paper_scores[positions] += weights
            best_paper_positions = np.argsort(-paper_scores)[:top_k]
            ranked_paper_ids_per_tweet.append(
                [self.paper_ids[position] for position in best_paper_positions]
            )
        return ranked_paper_ids_per_tweet
