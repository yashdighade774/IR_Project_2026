import os

import pandas as pd

COLLECTION_FILE_NAME = "subtask4b_collection_data.pkl"

# test gold is not listed here on purpose, it is only used by evaluate_4b.py at the end
TWEET_FILE_NAMES = {
    "train": "subtask4b_query_tweets_train.tsv",
    "dev": "subtask4b_query_tweets_dev.tsv",
    "test": "subtask4b_query_tweets_test.tsv",
}


def load_paper_collection(data_folder):
    papers = pd.read_pickle(os.path.join(data_folder, COLLECTION_FILE_NAME))
    papers = papers.reset_index(drop=True)
    papers["cord_uid"] = papers["cord_uid"].astype(str)

    titles = papers["title"].fillna("").astype(str)
    abstracts = papers["abstract"].fillna("").astype(str)
    papers["paper_text"] = titles + ". " + abstracts
    return papers


def load_tweets(split_name, data_folder):
    tweet_file_path = os.path.join(data_folder, TWEET_FILE_NAMES[split_name])
    return pd.read_csv(tweet_file_path, sep="\t", dtype=str)
