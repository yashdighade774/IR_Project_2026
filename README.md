# IR_Project

Information Retrieval course project, 2026. Topic 1: Scientific Claim Source Retrieval.(CLEF 2025 CheckThat! Lab Task 4,Subtask 4b)

## 1. Introduction

Given a tweet that talks about a scientific paper without linking to it, we want to find that paper. Our system searches a fixed collection of 7,718 CORD-19 papers and returns the 5 most likely ones for each tweet, best first. We measure it with MRR@5 metric which means mean reciprocal rank.

Our system works in three stages. First, two retrievers search the whole collection: BM25, which matches words, and a dense retriever that we fine-tuned on the train tweets, which matches meaning. Then we combine their two rankings with Reciprocal Rank Fusion and keep the best 5. We also tried re-scoring the top candidates with a cross-encoder, but on dev it lowered the score.

## 2. Method

Document text: For every paper we join the title and the abstract into one text (`title. abstract`). Missing titles or abstracts are treated as empty strings. The tweets are used as they are.

Step 1, BM25: We lowercase the text and split it into words and numbers, then build an inverted index over all 7,718 papers and score them with BM25 (the Okapi formula, same as `rank_bm25`'s BM25Okapi, but our own version because the library was too slow to tune on dev). For each tweet we keep the top 200 papers.

Step 2, dense retrieval: We start from `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` and fine-tune it on the 12,853 (tweet, correct paper) pairs from train. The loss is MultipleNegativesRankingLoss, so for each tweet the other papers in the same batch act as negatives. We make sure the same paper never shows up twice in a batch, because then it would be counted as a wrong answer for its own tweet. After training, all papers are embedded once, and for each tweet we take the top 200 papers by cosine similarity.

Step 3, rank fusion: We combine the BM25 and dense top-200 lists with Reciprocal Rank Fusion. Each paper gets `1 / (k + rank)` from every list it is in, and we sort by the sum. Papers that both retrievers like end up on top.

Step 4, re-ranking: The top papers from fusion are re-scored by the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, which reads the tweet and the paper together, and we sort them by the new score. On dev this step lowered the score, so it is not part of our final system. We keep it as an ablation.

Hyperparameters: We tuned the retrieval settings with a grid search on dev (`tune_on_dev.py`), one stage at a time, always picking the value with the best dev MRR@5. First BM25 (k1 in 0.9, 1.2, 1.5, 2.0 and b in 0.5, 0.75, 0.9), then fusion on top of the best BM25 (candidates per retriever in 50, 100, 200 and RRF k in 1, 5, 10, 20, 30, 40, 60, 80), then the re-ranking depth on top of the best fusion (5, 10, 20, 30, 50). The fine-tuning settings were not tuned, we used common values. The table below is the best combination the grid search found, and it is the one we used for all our results.

| Setting | Value |
|---|---|
| BM25 k1 / b | 0.9 / 0.9 |
| Candidates per retriever | 200 |
| Dense base model | sentence-transformers/multi-qa-MiniLM-L6-cos-v1 |
| Fine-tuning | 1 epoch, batch size 32, learning rate 2e-5, warmup 10% |
| RRF k | 10 |
| Re-ranking depth | 5 |
| Re-ranker | cross-encoder/ms-marco-MiniLM-L-6-v2, max length 512 |
| Random seed | 42 |

## 3. Results

We picked every setting on dev. Test was scored once, at the end, after the final system was fixed.

| System | Dev MRR@1 | Dev MRR@5 | Test MRR@1 | Test MRR@5 |
|---|---|---|---|---|
| BM25 only | 0.5879 | 0.6287 | 0.4488 | 0.5055 |
| Fine-tuned dense only | 0.5421 | 0.6053 | 0.4461 | 0.5166 |
| BM25 + dense (RRF), final system | **0.6171** | **0.6710** | **0.5021** | **0.5697** |
| BM25 + dense (RRF) + re-ranking | 0.6036 | 0.6648 | 0.5083 | 0.5705 |

Our final system is BM25 + dense with RRF, because it has the best dev score.

On dev, BM25 alone is already a strong baseline and beats the fine-tuned dense model on its own. Combining the two with RRF gives the best result, +4.2 points of MRR@5 over BM25, so the two retrievers clearly find different correct papers. A small RRF k (10) worked best, which means the top few ranks of each list matter most. Re-ranking with the off-the-shelf cross-encoder made things worse at every depth we tried, and the deeper it re-ranked the worse it got (0.6648 at depth 5, 0.6310 at depth 50). Our guess is that it was trained on web search queries (MS MARCO), not on tweets about papers.

On test, all systems score about 10 points lower than on dev, so the test tweets seem harder. The order between them mostly stays the same: fusion is clearly better than BM25 or dense alone (+6.4 points of MRR@5 over BM25). One thing changed: on test the dense model is a bit better than BM25, and re-ranking adds a very small gain (0.5697 to 0.5705) instead of a loss. We kept fusion as the final system anyway, because the choice had to be made on dev.

## 4. Discussion

This project uses most of the ad hoc retrieval part of the course. BM25 comes from the probabilistic retrieval models we studied, together with the basics of text preprocessing (lowercasing, tokenization) and the inverted index idea. The dense retriever is the neural side of the course: we represent tweets and papers as vectors and rank by cosine similarity, like in the vector space model, but with learned embeddings, and we fine-tune it with in-batch negatives on the training pairs. Reciprocal Rank Fusion is the rank fusion method from the course, which lets us use both lexical and semantic matching. The cross-encoder is a re-ranking step on top of a cheaper first stage, the same two-stage setup we saw for neural re-ranking. Lastly, we evaluated everything with MRR, kept a strict split between train, dev and test, and used the ablation rows above to see what each component adds.

## 5. How to run

We ran everything on a laptop with an NVIDIA RTX 3050 (4 GB). It also runs on CPU, just a lot slower.

1. Create a virtual environment and activate it:
  (V.V Important !!)  Please create the Venv inside the folder where you will run the training commands and install all necessary modules in that folder itself.

   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   (On Linux or Colab: `source .venv/bin/activate`.)

3. Install PyTorch with GPU support first, then the rest of the requirements:
   Please Note that the pip command given below installs the cuda enabeld torch for our laptop ,different device may have different version of cuda enabled torch but CUDA torch is required due to enormous runtime on torch which works on CPU.


   ```
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ```

4. The data is already in the repo, in `data/` (see `data/README.md` for the list), so there is nothing to download.

5. Fine-tune the dense retriever on train. You need this before running the pipeline. The fine-tuned model is about 90 MB, which is too big for us to push to GitHub, so it is not in the repo. This command trains it again and saves it to `models/dense_finetuned`, which is where the other scripts look for it:

   ```
   python train_dense_model.py --epochs 1 --batch_size 32 --learning_rate 2e-5 --seed 42
   ```

   We used exactly these settings and seed for our results. GPU training is not fully deterministic, so the dense and fusion scores can come out very slightly different from our table, but they should be very close. Our own prediction files are in `predictions/` to compare against.

6. (Optional) Redo the tuning on dev. It prints the dev score of every setting we tried. The best ones are already the defaults in `run_pipeline.py`:

   ```
   python tune_on_dev.py
   ```

7. Run the pipeline on dev and on test. These are the best settings from the grid search (also the defaults in `run_pipeline.py`), all our results use them:

   ```
   python run_pipeline.py --split dev --bm25_k1 0.9 --bm25_b 0.9 --candidates_per_retriever 200 --rrf_k 10 --rerank_depth 5
   python run_pipeline.py --split test --bm25_k1 0.9 --bm25_b 0.9 --candidates_per_retriever 200 --rrf_k 10 --rerank_depth 5
   ```

   Each run writes four prediction files to `predictions/`, one per row of the results table: `<split>_bm25.tsv`, `<split>_dense.tsv`, `<split>_predictions.tsv` (the final system, BM25 + dense with RRF) and `<split>_rerank.tsv` (final system + re-ranking).

8. Score on dev:

   ```
   python evaluate_4b.py --gold data/subtask4b_query_tweets_dev.tsv --pred predictions/dev_predictions.tsv
   ```

9. Score on test (only once, at the end):

   ```
   python evaluate_4b.py --gold data/subtask4b_query_tweets_test_gold.tsv --pred predictions/test_predictions.tsv
   ```

   For the ablation rows, run the same command with `test_bm25.tsv`, `test_dense.tsv` and `test_rerank.tsv`.

The prediction files are tab-separated with a header and two columns, `post_id` and `preds`. `preds` is a Python list of 5 cord_uid strings, best first.

## 6. Team

| Name | Roll number | Contribution |
|---|---|---|
| Yash Dighade | 24AI10049 | Data loading and the BM25 retriever |
| Puneet Kumar | 24AI10044 | Dense retriever and its fine-tuning on the train tweets |
| Priyanshu Paliwal | 24AI10043 | Cross-encoder re-ranking |
| Devesh Marya | 24AI10024 | Reciprocal Rank Fusion and the experiments on dev |
| Aarjav Desai | 24AI10022 | Evaluation, the pipeline script and the README |
