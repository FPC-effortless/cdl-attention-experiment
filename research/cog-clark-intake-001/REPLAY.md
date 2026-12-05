Use Python 3.12 or newer (stdlib only):
```
git clone https://github.com/belindal/ERASE.git upstream
git -C upstream checkout b93f898780b3cf40fedd4e9a00c51af9a27688bc
python audit.py upstream/CLARK_news/full
```
RESULTS.json records input hashes, coverage and retrieval hit counts. ranks.jsonl contains only hashed question IDs, cutoff, slice and retrieval ranks. Do not commit upstream article text. The bootstrap PRNG seed is 107.
