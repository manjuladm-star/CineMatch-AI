# Run separately to check the recommendation engine and get some actual results.
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import recommend as rec

out = Path(__file__).resolve().parent / "results"
out.mkdir(exist_ok=True)
start = time.perf_counter()
df, matrices = rec.get_model()
print("Model loading time (seconds):", round(time.perf_counter() - start, 3))
print("Movie IDs:", len(df), "unique:", df.id.nunique())
print("CSV matches:", (df.id == df.movie_id).all())
lookup = df.set_index("id")
genre_sets = {i: set(row.genre_names) for i, row in lookup.iterrows()}

# 100 randomly chosen titles, fixed seed so I can repeat the same experiment.
seeds = df.sample(min(100, len(df)), random_state=42).id.tolist()
rows = []
examples = []
for group in rec.groups + ["Popularity baseline"]:
    seen = set()
    diversity = []
    lengths = []
    times = []
    for seed in seeds:
        start = time.perf_counter()
        if group == "Popularity baseline":
            results = [(i, None) for i in rec.popular_movies(df, seed)]
        else:
            results = rec.recommend(df, matrices, seed, group, 5)
        times.append((time.perf_counter() - start) * 1000)
        ids = [i for i, score in results]
        assert seed not in ids
        assert len(ids) == len(set(ids))
        seen.update(ids)
        lengths.append(len(ids))
        # genre Jaccard distance is used as a simple diversity proxy
        distances = []
        for k, a in enumerate(ids):
            for b in ids[k+1:]:
                ga, gb = genre_sets[a], genre_sets[b]
                if ga and gb:
                    distances.append(1 - len(ga & gb) / len(ga | gb))
        if distances:
            diversity.append(np.mean(distances))
        for rank, (mid, score) in enumerate(results, 1):
            examples.append([group, seed, lookup.loc[seed, "title"], rank, mid,
                             lookup.loc[mid, "title"], score])
    rows.append({"group": group, "queries": len(seeds),
                 "coverage_pct": 100 * len(seen) / len(df),
                 "mean_genre_diversity": np.mean(diversity) if diversity else np.nan,
                 "queries_with_diversity": len(diversity),
                 "mean_results": np.mean(lengths),
                 "mean_ranking_ms": np.mean(times)})

result = pd.DataFrame(rows)
result.to_csv(out / "evaluation.csv", index=False)
pd.DataFrame(examples, columns=["group", "seed_id", "seed_title", "rank",
                                    "movie_id", "title", "cosine_similarity"]).to_csv(out / "recommendations.csv", index=False)
print(result.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(result.group, result.coverage_pct, color="#467fb4")
ax.set_xlabel("Catalogue coverage (%)")
ax.set_title("Coverage across 100 selected movie queries")
fig.tight_layout()
fig.savefig(out / "coverage.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(result.group, result.mean_genre_diversity, color="#159578")
ax.set_xlim(0, 1)
ax.set_xlabel("Mean genre Jaccard distance")
ax.set_title("Recommendation list diversity")
fig.tight_layout()
fig.savefig(out / "diversity.png", dpi=150)
plt.close(fig)
print("Results saved in:", out)
print("Precision, recall and NDCG need independent relevance judgements and are not claimed here.")
