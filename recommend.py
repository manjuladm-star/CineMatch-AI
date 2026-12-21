import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

folder = Path(__file__).resolve().parent
data_folder = folder / "data"
cache_file = folder / "model" / "similarity.npz"
movies_file = data_folder / "tmdb_5000_movies.csv"
credits_file = data_folder / "tmdb_5000_credits.csv"

groups = ["Overview", "Genres", "Keywords", "Cast and director", "Production companies"]


# these values are stored as JSON lists inside both CSVs
def read_list(value):
    try:
        items = json.loads(value)
        if isinstance(items, list):
            return items
    except (TypeError, ValueError):
        pass
    return []


def names(value, limit=None):
    items = read_list(value)
    if limit is not None:
        items = items[:limit]
    return [x["name"] for x in items if isinstance(x, dict) and x.get("name")]


def director(value):
    for person in read_list(value):
        if person.get("job") == "Director":
            return person.get("name", "")
    return ""


def joined(items):
    # keep multiword names together (e.g. Science Fiction)
    return " ".join("".join(x.lower().split()) for x in items)


def load_movies():
    movies = pd.read_csv(movies_file)
    credits = pd.read_csv(credits_file)

    if movies["id"].duplicated().any() or credits["movie_id"].duplicated().any():
        raise ValueError("Duplicate movie IDs found in the CSV files")
    if set(movies.id) != set(credits.movie_id):
        raise ValueError("Movie and credits IDs do not match")

    df = movies.merge(credits[["movie_id", "cast", "crew"]],
                      left_on="id", right_on="movie_id", validate="one_to_one")
    df = df.reset_index(drop=True)
    df["overview"] = df["overview"].fillna("")
    df["genre_names"] = df.genres.apply(names)
    df["keyword_names"] = df.keywords.apply(names)
    df["cast_names"] = df.cast.apply(lambda x: names(x, 5))
    df["director_name"] = df.crew.apply(director)
    df["company_names"] = df.production_companies.apply(names)
    return df


def get_fingerprint():
    h = hashlib.sha256()
    h.update(b"cinematch-v1-five-feature-groups")
    for file in [movies_file, credits_file]:
        h.update(file.read_bytes())
    return h.hexdigest()


def prepare_model(df):
    texts = [
        df.overview,
        df.genre_names.apply(joined),
        df.keyword_names.apply(joined),
        pd.Series([joined(c + ([d] if d else []))
                   for c, d in zip(df.cast_names, df.director_name)]),
        df.company_names.apply(joined)
    ]
    matrices = {}
    for group, text in zip(groups, texts):
        cv = CountVectorizer(max_features=5000, stop_words="english")
        try:
            vectors = cv.fit_transform(text).astype(np.float32)
            matrices[group] = cosine_similarity(vectors)
            print(group, matrices[group].shape, "vocabulary:", vectors.shape[1])
        except ValueError as ex:
            if "empty vocabulary" not in str(ex):
                raise
            matrices[group] = np.zeros((len(df), len(df)), dtype=np.float32)
    return matrices


def get_model(force=False):
    df = load_movies()
    fingerprint = get_fingerprint()
    if cache_file.exists() and not force:
        try:
            with np.load(cache_file, allow_pickle=False) as saved:
                if str(saved["fingerprint"].item()) == fingerprint and np.array_equal(saved["ids"], df.id):
                    matrices = {g: saved[g] for g in groups}
                    if all(m.shape == (len(df), len(df)) for m in matrices.values()):
                        return df, matrices
        except (ValueError, OSError, KeyError):
            pass

    matrices = prepare_model(df)
    cache_file.parent.mkdir(exist_ok=True)
    temp = cache_file.with_suffix(".tmp.npz")
    np.savez_compressed(temp, ids=df.id.to_numpy(), fingerprint=fingerprint, **matrices)
    temp.replace(cache_file)
    return df, matrices


def recommend(df, matrices, movie_id, group, count=5):
    matches = df.index[df.id == movie_id]
    if len(matches) == 0:
        return []
    idx = matches[0]
    scores = matrices[group][idx]
    # sorting the scores from highest to lowest, ignoring the movie itself
    order = np.argsort(-scores, kind="stable")
    results = []
    for i in order:
        if i == idx or scores[i] <= 0:
            continue
        results.append((int(df.iloc[i].id), float(scores[i])))
        if len(results) == min(count, 25):
            break
    return results


def popular_movies(df, movie_id=None, count=5):
    result = df[df.id != movie_id].sort_values(["popularity", "vote_count"], ascending=False)
    return result.head(count).id.tolist()


if __name__ == "__main__":
    df, matrices = get_model(force=True)
    print("Movies loaded:", len(df))
    print("Saved the five similarity matrices in", cache_file)
    movie = df.sort_values("popularity", ascending=False).iloc[0]
    print("Example:", movie.title)
    for group in groups:
        print("\n", group)
        for mid, score in recommend(df, matrices, movie.id, group):
            title = df.loc[df.id == mid, "title"].iloc[0]
            print(title, round(score, 3))
