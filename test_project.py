# Simple checks before running the app
from pathlib import Path
import tempfile
import numpy as np
import recommend as rec
import accounts


df, matrices = rec.get_model()
assert len(df) == 1500
assert df.id.is_unique
assert (df.id == df.movie_id).all()
print("PASS: Dataset and credit IDs match")

for group in rec.groups:
    mat = matrices[group]
    assert mat.shape == (1500, 1500)
    assert np.isfinite(mat).all()
    assert mat.min() >= -0.00001 and mat.max() <= 1.00001
    assert np.allclose(mat, mat.T, atol=0.00001)
    for seed in df.sample(20, random_state=42).id:
        results = rec.recommend(df, matrices, seed, group, 25)
        assert len(results) <= 25
        assert seed not in [mid for mid, score in results]
        assert all(results[k][1] >= results[k+1][1] for k in range(len(results)-1))
    print("PASS:", group)

assert rec.recommend(df, matrices, -9999, rec.groups[0]) == []
assert len(rec.popular_movies(df)) == 5
print("PASS: Invalid title and popularity baseline")

with tempfile.TemporaryDirectory() as tmp:
    accounts.db_file = Path(tmp) / "test.db"
    accounts.init_db()
    assert not accounts.register("x", "wrong", "short")[0]
    assert accounts.register("demo", "demo@example.invalid", "testpassword123")[0]
    assert not accounts.register("DEMO", "demo@example.invalid", "anotherpass")[0]
    assert accounts.login("demo", "testpassword123") == "demo"
    assert accounts.login("demo", "wrongpassword") is None
    assert accounts.login("' OR '1'='1", "wrong") is None
    accounts.update_profile("demo", 21, "Prefer not to say")
    assert accounts.profile("demo")[1] == 21
print("PASS: Account registration, login and profile")
print("All core checks completed successfully.")
