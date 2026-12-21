import os
from pathlib import Path
import requests
import pandas as pd
import streamlit as st
import recommend as rec
import accounts

st.set_page_config(page_title="CineMatch AI", page_icon="🎬", layout="wide")
accounts.init_db()

# model is built the first time, after that Streamlit keeps it in memory
@st.cache_resource
def load_data(fingerprint):
    return rec.get_model()


@st.cache_data(ttl=3600, show_spinner=False)
def tmdb_movie(movie_id):
    token = os.getenv("TMDB_READ_TOKEN", "").strip()
    if not token:
        return {}
    try:
        r = requests.get("https://api.themoviedb.org/3/movie/" + str(movie_id),
                         headers={"Authorization": "Bearer " + token},
                         params={"language": "en-US", "append_to_response": "credits"}, timeout=5)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return {}


@st.cache_data(ttl=3600, show_spinner=False)
def tmdb_person(person_id):
    token = os.getenv("TMDB_READ_TOKEN", "").strip()
    if not token:
        return {}
    try:
        r = requests.get("https://api.themoviedb.org/3/person/" + str(person_id),
                         headers={"Authorization": "Bearer " + token}, timeout=5)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError):
        return {}


for key, value in {"user": None, "favourites": [], "recent": []}.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.title("🎬 CineMatch AI")
st.caption("Discover films based on the movies you like.")

if not st.session_state.user:
    tab1, tab2 = st.tabs(["Login", "Create account"])
    with tab1:
        with st.form("login"):
            user = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
        if submitted:
            name = accounts.login(user, password)
            if name:
                st.session_state.user = name
                st.session_state.favourites = []
                st.session_state.recent = []
                st.rerun()
            else:
                st.error("Incorrect username or password.")
    with tab2:
        with st.form("register"):
            user = st.text_input("Choose a username")
            email = st.text_input("Email")
            password = st.text_input("Choose a password", type="password")
            submitted = st.form_submit_button("Register")
        if submitted:
            ok, msg = accounts.register(user, email, password)
            if ok:
                st.success(msg)
            else:
                st.error(msg)
    st.info("This local demo stores your account in SQLite. Favourites and recent selections last only for this login session.")
    st.stop()

with st.spinner("Loading movie catalogue..."):
    df, matrices = load_data(rec.get_fingerprint())
movies = df.set_index("id", drop=False)


def movie_label(mid):
    row = movies.loc[mid]
    year = str(row.release_date)[:4] if pd.notna(row.release_date) else "Unknown year"
    return f"{row.title} ({year})"


def show_small(mid, score=None):
    row = movies.loc[mid]
    st.write("**" + movie_label(mid) + "**")
    st.caption("Rating: " + str(row.vote_average) + "/10 · " + ", ".join(row.genre_names[:2]))
    if score is not None:
        st.caption(f"Cosine similarity: {score:.3f}")


st.sidebar.write("Logged in as " + st.session_state.user)
page = st.sidebar.radio("Go to", ["Browse movies", "Recommendations", "Favourites", "Recent selections", "My profile", "Dataset overview", "Visual analytics"])
if st.sidebar.button("Logout"):
    st.session_state.user = None
    st.session_state.favourites = []
    st.session_state.recent = []
    for key in ("recommend_movie", "browse_movie"):
        st.session_state.pop(key, None)
    st.rerun()
st.sidebar.caption(f"{len(df):,} movies · Content-based filtering")
st.sidebar.caption("Favourites and recent selections are session-only.")

if page in ["Browse movies", "Recommendations"]:
    st.header(page)
    options = df.sort_values("title").id.tolist()
    if page == "Browse movies":
        genre = st.selectbox("Filter by genre", ["All"] + sorted(set(g for gs in df.genre_names for g in gs)))
        if genre != "All":
            options = [i for i in options if genre in movies.loc[i].genre_names]
    mid = st.selectbox("Select a movie", options, format_func=movie_label,
                       key="browse_movie" if page == "Browse movies" else "recommend_movie")
    if mid is not None:
        row = movies.loc[mid]
        st.subheader(movie_label(mid))
        details = tmdb_movie(mid)
        left, right = st.columns([1, 3])
        with left:
            if details.get("poster_path"):
                st.image("https://image.tmdb.org/t/p/w342" + details["poster_path"])
            else:
                st.info("Poster unavailable")
        with right:
            st.write(row.overview or "No overview available.")
            st.write("**Genre:** " + (", ".join(row.genre_names) or "Not available"))
            st.write("**Director:** " + (row.director_name or "Not available"))
            st.write("**Cast:** " + (", ".join(row.cast_names) or "Not available"))
            st.write("**Production:** " + (", ".join(row.company_names) or "Not available"))
            a, b, c = st.columns(3)
            a.metric("Rating", str(row.vote_average) + "/10")
            b.metric("Runtime", f"{row.runtime:.0f} min" if pd.notna(row.runtime) and row.runtime > 0 else "Unknown")
            c.metric("Popularity", f"{row.popularity:.1f}")
            if st.button("Add to favourites"):
                if mid not in st.session_state.favourites:
                    st.session_state.favourites.append(mid)
                st.success("Movie saved in this session.")
        recent = st.session_state.recent
        if mid in recent:
            recent.remove(mid)
        recent.insert(0, mid)
        st.session_state.recent = recent[:20]

        cast = details.get("credits", {}).get("cast", [])[:5]
        if cast:
            with st.expander("Cast information from TMDB"):
                person = st.selectbox("Choose a cast member", cast, format_func=lambda p: p.get("name", "Unknown"))
                if st.button("Get biography"):
                    bio = tmdb_person(person["id"])
                    st.write(bio.get("biography") or "Biography unavailable.")

        if page == "Recommendations":
            st.subheader("Related movies")
            st.caption("Five feature groups; up to five positive-similarity matches in each. Scores are similarity, not predicted viewer ratings.")
            for group in rec.groups:
                st.markdown("### " + group)
                results = rec.recommend(df, matrices, mid, group, 25)[:5]
                if not results:
                    st.info("No positive matches in this feature group.")
                else:
                    cols = st.columns(len(results))
                    for col, (movie_id, score) in zip(cols, results):
                        with col:
                            show_small(movie_id, score)
                    st.divider()
            with st.expander("Popularity baseline (not personalised)"):
                for movie_id in rec.popular_movies(df, mid):
                    show_small(movie_id)

elif page == "Favourites":
    st.header("My favourites")
    if not st.session_state.favourites:
        st.info("No favourites yet. Add a movie from the browse page.")
    for mid in list(st.session_state.favourites):
        if mid not in movies.index:
            continue
        a, b = st.columns([4, 1])
        with a:
            show_small(mid)
        with b:
            if st.button("Remove", key=f"remove_{mid}"):
                st.session_state.favourites.remove(mid)
                st.rerun()

elif page == "Recent selections":
    st.header("Recently viewed")
    if not st.session_state.recent:
        st.info("You have not selected a movie during this session.")
    for mid in st.session_state.recent:
        if mid in movies.index:
            show_small(mid)
    if st.button("Clear history"):
        st.session_state.recent = []
        st.rerun()

elif page == "My profile":
    st.header("My profile")
    email, age, gender = accounts.profile(st.session_state.user)
    st.write("Username:", st.session_state.user)
    st.write("Email:", email)
    choices = ["Prefer not to say", "Female", "Male", "Other"]
    with st.form("profile"):
        age = st.number_input("Age (0 = not provided)", 0, 120, value=age or 0)
        gender = st.selectbox("Gender (optional)", choices, index=choices.index(gender) if gender in choices else 0)
        if st.form_submit_button("Save profile"):
            accounts.update_profile(st.session_state.user, age, gender)
            st.success("Profile updated.")

elif page == "Dataset overview":
    st.header("Dataset overview")
    a, b, c = st.columns(3)
    a.metric("Movies", len(df))
    b.metric("Matched credit records", df.movie_id.nunique())
    c.metric("Feature groups", len(rec.groups))
    st.write("Original source: TMDB 5000 movie and credits data. This project uses the supplied 1,500-record representative subset.")
    counts = pd.Series([g for gs in df.genre_names for g in gs]).value_counts()
    st.bar_chart(counts)
    st.subheader("Ratings distribution")
    st.bar_chart(df.vote_average.round().value_counts().sort_index())
    st.subheader("Low, medium and high distribution comparison")
    validation = pd.read_csv(rec.data_folder / "distribution_validation.csv")
    st.dataframe(validation[["feature", "band", "original_pct", "sample_pct"]], hide_index=True)
    st.caption("These figures compare the supplied subset with its original catalogue; they are not recommendation accuracy results.")

elif page == "Visual analytics":
    st.header("Visual analytics and evaluation")
    folder = Path(__file__).resolve().parent / "results"
    tabs = st.tabs(["Movie data", "Recommendation performance", "Sampling validation"])
    sections = [
        ["genre_distribution", "release_years", "vote_average_distribution", "runtime_distribution", "popularity_distribution", "budget_revenue", "correlation_heatmap"],
        ["coverage", "diversity", "top_k_coverage_pct", "top_k_mean_similarity", "top_k_full_list_pct", "top_k_mean_seed_genre_overlap", "pairwise_similarity"],
        ["sampling_comparison"]
    ]
    for tab, files in zip(tabs, sections):
        with tab:
            for name in files:
                image = folder / (name + ".png")
                if image.exists():
                    st.image(str(image), caption=name.replace("_", " ").title())
                else:
                    st.info("Run evaluate.py and visualizations.py to generate the graphs.")
    with tabs[1]:
        file = folder / "top_k_evaluation.csv"
        if file.exists():
            k = st.selectbox("Recommendation list size", [1, 5, 10, 15, 25], index=1)
            metrics = pd.read_csv(file)
            st.dataframe(metrics[metrics.k == k].round(3), hide_index=True)
        st.caption("Genre overlap and cosine similarity are descriptive proxies, not independently measured relevance or accuracy.")

st.caption("Movie data: TMDB 5000 dataset. Optional external details: TMDB API. No endorsement by TMDB.")
