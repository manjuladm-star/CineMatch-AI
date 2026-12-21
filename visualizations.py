# Extra graphs for the project report and the dashboard
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import recommend as rec

out = Path(__file__).resolve().parent / 'results'
out.mkdir(exist_ok=True)


def save(name, title, xlabel='', ylabel=''):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out / (name + '.png'), dpi=150)
    plt.close()


def make_graphs():
    df, matrices = rec.get_model()
    df['year'] = pd.to_datetime(df.release_date, errors='coerce').dt.year
    fields = ['budget', 'revenue', 'popularity', 'runtime', 'vote_average', 'vote_count', 'year']
    df[fields].describe().T.to_csv(out / 'dataset_statistics.csv')
    counts = df.genre_names.explode().dropna().value_counts()
    counts.rename('movies').to_csv(out / 'genre_counts.csv')
    plt.figure(figsize=(9, 6))
    counts.sort_values().plot.barh(color='teal')
    save('genre_distribution', 'Movies by genre (multiple genres per movie)', 'Movie count')

    plt.figure(figsize=(9, 4))
    df.year.dropna().astype(int).value_counts().sort_index().plot(color='darkcyan')
    save('release_years', 'Movie releases by year', 'Year', 'Movies')

    for field, label in [('vote_average','Audience rating'), ('runtime','Runtime (minutes)'), ('popularity','Popularity')]:
        plt.figure(figsize=(8, 4))
        values = df[field].dropna()
        if field == 'runtime':
            values = values[values > 0]
        if field == 'popularity':
            values = np.log1p(values)
            label = 'log(1 + popularity)'
        plt.hist(values, bins=25, color='steelblue', edgecolor='white')
        save(field + '_distribution', label + ' distribution', label, 'Movies')

    money = df[(df.budget > 0) & (df.revenue > 0)]
    plt.figure(figsize=(8, 5))
    plt.scatter(money.budget, money.revenue, alpha=.45, s=15, color='teal')
    plt.xscale('log'); plt.yscale('log')
    save('budget_revenue', 'Budget versus revenue (positive values only)', 'Budget (USD)', 'Revenue (USD)')
    corr = df[fields].corr(method='spearman')
    corr.to_csv(out / 'correlations.csv')
    plt.figure(figsize=(8, 6))
    plt.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
    plt.colorbar(label='Spearman correlation')
    plt.xticks(range(len(fields)), fields, rotation=45, ha='right')
    plt.yticks(range(len(fields)), fields)
    for i in range(len(fields)):
        for j in range(len(fields)):
            plt.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center', fontsize=8)
    save('correlation_heatmap', 'Numerical feature correlations')

    validation = pd.read_csv(rec.data_folder / 'distribution_validation.csv')
    labels = validation.feature + ' / ' + validation.band
    x = np.arange(len(labels))
    plt.figure(figsize=(13, 5))
    plt.bar(x-.2, validation.original_pct, .4, label='Original')
    plt.bar(x+.2, validation.sample_pct, .4, label='Subset')
    plt.xticks(x, labels, rotation=65, ha='right', fontsize=8)
    plt.legend()
    save('sampling_comparison', 'Original and reduced dataset distribution bands', '', 'Percentage')

    # Test more than one recommendation list size on the same queries.
    seeds = df.sample(100, random_state=42).id.tolist()
    lookup = df.set_index('id')
    rows = []
    for group in rec.groups:
        lists = [rec.recommend(df, matrices, seed, group, 25) for seed in seeds]
        for k in [1, 5, 10, 15, 25]:
            seen = set(); scores = []; overlap = []; lengths = []
            for seed, results in zip(seeds, lists):
                results = results[:k]
                lengths.append(len(results))
                for mid, score in results:
                    seen.add(mid); scores.append(score)
                    a = set(lookup.loc[seed, 'genre_names'])
                    b = set(lookup.loc[mid, 'genre_names'])
                    if a and b:
                        overlap.append(len(a & b)/len(a | b))
            rows.append([group,k,100*len(seen)/len(df),np.mean(scores) if scores else np.nan,np.mean(overlap) if overlap else np.nan,100*np.mean(np.array(lengths)==k),np.mean(lengths)])
    metrics = pd.DataFrame(rows, columns=['group','k','coverage_pct','mean_similarity','mean_seed_genre_overlap','full_list_pct','mean_results'])
    metrics.to_csv(out / 'top_k_evaluation.csv', index=False)
    for field, title in [('coverage_pct','Catalogue coverage (%)'),('mean_similarity','Mean cosine similarity'),('full_list_pct','Queries returning full list (%)'),('mean_seed_genre_overlap','Mean seed-to-result genre overlap')]:
        plt.figure(figsize=(9,5))
        for group, part in metrics.groupby('group', sort=False):
            plt.plot(part.k, part[field], marker='o', label=group)
        plt.legend(fontsize=8)
        save('top_k_'+field, title+' by list size', 'Requested recommendations (K)', title)

    # Compare similarity distributions without self-matches.
    plt.figure(figsize=(9,5))
    for group in rec.groups:
        mat = matrices[group]
        vals = mat[np.triu_indices(len(df), k=1)]
        plt.hist(vals, bins=np.linspace(0,1,26), histtype='step', density=True, label=group)
    plt.yscale('log'); plt.legend(fontsize=8)
    save('pairwise_similarity', 'Pairwise similarity across feature groups', 'Cosine similarity', 'Density (log scale)')
    print(metrics[metrics.k==5].round(3).to_string(index=False))
    print('Extra graphs saved in', out)


if __name__ == '__main__':
    make_graphs()
