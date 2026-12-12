"""CatBoost delta model for each user's ratings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from tqdm import tqdm

from scripts.results import (BROOK1, BROOK1_BLUE, BROOK1_MUSTARD, BROOK1_RED, set_stata_like_style) # colors from ggtrout

SEEDS = range(42, 47)
TQDM_FORMAT = "{n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
CAT_PARAMS = {'boosting_type': 'Plain', 'max_ctr_complexity': 1, 'thread_count': -1}

COLLAB_FEATURES = ['other_mean_shrunk', 'adjusted_other_mean', 'similar_rating', 'similar_weight']
TOP_FEATURES = ( 'similar_rating', 'other_mean_shrunk', 'adjusted_other_mean', 'rating_ratio', 'release_year',
    'director_1', '5.0_ratings', 'similar_weight', 'genre_1', 'rating_skew', 'rating_std_dev',
    'duration_mins', 'actor_1', 'like_view_ratio', 'rating_entropy', '0.5_ratings', 'avg_rating',
    '3.5_ratings', '1.0_ratings', 'country_1', '3.0_ratings', '4.5_ratings', 'fans',
    '2.0_ratings', '1.5_ratings')
COLLAB_RATINGS = None
COLLAB_USER_MEANS = None


def build_features(user_ratings, metadata):
    df = user_ratings.merge(metadata, on='url', how='left')

    initial_count = len(df)
    df = df.dropna(subset=['user_rating', 'avg_rating', 'total_ratings', 'rating_std_dev'])
    if len(df) < initial_count:
        print(f"Warning: {initial_count - len(df)} movies dropped due to missing data")

    y = df.pop('user_rating').to_numpy(dtype=float)
    df.pop('user_like')
    urls = df['url'].to_numpy()
    df.rename(columns={'year_y': 'release_year'}, inplace=True)
    df.drop(
        columns=[
            'title_x', 'year_x', 'title_y', 'url', 'user_review',
            'negative', 'neutral', 'positive', 'polarity', 'irony',
            'tmdb_id'
        ],
        errors='ignore',
        inplace=True)

    count_columns = [col for col in df if col.startswith('rating_') and col.endswith('_count')]
    renamed = {
        col: f"{col.removeprefix('rating_').removesuffix('_count')}_ratings"
        for col in count_columns
    }
    df.rename(columns=renamed, inplace=True)
    count_columns = list(renamed.values())
    counts = df[count_columns].sum(axis=1).replace(0, np.nan)
    df[count_columns] = df[count_columns].div(counts, axis=0)
    shares = df[count_columns].where(df[count_columns] > 0)
    df['rating_entropy'] = -(shares * np.log(shares)).sum(axis=1)

    ratings = np.arange(0.5, 5.01, 0.5)
    probabilities = df[count_columns].to_numpy(dtype=float)
    mean = (probabilities * ratings).sum(axis=1)
    variance = (probabilities * (ratings - mean[:, None]) ** 2).sum(axis=1)
    df['rating_skew'] = (
        probabilities * (ratings - mean[:, None]) ** 3
    ).sum(axis=1) / np.maximum(variance, 1e-12) ** 1.5
    categorical = list(df.select_dtypes(include='str').columns)
    for col in categorical:
        df[col] = df[col].fillna('__missing__').astype(str)
    df['_url'] = urls

    return df, y, categorical


def fit_model(train_x, train_y, test_x, categorical, seed, return_model=False):
    train_x = train_x[list(TOP_FEATURES)]
    test_x = test_x[list(TOP_FEATURES)]
    categorical = [column for column in categorical if column in TOP_FEATURES]

    model = CatBoostRegressor(
        iterations=1200, depth=6, learning_rate=0.015,
        l2_leaf_reg=10, loss_function='RMSE', random_seed=seed,
        verbose=False, allow_writing_files=False, **CAT_PARAMS
    ).fit(
        train_x,
        train_y - train_x['avg_rating'].to_numpy(),
        cat_features=categorical
    )
    prediction = model.predict(test_x) + test_x['avg_rating'].to_numpy()
    return (prediction, model) if return_model else prediction


def score(y_true, prediction):
    prediction = np.clip(np.round(prediction * 2) / 2, 0.5, 5.0)
    return {
        'R2': r2_score(y_true, prediction),
        'mean_error': mean_absolute_error(y_true, prediction),
        'hit_rate': np.mean(prediction == y_true) * 100,
        'hit_rate±05': np.mean(np.abs(prediction - y_true) <= 0.5) * 100,
        'hit_rate±1': np.mean(np.abs(prediction - y_true) <= 1.0) * 100}


def load_collaborative_data():
    global COLLAB_RATINGS, COLLAB_USER_MEANS
    frames = []
    for path in Path('out/user_ratings').glob('movies_*.csv'):
        data = pd.read_csv(path, usecols=['url', 'user_rating'])
        user = path.stem.removeprefix('movies_')
        if ' copy' in user.lower(): # ignoring duplicated profiles
            continue
        data['user'] = user
        frames.append(data)
    ratings = pd.concat(frames, ignore_index=True)
    COLLAB_RATINGS = ratings.pivot(
        index='user', columns='url', values='user_rating'
    )
    COLLAB_USER_MEANS = COLLAB_RATINGS.mean(axis=1)


def collaborative_features(profile_urls, profile_ratings, query_urls, target_user):
    profile = pd.Series(profile_ratings, index=profile_urls, dtype=float)
    target_mean = profile.mean()
    # Exclude target ratings from collaborative features.
    other_users = COLLAB_RATINGS.index[
        COLLAB_RATINGS.index.str.casefold() != target_user.casefold()
    ]
    other_matrix = COLLAB_RATINGS.loc[other_users]

    profile_matrix = other_matrix.reindex(columns=profile.index)
    similarities = profile_matrix.corrwith(profile, axis=1)
    overlap = profile_matrix.notna().sum(axis=1)
    similarities = similarities[(overlap >= 20) & similarities.gt(0)]
    neighbors = similarities.nlargest(10)

    global_mean = other_matrix.stack().mean()
    rows = []
    for url in query_urls:
        values = (
            other_matrix[url].dropna()
            if url in other_matrix.columns
            else pd.Series(dtype=float)
        )
        n = len(values)
        raw_mean = values.mean() if n else np.nan
        shrunk = (
            (n * raw_mean + 10 * global_mean) / (n + 10)
            if n else global_mean
        )
        deviations = values - COLLAB_USER_MEANS.reindex(values.index)
        adjusted = deviations.mean() if len(deviations) else 0.0

        neighbor_values = (
            COLLAB_RATINGS.loc[neighbors.index, url].dropna()
            if url in COLLAB_RATINGS.columns
            else pd.Series(dtype=float)
        )
        neighbor_sims = neighbors.reindex(neighbor_values.index)
        if len(neighbor_values) and neighbor_sims.sum() > 0:
            delta = neighbor_values - COLLAB_USER_MEANS.reindex(neighbor_values.index)
            similar = target_mean + (neighbor_sims * delta).sum() / neighbor_sims.sum()
            similar_weight = float(neighbor_sims.sum())
        else:
            similar = target_mean + adjusted
            similar_weight = 0.0

        rows.append({
            'other_mean_shrunk': shrunk,
            'adjusted_other_mean': adjusted,
            'similar_rating': similar,
            'similar_weight': similar_weight,
        })
    return pd.DataFrame(rows, index=query_urls)


def augment_collaborative(train_x, train_y, test_x, target_user, seed):
    train_urls = train_x['_url'].to_numpy()
    test_urls = test_x['_url'].to_numpy()
    train_x = train_x.drop(columns=['_url'])
    test_x = test_x.drop(columns=['_url'])

    # Out-of-fold construction prevents target ratings leaking into training features.
    oof = pd.DataFrame(index=train_x.index, columns=COLLAB_FEATURES, dtype=float)
    for profile_index, query_index in KFold(
        3, shuffle=True, random_state=seed
    ).split(train_x):
        values = collaborative_features(
            train_urls[profile_index],
            train_y[profile_index],
            train_urls[query_index],
            target_user,
        )
        oof.loc[query_index] = values.to_numpy()

    test_values = collaborative_features(
        train_urls, train_y, test_urls, target_user
    )
    return (
        pd.concat([train_x.reset_index(drop=True), oof.reset_index(drop=True)], axis=1),
        pd.concat([test_x.reset_index(drop=True), test_values.reset_index(drop=True)], axis=1),
    )


def evaluate_user(name, user_ratings, metadata, capture_model=False):
    features, target, categorical = build_features(user_ratings, metadata)
    rows = []
    predictions = []
    all_actual = []
    all_predicted = []
    diagnostic = None

    for seed in tqdm(SEEDS, bar_format=TQDM_FORMAT):
        train_index, test_index = train_test_split(
            np.arange(len(target)),
            test_size=0.2,
            random_state=seed,
            shuffle=True
        )
        train_x, test_x = augment_collaborative(
            features.iloc[train_index].reset_index(drop=True),
            target[train_index],
            features.iloc[test_index].reset_index(drop=True),
            name,
            seed,
        )
        output = fit_model(
            train_x,
            target[train_index],
            test_x,
            categorical,
            seed,
            return_model=capture_model and seed == 42,
        )
        if isinstance(output, tuple):
            prediction, model = output
            columns = list(TOP_FEATURES)
            diagnostic = (
                model,
                train_x[columns],
                target[train_index],
                [column for column in categorical if column in columns],
            )
        else:
            prediction = output

        row = {'split_seed': seed}
        row.update(score(target[test_index], prediction))
        rows.append(row)

        for actual, predicted in zip(target[test_index], prediction):
            predictions.append({
                'split_seed': seed,
                'observed_rating': actual,
                'predicted_rating': predicted,
            })
        all_actual.append(target[test_index])
        all_predicted.append(prediction)

    per_split = pd.DataFrame(rows)
    metrics = per_split[[
        'R2', 'mean_error', 'hit_rate', 'hit_rate±05', 'hit_rate±1'
    ]].mean()

    actual = np.concatenate(all_actual)
    predicted = np.concatenate(all_predicted)
    rounded = np.clip(np.round(predicted * 2) / 2, 0.5, 5.0)

    result = {
        'pseudo': name,
        'rated_movies': len(user_ratings),
        'observations': len(target),
        'R2': metrics['R2'],
        'mean_error': metrics['mean_error'],
        'hit_rate': metrics['hit_rate'],
        'hit_rate±05': metrics['hit_rate±05'],
        'hit_rate±1': metrics['hit_rate±1'],
        'std_diff': actual.std() - rounded.std(),
    }

    summary = pd.DataFrame([result])
    return summary, pd.DataFrame(predictions), diagnostic


def predict_watchlist(name, user_ratings, metadata):
    features, target, categorical = build_features(user_ratings, metadata)

    watchlist = pd.read_csv(f'out/watchlists/{name}.csv', sep=None, engine='python')
    watchlist['user_rating'] = 0.0
    watchlist['user_like'] = 0
    watchlist_features, _, watchlist_categorical = build_features(watchlist, metadata)
    assert watchlist_categorical == categorical

    valid_urls = metadata.dropna(
        subset=['avg_rating', 'total_ratings', 'rating_std_dev']
    )['url']
    info = watchlist[['url']].merge(
        metadata[['url', 'title', 'year']],
        on='url',
        how='left',
        validate='one_to_one'
    )
    info = info[info['url'].isin(valid_urls)].reset_index(drop=True)
    fallback_title = (
        info['url'].str.extract(r'/film/([^/]+)/')[0]
        .str.replace('-', ' ')
        .str.title()
    )
    info['title'] = info['title'].fillna(fallback_title)

    train_x, test_x = augment_collaborative(
        features,
        target,
        watchlist_features,
        name,
        42,
    )
    prediction = fit_model(
        train_x,
        target,
        test_x,
        categorical,
        seed=42
    )
    info['predicted_rating'] = prediction
    info = info.sort_values('predicted_rating', ascending=False).reset_index(drop=True)
    return info.head(5), info.tail(5).sort_values('predicted_rating').reset_index(drop=True)


def upsert_csv(df, path):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        existing = pd.read_csv(path, sep=';')
        existing = existing[
            ~existing['pseudo'].str.casefold().isin(df['pseudo'].str.casefold())
        ]
        existing = existing.reindex(columns=df.columns)
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(path, sep=';', index=False)

USER_FIGURE_DIR = Path('out/figures')


def plot_overview(user_ratings, metadata):
    df = user_ratings.merge(metadata, on='url', how='left', suffixes=('_user', '_meta'))
    df.rename(columns={'title_user': 'title', 'year_meta': 'year'}, inplace=True)
    df['title'] = df['title'].fillna(df.get('title_meta'))
    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    print(f"Watchtime: {df['duration_mins'].sum() / 60:.1f} hours")

    set_stata_like_style()
    fig = plt.figure(figsize=(12, 6))
    gs = GridSpec(2, 2, figure=fig)

    ax = fig.add_subplot(gs[0, 0])
    yearly = df.groupby('year').agg(
        movie_count=('title', 'count'), likes_count=('user_like', 'sum')
    )
    ax.bar(yearly.index, yearly['movie_count'], color=BROOK1_MUSTARD, edgecolor='white', linewidth=0.3, width=1.0, zorder=2, label='Movies count')
    ax.bar(yearly.index, yearly['likes_count'], color=BROOK1_RED, edgecolor='white', linewidth=0.3, width=1.0, zorder=2, label='Likes count')
    ax.set_title("Movies and likes per release year", loc="left", pad=10, weight="bold")
    ax.grid(axis='y')
    ax.grid(axis='x', visible=False)
    ax.legend(frameon=False)
    sns.despine(ax=ax)

    ax = fig.add_subplot(gs[0, 1])
    df['decade'] = (df['year'] // 10) * 10
    decades = df.groupby('decade')['user_rating'].mean().reset_index()
    sns.barplot(data=decades, x='decade', y='user_rating', color=BROOK1_BLUE, edgecolor='white', linewidth=0.6, width=1.0, saturation=1, zorder=2, ax=ax)
    ax.set_xticks(range(len(decades)), decades['decade'].astype(int))
    ax.set_title("Average rating per release decade", loc="left", pad=10, weight="bold")
    ax.set_ylim(0, 5)
    ax.grid(axis='y')
    ax.grid(axis='x', visible=False)
    sns.despine(ax=ax)

    inner = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0])
    for i, (column, title) in enumerate([
        ('country_1', 'Top countries'), ('genre_1', 'Top genres')
    ]):
        ax = fig.add_subplot(inner[i])
        counts = df[column].value_counts()
        if len(counts) > 10:
            counts = pd.concat([
                counts.iloc[:10], pd.Series({'Other': counts.iloc[10:].sum()})
            ])
        ax.pie(
            counts,
            labels=[label if j < 3 else '' for j, label in enumerate(counts.index)],
            colors=[BROOK1[j % len(BROOK1)] for j in range(len(counts))],
            autopct=lambda p: f'{p:.1f}%' if p > counts.iloc[2] / counts.sum() * 100 else '',
            textprops={'fontsize': 7, 'color': '0.2'},
            startangle=140,
            wedgeprops={'edgecolor': 'white', 'linewidth': 0.6},
        )
        ax.set_title(title, loc="left", pad=10, weight="bold")

    ax = fig.add_subplot(gs[1, 1])
    sns.histplot(df['user_rating'], bins=10, color=BROOK1_BLUE, edgecolor='white', linewidth=0.6, ax=ax)
    ax.set_title("Ratings distribution", loc="left", pad=10, weight="bold")
    ax.grid(axis='y')
    ax.grid(axis='x', visible=False)
    sns.despine(ax=ax)

    fig.suptitle("Figure 10: User overview", x=0.04, y=0.97, ha="left", fontsize=18, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    output = USER_FIGURE_DIR / 'FIG10.svg'
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output)
    plt.close(fig)
    return output


def plot_correlation(train_x, train_y):
    data = train_x.select_dtypes(include='number').copy()
    data['user_rating'] = train_y
    groups = [
        ['similar_rating', 'other_mean_shrunk', 'adjusted_other_mean', 'similar_weight'],
        ['release_year', 'rating_entropy', 'rating_std_dev', 'rating_skew', 'avg_rating', 'like_view_ratio', 'rating_ratio', 'fans'],
        ['duration_mins'],
    ]
    ratings = sorted(
        (column for column in data if column.endswith('_ratings')),
        key=lambda column: float(column.removesuffix('_ratings')),
        reverse=True,
    )
    columns = [column for group in groups for column in group if column in data]
    data = data[columns + ratings + ['user_rating']]
    corr = data.corr().round(3)
    plt.rcParams['axes.grid'] = False
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr, ax=ax, cmap='RdBu', vmin=-1, vmax=1, center=0,
        annot=True, fmt='.2f', annot_kws={'size': 8},
        linewidths=0.5, linecolor='white',
        cbar=True, cbar_kws={'shrink': 0.8, 'ticks': [-1, -0.5, 0, 0.5, 1]},
        square=True,
    )
    ax.set_title('Figure 11: Movie features correlation matrix', loc='left', pad=20, fontsize=18, weight='bold')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    for text in ax.texts:
        text.set_fontsize(7)
    plt.tight_layout()
    output = USER_FIGURE_DIR / 'FIG11.png'
    plt.savefig(output, dpi=400, bbox_inches='tight')
    plt.close()
    return output


def plot_rating_outcomes(predictions):
    actual = predictions['observed_rating'].to_numpy()
    rounded = np.clip(np.round(predictions['predicted_rating'] * 2) / 2, 0.5, 5.0)
    ratings = np.arange(0.5, 5.01, 0.5)
    values = {
        'Exact': (rounded == actual, BROOK1_MUSTARD),
        'Above': (rounded > actual, BROOK1_RED),
        'Under': (rounded < actual, BROOK1_BLUE),
    }

    set_stata_like_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, (mask, color) in values.items():
        shares = [mask[actual == rating].mean() * 100 for rating in ratings]
        ax.plot(ratings, shares, marker='o', linewidth=1.2, color=color, label=label)

    ax.set_xticks(ratings)
    ax.set_xticklabels([f'{rating:.1f}' for rating in ratings])
    ax.set_ylim(0, 105)
    ax.set_xlabel('Observed rating')
    ax.set_ylabel('Share of observations')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f'{value:.0f}%'))
    ax.grid(axis='y')
    ax.grid(axis='x', visible=False)
    sns.despine(ax=ax)
    ax.annotate(
        "Figure 12: Prediction outcomes by observed rating",
        xy=(0, 1), xycoords="axes fraction", xytext=(0, 37),
        textcoords="offset points", fontsize=14, fontweight="bold",
        ha="left", va="bottom",
    )
    ax.annotate(
        f"n={len(actual):,}",
        xy=(0, 1), xycoords="axes fraction", xytext=(0, 20),
        textcoords="offset points", fontsize=12, fontweight="normal",
        ha="left", va="bottom",
    )
    ax.legend(loc='upper left')

    output = USER_FIGURE_DIR / 'FIG12.svg'
    plt.tight_layout()
    plt.savefig(output)
    plt.close(fig)
    return output


def plot_shap(model, train_x, categorical):
    import shap
    from catboost import Pool

    plt.rcParams['axes.grid'] = False
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial']
    display = train_x.copy()
    for column in categorical:
        display[column] = display[column].astype('category').cat.codes
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(Pool(train_x, cat_features=categorical))
    shap.summary_plot(values, display, show=False)
    plt.tight_layout()
    output = USER_FIGURE_DIR / 'FIG13.png'
    plt.savefig(output, dpi=400, bbox_inches='tight')
    plt.close()
    return output


def main():
    pseudos_input = input("Letterboxd pseudo(s) (if it's a list, they must be separated by commas): ")
    usernames = [u.strip() for u in pseudos_input.split(",") if u.strip()]
    predict_watchlist_flag = input("Predict watchlist [y/n]").strip().lower() in {'y', 'yes'}
    produce_figures_flag = len(usernames) == 1 and input("Produce figures [y/n]").strip().lower() in {'y', 'yes'}

    load_collaborative_data()

    for name in usernames:
        print(f"\n\033[1m{name}\033[0m")
        user_file = f'out/user_ratings/movies_{name}.csv'

        if not Path(user_file).exists():
            print(f"File {user_file} not found o_O?")
            continue
        watchlist_file = f'out/watchlists/{name}.csv'
        if predict_watchlist_flag and (
            not Path(watchlist_file).exists()
            or Path(watchlist_file).stat().st_size <= 1
        ):
            print("First fetch watchlist with scrape_users.py")
            continue

        user_ratings = pd.read_csv(user_file, sep=None, engine='python')
        metadata = pd.read_csv('out/metadata.csv', sep=None, engine='python')
        summary, predictions, diagnostic = evaluate_user(
            name, user_ratings, metadata, capture_model=produce_figures_flag
        )

        result = summary.iloc[0]
        if predict_watchlist_flag:
            print(f"R2: {result['R2']:.4f}")
            top, bottom = predict_watchlist(name, user_ratings, metadata)
            print(f"\nTop 5")
            print(top[['title', 'year', 'predicted_rating']].round(3).to_string(index=False))
            print("\nBottom 5")
            print(bottom[['title', 'year', 'predicted_rating']].round(3).to_string(index=False))
        else:
            print(
                f"R2: {result['R2']:.4f}    "
                f"hit_rate: {result['hit_rate']:.2f}%"
            )
            if produce_figures_flag:
                actual = predictions['observed_rating'].to_numpy()
                rounded = np.clip(np.round(predictions['predicted_rating'] * 2) / 2, 0.5, 5.0)
                values = {
                    'Exact': np.abs(rounded - actual) == 0,
                    '±0.5': np.abs(rounded - actual) <= 0.5,
                    '±1.0': np.abs(rounded - actual) <= 1.0,
                }
                print(pd.DataFrame({
                    column: [mask.sum(), len(mask) - mask.sum(), f'{mask.mean() * 100:.2f}%']
                    for column, mask in values.items()
                }, index=['Hits', 'Misses', 'Hit rate']).to_string())

        upsert_csv(summary, 'out/performance.csv')
        predictions.insert(0, 'pseudo', name)
        upsert_csv(predictions, 'out/predictions.csv')

        if produce_figures_flag:
            plot_overview(user_ratings, metadata)
            plot_correlation(diagnostic[1], diagnostic[2])
            plot_rating_outcomes(predictions)
            plot_shap(diagnostic[0], diagnostic[1], diagnostic[3])


if __name__ == "__main__":
    main()
