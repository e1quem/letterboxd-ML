"""CatBoost delta model for each user's ratings."""

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from tqdm import tqdm
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
import os

warnings.filterwarnings("ignore")

SEEDS = range(42, 47)
TQDM_FORMAT = "{n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
CAT_PARAMS = {
    'boosting_type': 'Plain',
    'max_ctr_complexity': 1,
    'thread_count': -1
}
COLLAB_FEATURES = [
    'other_count',
    'other_mean_shrunk',
    'adjusted_other_mean',
    'similar_rating',
    'similar_weight',
]
TOP_FEATURES = (
    'similar_rating',
    'other_mean_shrunk',
    'adjusted_other_mean',
    'rating_ratio',
    'release_year',
    'age',
    'director_1',
    'rating_5.0_count',
    'similar_weight',
    'genre_1',
    'rating_skew',
    'rating_std_dev',
    'duration_mins',
    'actor_1',
    'like_view_ratio',
    'rating_entropy',
    'rating_0.5_count',
    'avg_rating',
    'other_count',
    'top2_share',
    'rating_3.5_count',
    'rating_1.0_count',
    'country_1',
    'bottom2_share',
    'studio_1',
    'rating_3.0_count',
    'rating_4.5_count',
    'fans',
    'rating_2.0_count',
    'rating_1.5_count',
)
COLLAB_RATINGS = None
COLLAB_USER_MEANS = None


def build_features(user_ratings, metadata):
    df = user_ratings.merge(metadata, on='url', how='left')

    initial_count = len(df)
    df = df.dropna(
        subset=['user_rating', 'avg_rating', 'total_ratings', 'rating_std_dev']
    )
    if len(df) < initial_count:
        print(f"Warning: {initial_count - len(df)} movies dropped due to missing data")

    y = df.pop('user_rating').to_numpy(dtype=float)
    user_like = df.pop('user_like').to_numpy(dtype=int)
    urls = df['url'].to_numpy()
    df.rename(columns={'year_y': 'release_year'}, inplace=True)
    df.drop(
        columns=[
            'title_x', 'year_x', 'title_y', 'url', 'user_review',
            'negative', 'neutral', 'positive', 'polarity', 'irony',
            'tmdb_id'
        ],
        errors='ignore',
        inplace=True
    )

    # Rating distribution
    count_columns = [
        col for col in df
        if col.startswith('rating_') and col.endswith('_count')
    ]
    counts = df[count_columns].sum(axis=1).replace(0, np.nan)
    df[count_columns] = df[count_columns].div(counts, axis=0)
    shares = df[count_columns].where(df[count_columns] > 0)
    df['rating_entropy'] = -(shares * np.log(shares)).sum(axis=1)
    df['top2_share'] = df[['rating_4.5_count', 'rating_5.0_count']].sum(axis=1)
    df['bottom2_share'] = df[['rating_0.5_count', 'rating_1.0_count']].sum(axis=1)

    # Film features
    ratings = np.arange(0.5, 5.01, 0.5)
    probabilities = df[count_columns].to_numpy(dtype=float)
    mean = (probabilities * ratings).sum(axis=1)
    variance = (probabilities * (ratings - mean[:, None]) ** 2).sum(axis=1)
    df['rating_skew'] = (
        probabilities * (ratings - mean[:, None]) ** 3
    ).sum(axis=1) / np.maximum(variance, 1e-12) ** 1.5
    df['age'] = 2026 - df['release_year']
    df['controversy'] = df['rating_std_dev'] * df['total_ratings']
    df['is_niche'] = (df['total_ratings'] <= 500).astype(int)
    for col in ['views', 'likes', 'fans', 'total_ratings']:
        df[f'log_{col}'] = np.log1p(df[col])

    categorical = list(df.select_dtypes(include='str').columns)
    for col in categorical:
        df[col] = df[col].fillna('__missing__').astype(str)
    df['_url'] = urls

    return df, y, user_like, categorical


def fit_model(train_x, train_y, test_x, categorical, seed):
    train_x = train_x[list(TOP_FEATURES)]
    test_x = test_x[list(TOP_FEATURES)]
    categorical = [column for column in categorical if column in TOP_FEATURES]
    model = CatBoostRegressor(
        iterations=1200,
        depth=6,
        learning_rate=0.015,
        l2_leaf_reg=10,
        loss_function='RMSE',
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        **CAT_PARAMS
    ).fit(
        train_x,
        train_y - train_x['avg_rating'].to_numpy(),
        cat_features=categorical
    )
    return model.predict(test_x) + test_x['avg_rating'].to_numpy()


def score(y_true, prediction):
    prediction = np.clip(np.round(prediction * 2) / 2, 0.5, 5.0)
    return {
        'R2': r2_score(y_true, prediction),
        'mean_error': mean_absolute_error(y_true, prediction),
        'hit_rate': np.mean(prediction == y_true) * 100,
        'hit_rate±05': np.mean(np.abs(prediction - y_true) <= 0.5) * 100,
        'hit_rate±1': np.mean(np.abs(prediction - y_true) <= 1.0) * 100
    }


def correlation_metrics(user_ratings, metadata):
    df = user_ratings.merge(metadata, on='url', how='left')
    df = df.dropna(subset=['avg_rating', 'total_ratings', 'rating_std_dev'])

    df['is_niche'] = np.where(df['total_ratings'] > 500, 0, 1)
    for col in ['views', 'likes', 'fans', 'total_ratings']:
        df[col] = np.log1p(df[col])
    df['controversy'] = df['rating_std_dev'] * df['total_ratings']

    count_columns = [
        col for col in df
        if col.startswith('rating_') and col.endswith('_count')
    ]
    ratings = np.arange(0.5, 5.01, 0.5)
    counts = df[count_columns].to_numpy(dtype=float)
    probabilities = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    mean = (probabilities * ratings).sum(axis=1)
    variance = (probabilities * (ratings - mean[:, None]) ** 2).sum(axis=1)
    df['rating_skew'] = (
        probabilities * (ratings - mean[:, None]) ** 3
    ).sum(axis=1) / np.maximum(variance, 1e-12) ** 1.5

    columns = [
        'user_like', 'year_x', 'views', 'likes', 'fans', 'avg_rating',
        'total_ratings', 'duration_mins', 'rating_std_dev', 'rating_ratio',
        'like_view_ratio', 'is_niche', 'controversy', 'rating_skew',
        *count_columns
    ]
    target = df['user_rating']
    renames = {'year_x': 'year_user'}
    return {
        f"corr_{renames.get(column, column)}": target.corr(
            pd.to_numeric(df[column], errors='coerce')
        )
        for column in columns
    }


def load_collaborative_data():
    global COLLAB_RATINGS, COLLAB_USER_MEANS
    frames = []
    for path in Path('out/user_ratings').glob('movies_*.csv'):
        data = pd.read_csv(path, usecols=['url', 'user_rating'])
        user = path.stem.removeprefix('movies_')
        if ' copy' in user.lower():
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
            'other_count': n,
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


def evaluate_user(name, user_ratings, metadata):
    features, target, user_like, categorical = build_features(user_ratings, metadata)
    rows = []
    predictions = []
    all_actual = []
    all_predicted = []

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
        prediction = fit_model(
            train_x,
            target[train_index],
            test_x,
            categorical,
            seed
        )

        row = {'split_seed': seed}
        row.update(score(target[test_index], prediction))
        rows.append(row)

        for actual, predicted in zip(target[test_index], prediction):
            predictions.append({
                'split_seed': seed,
                'observed_rating': actual,
                'predicted_rating': predicted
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
        'has_like': int(user_like.sum() >= 5),
        'followers': np.nan,
        'rated_movies': len(user_ratings),
        'observations': len(target),
        'R2': metrics['R2'],
        'mean_error': metrics['mean_error'],
        'hit_rate': metrics['hit_rate'],
        'hit_rate±05': metrics['hit_rate±05'],
        'hit_rate±1': metrics['hit_rate±1']
    }
    for rating in np.arange(0.5, 5.01, 0.5):
        mask = actual == rating
        result[f'hr_{int(rating * 10)}'] = (
            np.mean(rounded[mask] == rating) * 100 if mask.any() else np.nan
        )
    result['std_diff'] = actual.std() - rounded.std()
    for threshold in range(99, 89, -1):
        result[f'like_F1_{threshold}'] = np.nan
    result['absolute_w'] = np.nan
    result['relative_w'] = np.nan
    result['like_w'] = np.nan
    result.update(correlation_metrics(user_ratings, metadata))

    summary = pd.DataFrame([result])
    return summary, pd.DataFrame(predictions)


def predict_watchlist(name, user_ratings, metadata):
    features, target, user_like, categorical = build_features(user_ratings, metadata)

    watchlist = pd.read_csv(f'out/watchlists/{name}.csv', sep=None, engine='python')
    watchlist['user_rating'] = 0.0
    watchlist['user_like'] = 0
    watchlist_features, _, _, watchlist_categorical = build_features(watchlist, metadata)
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


def append_csv(df, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        existing_columns = pd.read_csv(path, sep=';', nrows=0).columns.tolist()
        if existing_columns != df.columns.tolist():
            df.to_csv(path, sep=';', index=False)
            return
    else:
        df.head(0).to_csv(path, sep=';', index=False)
    df.to_csv(path, sep=';', mode='a', index=False, header=False)


# Data loading (loop)
pseudos_input = input("Letterboxd pseudo(s) (if it's a list, they must be separated by commas): ")
usernames = [u.strip() for u in pseudos_input.split(",") if u.strip()]
predict_watchlist_flag = input("Predict watchlist [y/n]").strip().lower() in {'y', 'yes'}
load_collaborative_data()

for name in usernames:
    print(f"\n\033[1m{name}\033[0m")
    user_file = f'out/user_ratings/movies_{name}.csv'

    if not os.path.exists(user_file):
        print(f"File {user_file} not found o_O?")
        continue
    watchlist_file = f'out/watchlists/{name}.csv'
    if predict_watchlist_flag and not os.path.exists(watchlist_file):
        print("First fetch watchlist with scrape_users.py")
        continue

    user_ratings = pd.read_csv(user_file, sep=None, engine='python')
    metadata = pd.read_csv('out/metadata.csv', sep=None, engine='python')
    summary, predictions = evaluate_user(name, user_ratings, metadata)

    # Results
    result = summary.iloc[0]
    if predict_watchlist_flag:
        print(f"R2: {result['R2']:.4f}")
        top, bottom = predict_watchlist(name, user_ratings, metadata)
        print("\nTop 5")
        print(top[['title', 'year', 'predicted_rating']].round(3).to_string(index=False))
        print("\nBottom 5")
        print(bottom[['title', 'year', 'predicted_rating']].round(3).to_string(index=False))
    else:
        print(
            f"R2: {result['R2']:.4f}    "
            f"hit_rate: {result['hit_rate']:.2f}%"
        )

    # Exports
    append_csv(summary, 'out/performance.csv')
    predictions.insert(0, 'pseudo', name)
    append_csv(predictions, 'out/predictions.csv')
