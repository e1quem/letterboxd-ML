"""Scrapes rated movies and eventually the watchlist of one or multiple users.

Missing movie metadata is added to metadata.csv.
"""

import json
import re
import urllib.parse
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from tqdm import tqdm

from scripts.utils import compute_stats, get_driver, parse_number

BASE_URL = "https://letterboxd.com"
TQDM_FORMAT = "{desc}: {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
RATING_BARS = dict(zip(
    ('0.5', '1.0', '1.5', '2.0', '2.5', '3.0', '3.5', '4.0', '4.5', '5.0'),
    ('½', '1', '1½', '2', '2½', '3', '3½', '4', '4½', '5'),
))
_not_found_urls = set()


def has_value(value):
    return value is not None and str(value).strip().lower() not in {'', 'nan', 'none'}


def movie_json(soup):
    for script in soup.select('script[type="application/ld+json"]'):
        raw = script.get_text(strip=True)
        raw = raw.replace('/* <![CDATA[ */', '').replace('/* ]]> */', '')
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, dict) and item.get('@type') == 'Movie':
                return item
    return {}


def json_names(value):
    if not value:
        return []
    values = value if isinstance(value, list) else [value]
    return [
        item.get('name') if isinstance(item, dict) else str(item)
        for item in values
    ]


def json_duration(value):
    match = re.fullmatch(r'PT(?:(\d+)H)?(?:(\d+)M)?', value or '')
    return int(match.group(1) or 0) * 60 + int(match.group(2) or 0) if match else None


def _text_names(soup, selector, fallback, separator=None):
    names = [
        element.get_text(separator, strip=True) if separator else element.text.strip()
        for element in soup.select(selector)
    ]
    return names or json_names(fallback)


def _put_names(movie_data, prefix, names, limit):
    for index in range(limit):
        movie_data[f"{prefix}_{index + 1}"] = (
            names[index] if index < len(names) else ""
        )


def _crew_names(crew_tab, role, limit):
    if crew_tab is None:
        return []
    for header in crew_tab.select("h3"):
        if role.lower() not in header.text.lower():
            continue
        names = header.find_next_sibling("div", class_="text-sluglist")
        if names:
            return [link.text.strip() for link in names.select("a.text-slug")][:limit]
    return []


def _grid_movie(item, with_ratings):
    component = item.select_one(".react-component")
    if not component:
        return None

    frame = item.select_one("a.frame")
    title, year = "", ""
    if frame:
        raw = frame.get("data-original-title") or frame.get_text(strip=True)
        if raw and "(" in raw and ")" in raw:
            title = raw.rsplit("(", 1)[0].strip()
            year = raw.rsplit("(", 1)[1].replace(")", "").strip()
        else:
            title = raw

    movie = {
        "title": title,
        "year": year,
        "url": BASE_URL + component.get("data-item-link", ""),
    }
    if with_ratings:
        rating = item.select_one(".rating")
        rated_class = next(
            (name for name in rating.get("class", []) if name.startswith("rated-"))
            if rating
            else (),
            "",
        )
        movie["user_rating"] = (
            str(int(rated_class.split("-")[1]) / 2) if rated_class else ""
        )
        movie["user_like"] = int(item.select_one(".like") is not None)
    return movie


def _scrape_grid(driver, pseudo, watchlist=False):
    """Private watchlists return None; timeouts return an empty list."""
    page = "watchlist/" if watchlist else "films/rated/.5-5/"
    current_url = f"{BASE_URL}/{pseudo}/{page}"
    movies = []

    while current_url:
        driver.get(current_url)
        condition = EC.presence_of_element_located((By.CSS_SELECTOR, "li.griditem"))
        if watchlist:
            condition = EC.any_of(
                condition,
                EC.presence_of_element_located(
                    (By.XPATH, "//*[contains(text(), 'classified')]")
                ),
            )
        try:
            WebDriverWait(driver, 5).until(condition)
        except TimeoutException:
            return []

        if watchlist and "classified" in driver.page_source.lower():
            return None

        soup = BeautifulSoup(driver.page_source, "html.parser")
        movies.extend(
            movie
            for item in soup.select("li.griditem")
            if (movie := _grid_movie(item, not watchlist))
        )
        next_button = soup.select_one(".paginate-nextprev a.next")
        current_url = BASE_URL + next_button.get("href") if next_button else None

    return movies


def scrape_letterboxd_user(driver, pseudo):
    return _scrape_grid(driver, pseudo)


def scrape_user_wl(driver, pseudo):
    return _scrape_grid(driver, pseudo, watchlist=True)


def extract_movie_details(driver, movie_data):
    movie_data.pop('user_rating', None)
    movie_data.pop('user_like', None)
    movie_data.pop('user_review', None)
    driver.get(movie_data['url'])

    target_url = movie_data['url'].rstrip('/')
    try:
        WebDriverWait(driver, 15).until(
            lambda current_driver: (
                current_driver.current_url.rstrip('/') == target_url
                and (
                    (
                        current_driver.title == "Letterboxd - Not Found"
                        and current_driver.find_elements(By.CSS_SELECTOR, "body.error")
                    )
                    or current_driver.find_elements(
                        By.CSS_SELECTOR,
                        'script[type="application/ld+json"], h1.headline-1',
                    )
                )
            )
        )
    except TimeoutException:
        pass

    if (
        driver.current_url.rstrip('/') == target_url
        and driver.title == "Letterboxd - Not Found"
        and driver.find_elements(By.CSS_SELECTOR, "body.error")
    ):
        _not_found_urls.add(movie_data['url'])
        return compute_stats(movie_data)

    try:
        WebDriverWait(driver, 8).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, ".rating-histogram .barcolumn"))
        )
    except TimeoutException:
        pass

    try:
        WebDriverWait(driver, 8).until(
            EC.presence_of_element_located(
                (By.CSS_SELECTOR, '.production-statistic-list:not(.placeholder)')
            )
        )
    except TimeoutException:
        pass

    for k in RATING_BARS:
        movie_data[f'rating_{k}_count'] = 0

    bars = driver.find_elements(By.CSS_SELECTOR, ".rating-histogram .barcolumn")
    for bar in bars:
        try:
            title = bar.get_attribute('data-original-title')
            href = urllib.parse.unquote(bar.get_attribute('href'))
            
            m_count = re.match(r'^([\d,]+)\s', title)
            if m_count:
                count = int(m_count.group(1).replace(',', ''))
                for rating, marker in RATING_BARS.items():
                    if f'/rated/{marker}/' in href:
                        movie_data[f'rating_{rating}_count'] = count
                        break
        except Exception:
            continue

    soup = BeautifulSoup(driver.page_source, "html.parser")
    movie = movie_json(soup)

    if not has_value(movie_data.get('title')):
        movie_data['title'] = movie.get('name')
        if not has_value(movie_data['title']):
            heading = soup.select_one('h1.headline-1')
            movie_data['title'] = heading.get_text(' ', strip=True) if heading else ""

    if not has_value(movie_data.get('year')):
        date_created = movie.get('dateCreated', '')
        movie_data['year'] = date_created[:4] if re.match(r'\d{4}', date_created) else ""
    
    stats_list = soup.select_one('.production-statistic-list')
    if stats_list:
        for css_class, field in (('.-watches', 'views'), ('.-likes', 'likes')):
            element = stats_list.select_one(css_class)
            if element and element.has_attr('aria-label'):
                match = re.search(r'([\d,]+)', element['aria-label'])
                movie_data[field] = int(match.group(1).replace(',', '')) if match else 0

    fans_el = soup.select_one('a[href$="/fans/"]')
    movie_data['fans'] = parse_number(fans_el.text.replace('fans', '').strip()) if fans_el else None

    rating_el = soup.select_one('a.display-rating')
    if rating_el:
        movie_data['avg_rating'] = float(rating_el.text.strip())
        title_attr = rating_el.get('data-original-title', '')
        m = re.search(r'based on ([\d,]+) ratings', title_attr)
        if m:
            movie_data['total_ratings'] = parse_number(m.group(1))

    aggregate = movie.get('aggregateRating') or {}
    if not movie_data.get('avg_rating'):
        movie_data['avg_rating'] = aggregate.get('ratingValue')
    if not movie_data.get('total_ratings'):
        movie_data['total_ratings'] = aggregate.get('ratingCount')

    # Letterboxd omits the public average for some low-activity films.
    if not movie_data.get('avg_rating'):
        total_score = sum(movie_data.get(f'rating_{k}_count', 0) * float(k) for k in RATING_BARS)
        total_votes = sum(movie_data.get(f'rating_{k}_count', 0) for k in RATING_BARS)
        if total_votes > 0:
            movie_data['avg_rating'] = round(total_score / total_votes, 2)
            if not movie_data.get('total_ratings'):
                movie_data['total_ratings'] = total_votes

    movie_data['duration_mins'] = json_duration(movie.get('duration'))
    footer_p = soup.select_one('.text-footer') if movie_data['duration_mins'] is None else None
    if footer_p:
        m_mins = re.search(r'(\d+)\s*mins?', footer_p.text)
        if m_mins:
            movie_data['duration_mins'] = int(m_mins.group(1))

    cast_names = _text_names(
        soup, '#tab-panel-cast .cast-list a.text-slug', movie.get('actor')
    )
    _put_names(movie_data, 'actor', cast_names, 5)
    studio_names = _text_names(
        soup, 'a[href^="/studio/"]', movie.get('productionCompany')
    )
    _put_names(movie_data, 'studio', studio_names, 2)
    movie_data.pop('country', None)
    _put_names(
        movie_data,
        'country',
        _text_names(
            soup, 'a[href^="/films/country/"]', movie.get('countryOfOrigin'), separator=' '
        ),
        1,
    )
    language_names = _text_names(
        soup, 'a[href^="/films/language/"]', movie.get('inLanguage')
    )
    movie_data['primary_language'] = language_names[0] if language_names else ""
    _put_names(
        movie_data,
        'genre',
        _text_names(soup, 'a[href^="/films/genre/"]', movie.get('genre')),
        1,
    )
    crew_tab = soup.select_one('#tab-panel-crew')
    directors = _crew_names(crew_tab, 'Director', 3) or json_names(movie.get('director'))
    _put_names(movie_data, 'director', directors, 3)
    _put_names(movie_data, 'producer', _crew_names(crew_tab, 'Producers', 3), 3)
    _put_names(movie_data, 'writer', _crew_names(crew_tab, 'Writer', 1), 1)

    return compute_stats(movie_data)


def validate_and_retry(driver, df, max_retries=3):
    """Retry films whose required metadata is still missing."""
    if df['url'].isin(_not_found_urls).all():
        return df

    for attempt in range(max_retries):
        required = [
            'title', 'year', 'views', 'avg_rating', 'total_ratings',
            'duration_mins', 'genre_1', 'director_1', 'actor_1'
        ]
        masks = [
            df[field].isna() | df[field].astype(str).str.strip().isin(['', 'nan', 'None'])
            for field in required
        ]
        masks.append(df['views'].isna() | (df['views'] == 0))
        missing = df[pd.concat(masks, axis=1).any(axis=1)]
        missing = missing[~missing['url'].isin(_not_found_urls)]
        if missing.empty:
            return df
        
        print(f"Retry {attempt + 1}: {len(missing)} movies missing metadata")
        
        retry_results = []
        for _, movie in missing.iterrows():
            movie_dict = movie.to_dict()
            movie_dict['views'] = None
            retry_results.append(extract_movie_details(driver, movie_dict))
        
        retry_df = pd.DataFrame(retry_results)
        
        for _, row in retry_df.iterrows():
            mask = df['url'] == row['url']
            if mask.any():
                for column in df.columns:
                    if column == 'url':
                        continue
                    current = df.loc[mask, column]
                    current_missing = not current.map(has_value).any()
                    if column == 'views':
                        current_missing = current_missing or (current == 0).all()
                    if current_missing and has_value(row.get(column)):
                        df.loc[mask, column] = row[column]
    
    return df


if __name__ == "__main__":
    pseudos_input = input("Letterboxd pseudo(s), séparés par des virgules: ")
    usernames = [pseudo.strip() for pseudo in pseudos_input.split(",") if pseudo.strip()]
    scrape_watchlist = input("Scrape watchlist? [y/n]: ").strip().lower() in {"y", "yes"}
    driver = get_driver()

    try:
        for username in usernames:
            print(f"\n\033[1m{username}\033[0m")
            try:
                movies = scrape_letterboxd_user(driver, username)
                if not movies:
                    print(f"No movies for {username}")
                    continue
                rated_file = f"out/user_ratings/movies_{username}.csv"
                Path(rated_file).parent.mkdir(parents=True, exist_ok=True)
                existing = pd.read_csv(rated_file) if Path(rated_file).exists() else pd.DataFrame()
                if not existing.empty and "url" in existing:
                    existing = existing.drop_duplicates(subset=['url'], keep='last')
                df_current = pd.DataFrame(movies)
                user_columns = ['user_review', 'negative', 'neutral', 'positive', 'polarity', 'irony']
                if not existing.empty and "url" in existing:
                    existing_by_url = existing.set_index('url')
                    for column in user_columns:
                        if column in existing:
                            df_current[column] = df_current['url'].map(existing_by_url[column])
                    old_only = existing[~existing["url"].isin(df_current["url"])]
                    df_rated = pd.concat([old_only, df_current], ignore_index=True)
                else:
                    df_rated = df_current
                df_rated = df_rated.drop_duplicates(subset=['url'], keep='last')
                df_rated.to_csv(rated_file, index=False)

                if scrape_watchlist:
                    wl = scrape_user_wl(driver, username)
                    watchlist_file = f"out/watchlists/{username}.csv"
                    if wl:
                        df_watchlist = pd.DataFrame(wl)
                        Path(watchlist_file).parent.mkdir(parents=True, exist_ok=True)
                        df_watchlist.to_csv(watchlist_file, index=False)
                    else:
                        df_watchlist = pd.DataFrame()
                        Path(watchlist_file).unlink(missing_ok=True)
                        print(f"{username}: cet utilisateur n'a pas de watchlist")
                else:
                    df_watchlist = pd.DataFrame()

                df = pd.concat([df_rated.drop(columns=user_columns, errors='ignore'), df_watchlist], ignore_index=True)
                df = df.drop_duplicates(subset=['url'], keep='first')

                db_path = "out/metadata.csv"
                if Path(db_path).exists():
                    movie_db = pd.read_csv(db_path, sep=None, engine='python')
                    existing_urls = set(movie_db['url'].dropna().values)
                else:
                    movie_db = pd.DataFrame()
                    existing_urls = set()

                movies_to_scrape = []
                already_in_base = 0

                for _, row in df.iterrows():
                    if row['url'] not in existing_urls:
                        movies_to_scrape.append(row.to_dict())
                    else:
                        already_in_base += 1

                watchlist_summary = (
                    f", {len(df_watchlist)} watchlist movies saved ({Path(watchlist_file).name})"
                    if scrape_watchlist and not df_watchlist.empty
                    else ""
                )
                print(
                    f"{len(df_rated)} rated movies saved ({Path(rated_file).name})"
                    f"{watchlist_summary}, {already_in_base} in DB, "
                    f"{len(movies_to_scrape)} movie metadata to scrape"
                )

                if not movies_to_scrape:
                    print("No new movies to scrape")
                else:
                    enriched_results = []
                    for movie_data in tqdm(
                        movies_to_scrape,
                        total=len(movies_to_scrape),
                        desc="Scraping metadata",
                        bar_format=TQDM_FORMAT,
                    ):
                        enriched_results.append(extract_movie_details(driver, movie_data))

                    new_df = pd.DataFrame(enriched_results)
                    new_df = validate_and_retry(driver, new_df)
                    df_rated = df_rated[~df_rated['url'].isin(_not_found_urls)]
                    df_rated.to_csv(rated_file, index=False)
                    new_df = new_df[~new_df['url'].isin(_not_found_urls)]
                    if movie_db.empty:
                        updated_db = new_df
                    else:
                        updated_db = pd.concat([movie_db, new_df], ignore_index=True)
                        updated_db = updated_db.drop_duplicates(subset=['url'], keep='last')

                    updated_db.to_csv(db_path, index=False)
                    print(f"Updated DB: {len(updated_db)} movies")
            except Exception as e:
                print(f"Error on {username}: {e}")

    finally:
        driver.quit()
