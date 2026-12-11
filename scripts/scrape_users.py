"""Scrapes rated movies and eventually the watchlist of one or multiple users.

Missing movie metadata is added to metadata.csv.
"""

from scripts.utils import get_driver, parse_number, compute_stats, kill_chrome
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.common.by import By
from selenium.common.exceptions import TimeoutException
from bs4 import BeautifulSoup
from tqdm import tqdm
from pathlib import Path
import json
import urllib.parse
import pandas as pd
import re
import random
import time


TQDM_FORMAT = "{desc}: {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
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


def scrape_letterboxd_user(driver, pseudo):
    base_url = "https://letterboxd.com"
    current_url = f"{base_url}/{pseudo}/films/rated/.5-5/"
    films_urls = []

    while current_url:
        driver.get(current_url)
        try:
            WebDriverWait(driver, 5).until(EC.presence_of_element_located((By.CSS_SELECTOR, "li.griditem")))
        except TimeoutException:
            return []
        
        soup = BeautifulSoup(driver.page_source, "html.parser") # tested with lxml: doesn't work
        items = soup.select("li.griditem")
        
        for item in items:
            component = item.select_one(".react-component")
            if not component: continue

            frame = item.select_one("a.frame")
            title, year = "", ""

            if frame:
                raw = frame.get("data-original-title") or frame.get_text(strip=True)
                if raw and "(" in raw and ")" in raw:
                    title = raw.rsplit("(", 1)[0].strip()
                    year = raw.rsplit("(", 1)[1].replace(")", "").strip()
                else:
                    title = raw
                
            note = ""
            rating_span = item.select_one(".rating")
            if rating_span:
                for cls in rating_span.get("class", []):
                    if cls.startswith("rated-"):
                        note = str(int(cls.split("-")[1]) / 2)
                        break
            
            films_urls.append({
                'title': title,
                'year': year,   
                'url': base_url + component.get("data-item-link", ""),
                'user_rating': note,
                'user_like': 1 if item.select_one(".like") else 0
            })

        next_btn = soup.select_one(".paginate-nextprev a.next")
        current_url = base_url + next_btn.get("href") if next_btn else None
        #time.sleep(random.uniform(0.1, 0.5))

    return films_urls


def scrape_user_wl(driver, pseudo):
    base_url = "https://letterboxd.com"
    current_url = f"{base_url}/{pseudo}/watchlist/"
    films_urls = []

    while current_url:
        driver.get(current_url)
        try:

            WebDriverWait(driver, 5).until(
                EC.any_of(
                    EC.presence_of_element_located((By.CSS_SELECTOR, "li.griditem")),
                    EC.presence_of_element_located((By.XPATH, "//*[contains(text(), 'classified')]")) # For private watchlists
                )
            )

            if "classified" in driver.page_source.lower():
                return None

        except TimeoutException:
            return []
        
        soup = BeautifulSoup(driver.page_source, "html.parser")
        items = soup.select("li.griditem")
        
        for item in items:
            component = item.select_one(".react-component")
            if not component: continue

            frame = item.select_one("a.frame")
            title, year = "", ""

            if frame:
                raw = frame.get("data-original-title") or frame.get_text(strip=True)
                if raw and "(" in raw and ")" in raw:
                    title = raw.rsplit("(", 1)[0].strip()
                    year = raw.rsplit("(", 1)[1].replace(")", "").strip()
                else:
                    title = raw
            
            films_urls.append({
                'title': title,
                'year': year,   
                'url': base_url + component.get("data-item-link", "")
            })

        next_btn = soup.select_one(".paginate-nextprev a.next")
        current_url = base_url + next_btn.get("href") if next_btn else None
        #time.sleep(random.uniform(0.1, 0.5))

    return films_urls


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

    # Selenium extraction for rating histogram
    ratings_keys = ['0.5', '1.0', '1.5', '2.0', '2.5', '3.0', '3.5', '4.0', '4.5', '5.0']
    for k in ratings_keys:
        movie_data[f'rating_{k}_count'] = 0

    bars = driver.find_elements(By.CSS_SELECTOR, ".rating-histogram .barcolumn")
    for bar in bars:
        try:
            title = bar.get_attribute('data-original-title')
            href = urllib.parse.unquote(bar.get_attribute('href'))
            
            m_count = re.match(r'^([\d,]+)\s', title)
            if m_count:
                count = int(m_count.group(1).replace(',', ''))
                if '/rated/½/' in href: movie_data['rating_0.5_count'] = count
                elif '/rated/1/' in href: movie_data['rating_1.0_count'] = count
                elif '/rated/1½/' in href: movie_data['rating_1.5_count'] = count
                elif '/rated/2/' in href: movie_data['rating_2.0_count'] = count
                elif '/rated/2½/' in href: movie_data['rating_2.5_count'] = count
                elif '/rated/3/' in href: movie_data['rating_3.0_count'] = count
                elif '/rated/3½/' in href: movie_data['rating_3.5_count'] = count
                elif '/rated/4/' in href: movie_data['rating_4.0_count'] = count
                elif '/rated/4½/' in href: movie_data['rating_4.5_count'] = count
                elif '/rated/5/' in href: movie_data['rating_5.0_count'] = count
        except:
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
        views_el = stats_list.select_one('.-watches')
        if views_el and views_el.has_attr('aria-label'):
            m_views = re.search(r'([\d,]+)', views_el['aria-label'])
            movie_data['views'] = int(m_views.group(1).replace(',', '')) if m_views else 0
            
        likes_el = stats_list.select_one('.-likes')
        if likes_el and likes_el.has_attr('aria-label'):
            m_likes = re.search(r'([\d,]+)', likes_el['aria-label'])
            movie_data['likes'] = int(m_likes.group(1).replace(',', '')) if m_likes else 0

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

    # Manual computatioon of avg_rating (not present for smaller movies)
    if not movie_data.get('avg_rating'):
        total_score = sum(movie_data.get(f'rating_{k}_count', 0) * float(k) for k in ratings_keys)
        total_votes = sum(movie_data.get(f'rating_{k}_count', 0) for k in ratings_keys)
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

    cast_names = [
        element.text.strip()
        for element in soup.select('#tab-panel-cast .cast-list a.text-slug')
    ]
    if not cast_names:
        cast_names = json_names(movie.get('actor'))
    for i in range(5):
        movie_data[f'actor_{i+1}'] = cast_names[i] if i < len(cast_names) else ""

    studio_names = [
        element.text.strip()
        for element in soup.select('a[href^="/studio/"]')
    ]
    if not studio_names:
        studio_names = json_names(movie.get('productionCompany'))
    for i in range(2):
        movie_data[f'studio_{i+1}'] = studio_names[i] if i < len(studio_names) else ""
    
    country_names = [
        element.get_text(' ', strip=True)
        for element in soup.select('a[href^="/films/country/"]')
    ]
    if not country_names:
        country_names = json_names(movie.get('countryOfOrigin'))
    movie_data.pop('country', None)
    movie_data['country_1'] = country_names[0] if country_names else ""
    
    language_names = [
        element.text.strip()
        for element in soup.select('a[href^="/films/language/"]')
    ]
    if not language_names:
        language_names = json_names(movie.get('inLanguage'))
    movie_data['primary_language'] = language_names[0] if language_names else ""

    genre_names = [
        element.text.strip()
        for element in soup.select('a[href^="/films/genre/"]')
    ]
    if not genre_names:
        genre_names = json_names(movie.get('genre'))
    movie_data['genre_1'] = genre_names[0] if genre_names else ""

    # Don't need theme
    #themes = soup.select('a[href^="/films/theme/"]')
    #for i in range(2): movie_data[f'theme_{i+1}'] = themes[i].text.strip() if i < len(themes) else ""

    crew_tab = soup.select_one('#tab-panel-crew')
    if crew_tab:
        def get_crew_from_soup(target_soup, role_name, limit):
            headers = target_soup.select('h3')
            for h in headers:
                if role_name.lower() in h.text.lower():
                    sluglist = h.find_next_sibling('div', class_='text-sluglist')
                    if sluglist:
                        return [a.text.strip() for a in sluglist.select('a.text-slug')][:limit]
            return []

        directors = get_crew_from_soup(crew_tab, 'Director', 3)
        if not directors:
            directors = json_names(movie.get('director'))
        for i in range(3): movie_data[f'director_{i+1}'] = directors[i] if i < len(directors) else ""
        producers = get_crew_from_soup(crew_tab, 'Producers', 3)
        for i in range(3): movie_data[f'producer_{i+1}'] = producers[i] if i < len(producers) else ""
        writers = get_crew_from_soup(crew_tab, 'Writer', 1)
        for i in range(1): movie_data[f'writer_{i+1}'] = writers[i] if i < len(writers) else ""
    else:
        directors = json_names(movie.get('director'))
        for i in range(3):
            movie_data[f'director_{i+1}'] = directors[i] if i < len(directors) else ""
        for column in ['producer_1', 'producer_2', 'producer_3', 'writer_1']:
            movie_data[column] = ""

    return compute_stats(movie_data)


# For values that are availables but that we missed
def validate_and_retry(driver, df, max_retries=3):
    """Vérifie et réessaie les films avec valeurs manquantes"""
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
        
        # Mettre à jour les valeurs correctement
        for idx, row in retry_df.iterrows():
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
    kill_chrome()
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
                    df_watchlist = pd.DataFrame(wl)
                    watchlist_file = f"out/watchlists/{username}.csv"
                    Path(watchlist_file).parent.mkdir(parents=True, exist_ok=True)
                    df_watchlist.to_csv(watchlist_file, index=False)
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

                for idx, row in df.iterrows():
                    if row['url'] not in existing_urls:
                        movies_to_scrape.append(row.to_dict())
                    else:
                        already_in_base += 1

                watchlist_summary = (
                    f", {len(df_watchlist)} watchlist movies saved ({Path(watchlist_file).name})"
                    if scrape_watchlist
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
