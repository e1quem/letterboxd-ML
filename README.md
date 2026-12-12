<!-- ![Python](https://img.shields.io/badge/python-3.10+-blue.svg)-->
<!-- ![CatBoost](https://img.shields.io/badge/ML-CatBoost-yellow.svg)-->

# Predictable taste?

## Abstract
Can someone's movie taste be understood, modeled and forecasted by a cold-hearted machine? We answer this question through machine learning methods and Letterboxd data. Using web-scraping techniques, we fetch movie ratings of the fifty most popular users of the platform and compile a set of 34,908 movies metadata records. We forecast ratings using a CatBoost regressor based on various features: user metrics, metadata and platform-level signals. Our model achieves a 0.54 mean R² and a 35% exact hit rate across 137,545 observations, while a mean-only baseline obtains a 21% hit rate. Accuracy improves to 78% and 94% when allowing a margin of respectively ±0.5 and ±1.0 stars. While a minimum amount of ratings is needed (approximately a thousand), results suggest that our model's performance depends mainly on user style and consistency, with better structured rating distributions being associated with higher performance. The moderate performance of this model underlines that rating remains mostly affected by unobserved, qualitative variables such as individual sentiment, that do not translate into improved accuracy when adding NLP-measurement sentiment to our features set.

<!-- Your Letterboxd watchlist is too long? No idea of which movie to pick for tonight? Don't worry, use this machine learning algorithm to artificially replicate your cinematographic taste in order to choose the perfect statistical match! No passion, only numbers. -->

## Introduction

[Letterboxd](https://letterboxd.com) is an online social network for movie enthusiasts. Users keep track of movies they've seen and rate them on a 0.5 to 5-star scale, with the option to "like" a movie: a binary independent variable. <!--When a user adds any movie to its top-four all-time favorites, he becomes a "fan" of said movie. Finally, users can save movies they want to see in their "watchlist". --> Rating distributions and user reviews are accessible to anyone online.

<!-- **Disclaimer**: Rated movies have a lot of varied features. On a small sample, this algorithm will struggle to learn anything different than the mean rating. To ensure good performance and algorithmic confidence for high and low ratings, a profile with consistent ratings of 1000+ movies is recommended. In this example, we obtain high performances using [Karsten's Letterboxd profile](https://letterboxd.com/Kurstboy/) (2225 rated movies). -->

## I. Web-scraping

We extract user's history and movie metadata from Letterboxd through web-scraping, relying on Selenium and Undetected ChromeDriver to bypass Cloudflare detection. We save in a user-specific file the name, URL and rating of each and every movie this user has rated. We then extract relevant metadata of those movies by loading fetched URLs in an automated Chrome browser, including:
- **Film attributes**: ```title```, ```year```, ```duration_mins```, ```genre```, ```actors```, ```directors```, ```writer```, ```producers```, ```studios```, ```country```, ```primary_language```
- **Platform metrics**: ```views```, ```likes```, ```fans```, ```avg_rating```, ```total_ratings```, ```rating_count``` (per rating level)

We only fetch the first five actors and the main writer of the film. We also compute metrics, such as ```rating_std_dev```, ```rating_ratio``` (ratings-to-view ratio) and ```like_view_ratio``` (like-to-views ratio). This metadata scraping is time-consuming (~1.3 sec/movie) to stay within Cloudflare restrictions. We do not use TMDB's API since going through Letterboxd scraping remains mandatory in order to obtain platform-specific metrics. When a movie's metadata has been extracted once, we store it in ```metadata.csv``` to avoid scraping it twice: the more users are added to the database, the fewer movies need to be scraped.

Our sample focuses on the [50 most popular Letterboxd users](https://letterboxd.com/members/popular/) (cinema critics, writers, podcasters and influencers) whose popularity is defined as the total amount of likes they obtained on their film reviews. Our combined sample tallies 2.6M followers and 137,584 rated movies, of which many overlap: there are 34,908 individual entries [Figure 1](#figure-1).

<a id="figure-1"></a>
**Figure 1: Sample characteristics** (N = 50 users)
| Measure | Total | Mean | Min | Max |
|---|---:|---:|---:|---:|
| Rated movies | 137,584 | 2,751.680 | 395 | 10,746 |
| Eligible observations | 137,438 | 2,748.760 | 395 | 10,726 |
| Out-of-sample predictions | 137,545 | 2,750.900 | 395 | 10,730 |

## II. Machine learning model

We begin our rating-forecasting task by engineering custom features, including metadata variables (release year, director, genre, lead actor, studio, country), Letterboxd-specific ones (rating ratio, 5-star count, rating skewness) and collaborative features (correlation with other users' and their average rating). We rely on computation after data splits or collaborate features that are independent and folds to avoid data leakage. Combined features, such as $Director + Writer$ or $Genre + Country$, are too scarce and not optimal for our sample scale. We discard low-performing features (themes, technical crew, alternative titles, release data). We've tried using sentiment analysis of a given user's reviews using RoBERTa, but the low performance of those added features led us to remove them as well.

We apply our model to each user, with five random 80/20 splits. Our CatBoost regressor predicts the difference between the user's rating and the film's public Letterboxd average based on 25 features. We round predictions to the nearest, discrete half-star rating for R² and hit rate evaluation. We use CatBoost for its strong performance on small, mixed-type tabular data such as movie metadata, with 1,200 iterations, 6 depth and a learning rate of 0.015. After iteration on all 50 users, the summary per user is exported to ```out/performance.csv``` and each rating forecast is exported to ```out/predictions.csv```.

## III. Overall results

To assess the performance of our model, we use user-weighted and observation-weighted averages [Figure 2](#figure-2). Across 137,545 rating forecasts, we obtain a 0.544 mean R², above 0.40 and 0.60 for respectively 84% and 44% of users. Our exact half-star hit rate is 34.9%, while predictions fall within a ±0.5 and ±1.0 rating increment in respectively 78.5% and 93.9% of cases. The ```std_diff``` variable measures the difference between the observed user rating standard deviation and the predicted rating standard deviation. Our model is most often more conservative than observed ratings, hence a lower ```std_diff``` indicates more variance in its predictions, while a high value denotes mean-reverting behavior. [Figure 3](#figure-3) precisely underlines this result, showing higher performance associated with a lower standard-deviation difference.

<a id="figure-2"></a>
**Figure 2: Performance aggregates** (N = 50 users; 137,438 observations)

**User-weighted**

| Metric | Mean | Median | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| R² | 0.544 | 0.554 | 0.169 | -0.277 | 0.779 |
| Mean error | 0.477 | 0.472 | 0.108 | 0.170 | 0.653 |
| Hit rate | 34.9% | 34.0% | 10.1% | 22.3% | 83.0% |
| Hit rate ±0.5 | 78.5% | 78.9% | 8.0% | 64.0% | 98.7% |
| Hit rate ±1.0 | 93.9% | 94.3% | 3.5% | 87.7% | 99.1% |
| std_diff | 0.223 | 0.224 | 0.073 | 0.106 | 0.394 |

**Observation-weighted**

| Metric | Mean | Median | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| R² | 0.551 | 0.554 | 0.169 | -0.277 | 0.779 |
| Mean error | 0.478 | 0.472 | 0.108 | 0.170 | 0.653 |
| Hit rate | 34.1% | 34.0% | 10.1% | 22.3% | 83.0% |
| Hit rate ±0.5 | 78.6% | 78.9% | 8.0% | 64.0% | 98.7% |
| Hit rate ±1.0 | 94.1% | 94.3% | 3.5% | 87.7% | 99.1% |
| std_diff | 0.224 | 0.224 | 0.073 | 0.106 | 0.394 |

<br>

<p>
  <a id="figure-3"></a><img src="out/figures/FIG3.svg" width="375" align="left">
  <a id="figure-4"></a><img src="out/figures/FIG4.svg" width="375" align="right">
</p>
<br clear="both">

<br>

In [Figure 4](#figure-4), we observe that neither performance nor hit rate increases with sample size, indicating that our model performance does not necessarily improve with scale, but relies on other factors, such as user rating style or consistency. To test this hypothesis, we compare user rating-distribution metrics, such as skewness, kurtosis, extreme frequency $(len(0.5)+len(5.0))/len(ratings)$, and entropy [Figure 5](#figure-5) (we exclude the profile of murielcampos, an outlier). We notice that negative excess kurtosis and high entropy are correlated with higher R². The entropy factor probably helps our model to leave its mean-reverting habit: it is easier to spot trends when extreme ratings are more frequent. Negative kurtosis translates the same idea: when ratings are more spread out, the model performs better. However, the relative frequency of extreme ratings and the skewness of ratings do not play a significant role in improving the model's performance.

<a id="figure-5"></a>
<p align="center">
  <img src=out/figures/FIG5.svg width="500">
</p>

Using a parity plot [Figure 6](#figure-6), we notice the positive trend in predicted non-rounded ratings, which consistently overestimates low ratings and underestimates high ratings, reflecting the behavior of a rather mean-reverting model. It is interesting to note the shorter tails for the 3.5 and 4.0 ratings, which are to be expected since these are among the most frequent ratings assigned by users in our sample [Figure 7](#figure-7). It is however surprising to observe such large tails for the 3.0 ratings, which is the second most frequent rating in the dataset, and the rather short tails of the 4.5 rating, which is almost as frequent as the 2.5 and 5.0 ratings. This once again suggests that frequency does not correlate with accuracy, but rather with rating type: "good" (3.5, 4.0) and "really good" (4.5) movies seem easier to predict than "excellent" (5.0) or "terrible" ones (0.5, 1.0, 1.5).

<p>
  <a id="figure-6"></a><img src="out/figures/FIG6.svg" width="375" align="left">
  <a id="figure-7"></a><img src="out/figures/FIG7.svg" width="375" align="right">
</p>
<br clear="both">

<br>

[Figure 8](#figure-8) further emphasizes the mean-reverting behavior of our model with a residual analysis that reflects our previous finding. Overall, the residual distribution is slightly negatively skewed.

<p>
  <a id="figure-8"></a><img src="out/figures/FIG8.svg" width="375" align="left">
  <a id="figure-9"></a><img src="out/figures/FIG9.svg" width="375" align="right">
</p>
<br clear="both">


## IV. User example

With 4,280 hours of watchtime, kurstboy — the number one most popular Letterboxd user — is a perfect case study. [Figure 10](#figure-10) gives a brief visual summary of his movie-watching habits. [Figure 11](#figure-11) underlines the correlation between the numeric variables used by the model for this user.

<a id="figure-10"></a>
<p align="center">
  <img src=out/figures/FIG10.svg width="800">
</p>

<a id="figure-11"></a>
<p align="center">
  <img src=out/figures/FIG11.png width="500">
</p>

After our 5 random splits, our model obtains a 0.664 out-of-sample R² and a 38.58% hit rate: an acceptable result for a model trained on human sentiment-driven data. Out of 2390 predictions, our model forecasts the exact grade correctly for 922 films, and falls within a ±0.5 and ±1.0 error for 2,013 and 2,296 movies, respectively. [Figure 12](#figure-12) underlines performance across rating ranges: the shape of the exact hit distribution broadly follows the skewness of kurstboy's profile towards higher ratings ([Figure 10](#figure-10)). Our model mostly inflates ratings as it mostly overshoots in its predictions until the 3.5 level, and underestimates from there on. Accuracy worsens for low ratings (under 3.0), and the model struggles to distinguish a 4.5 from a 5.0 movie, with this perfect grade being the one where it most frequently fails.

<a id="figure-12"></a>
<p align="center">
  <img src=out/figures/FIG12.svg width="500">
</p>

The weights of top features are summarized in a SHAP plot [Figure 13](#figure-13): we observe that other users ratings, amount of extreme ratings, director and genre play an important role in defining this user's preferences.

<a id="figure-13"></a>
<p align="center">
  <img src=out/figures/FIG13.png width="500">
</p>

Finally, the crucial answer. Letterboxd has a watchlist feature: we can use our model to forecast which movie the user is most likely to enjoy, or despise. For kurstboy's model, *A Brighter Summer Day* (1991) is predicted to have a 5.0 rating, while *Sansho the Bailiff* (1954), *The Ascent* (1977), *The Cranes Are Flying* (1957) and *Margaret* (2011) are forecasted to be 4.5s. On the other hand, he should imperatively avoid watching *Monkey in the Middle* (2014) and *Space Chimps* (2008) for which we forecast a 0.5 and 1.0 rating, respectively. However, he should watch them if his goal is to improve the performance of our algorithm: his ratings on these movies will further help our model to understand what features make a good (bad) movie according to this user.
