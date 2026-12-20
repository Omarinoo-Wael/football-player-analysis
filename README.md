# Football Player Analysis

A Streamlit app for exploring how footballers score and predicting their next-season scoring category. Enter one player’s statistics with sliders or upload a CSV to analyze multiple player-seasons and download the results.

## Try a player profile

Open **Clustering** and click **Find Player Profile** with the default values. The app assigns the player to **Prolific Goalscorer**, marks the player with a star on the scatter plot and shows the five closest player-seasons in that cluster. Smaller distances indicate more similar shooting statistics.

## How the models work

- **Classification** uses a Random Forest to predict next season’s goals per 90 category and display the probability of each class. Low is below 0.20, Average is 0.20 to under 0.50, and High is 0.50 or above.
- **Clustering** uses K-Means on five standardized features — goals, shots and non-penalty expected goals per 90, shooting accuracy and goals per shot. Similarity is measured by Euclidean distance across all five features, while the scatter plot shows two.

Both models load from saved Joblib files without retraining.

## What the data showed

The clustering analysis retained 4,392 player-seasons with at least 270 minutes played. Ward clustering gave a strong two-group split (silhouette 0.4260). For scouting, five K-Means groups (0.3331) made it easier to distinguish frequent shooters from efficient finishers.

| Profile | Player-seasons | Goals per 90 | Shots per 90 | Mean conversion |
|---|---:|---:|---:|---:|
| Prolific goalscorers | 335 | 0.544 | 3.009 | 17.1% |
| Frequent shooters | 925 | 0.236 | 2.191 | 10.2% |
| Efficient finishers | 400 | 0.182 | 0.726 | 25.2% |
| Occasional goalscorers | 1,643 | 0.049 | 0.918 | 5.0% |
| Minimal scoring involvement | 1,089 | 0.002 | 0.354 | 0.4% |

Efficient finishers converted a higher share of shots, but prolific goalscorers took over four times as many shots per 90. Small shot counts can make conversion rates unstable.

## Run locally

Clone the repository and run these commands from its root in a Python virtual environment. Keep all six `.joblib` files alongside `app.py`.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually [localhost:8501](http://localhost:8501).

## CSV uploads

Use one row per player-season with numeric statistics. Copy the header for the relevant tab or upload the original dataset. Extra columns such as player and team can stay in the file.

**Classification**

```csv
age,playing_time_mp,playing_time_min,fb_gls,fb_ast,fb_sh,fb_sot,us_xg,us_xa,key_passes_p90
25,30,2000,10,5,70,30,10,5,1.5
```

**Clustering**

```csv
fb_gls,playing_time_min,fb_sh,shots_p90,np_xg_p90,fb_sot_pct,fb_g_sh
10,1800,60,3,0.4,40,0.15
```

Clustering skips rows below 270 minutes. Enter shooting accuracy as a percentage (40) and goals per shot as a ratio (0.15).

## Credits

Developed by Omar Wael for the Machine Learning course at Future University in Egypt. Data from [Top 5 Football Dataset](https://github.com/m-mahadi/top5-football-dataset), covering 2024/25 and 2025/26.
