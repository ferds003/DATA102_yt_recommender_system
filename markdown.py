data_description = """

**Brief Description**

The Global YouTube Statistics 2023 dataset comprises metadata for ~995 top YouTube channels around the world. The dataset was curated to help users analyze performance metrics such as subscriber counts, views, video uploads, and content categories across countries.

**Collection Process**

From this [kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/global-youtube-statistics-2023/data) dataset by u/Nidula Elgiriyewithan! The data is supposedly scraped and compiled by the dataset author using YouTube’s public channel statistics, likely via the YouTube Data API v3.  


**Structure of the Dataset**

There are **995 observations (rows)** and **28 variables (columns)** in this dataset. Each row in the YT Global Statistics 2023 dataset represents a single record of a popular youtuber based on recent rankings. This could contain information on a  top creators' subscriber counts, video views, upload frequency, country of origin, earnings, and various other attributes. Each column represents a characteristic or variable related to the specific youtuber.


**Variables in the Dataset**

In order to better understand the constitution of the YT Global Statstics 2023 dataset, each of the 28 variables will be listed down and further explained below:

1. rank: Position of the YouTube channel based on the number of subscribers
2. Youtuber: Name of the YouTube channel
3. subscribers: Number of subscribers to the channel
4. video views: Total views across all videos on the channel
5. category: Category or niche of the channel
6. Title: Title of the YouTube channel
7. uploads: Total number of videos uploaded on the channel
8. Country: Country where the YouTube channel originates
9. Abbreviation: Abbreviation of the country
10. channel_type: Type of the YouTube channel (e.g., individual, brand)
11. video_views_rank: Ranking of the channel based on total video views
12. country_rank: Ranking of the channel based on the number of subscribers within its country
13. channel_type_rank: Ranking of the channel based on its type (individual or brand)
14. video_views_for_the_last_30_days: Total video views in the last 30 days
15. lowest_monthly_earnings: Lowest estimated monthly earnings from the channel
16. highest_monthly_earnings: Highest estimated monthly earnings from the channel
17. lowest_yearly_earnings: Lowest estimated yearly earnings from the channel
18. highest_yearly_earnings: Highest estimated yearly earnings from the channel
19. subscribers_for_last_30_days: Number of new subscribers gained in the last 30 days
20. created_year: Year when the YouTube channel was created
21. created_month: Month when the YouTube channel was created
22. created_date: Exact date of the YouTube channel's creation
23. Gross tertiary education enrollment (%): Percentage of the population enrolled in tertiary education in the country
24. Population: Total population of the country
25. Unemployment rate: Unemployment rate in the country
26. Urban_population: Percentage of the population living in urban areas
27. Latitude: Latitude coordinate of the country's location
28. Longitude: Longitude coordinate of the country's location

"""

data_cleaning = """

All variables are accounted for and there is `no observation for incorrect data types`.

However, the video views variable is an interesting case since it is represented as a float64 instead of int64. Floats tend to be less precise when the value is really high or really low, but it could represent a wider range than an integer could.
This is an acceptable compromise since video views tend to get really large especially if viewers viewed a video multiple times.
Instead of the precise video views for large numbers, an estimate is replaced (see max number in video views).
For large numbers, the precision is not that important for our findings. When the numbers are really high, estimates are sufficient to find trends and patterns since small precise numbers do not have a big effect on the most significant digits that are estimated.

Despite multiple YouTube channels being under the same person/company, the group decided not to combine or remove them as these channels may have different premises/content amongst them. There are `995 unique youtuber entities`.

Insights:

- There are `3 duplicate title entries` belonging to unique YouTube channels. These dupliactes seems to be managed by the same person. Since these channels may have different content, we decided not to `drop` it.
- There are `50 unique countries` present in the dataset, 49 excluding nan. There are no duplicate entries for the country variable.
- There are `50 unique abbreviations` present in the dataset, 49 excluding nan. There are no duplicate entries for the abbreviation variable.
- There are `15 entities` present in the dataset for the variable channel_type, `14 excluding nan`. There are no duplicates for the variable channel_type.
- Since the EDA will focus on, youtuber, subscribers, video views, and country features, we decided not to include them on the checking of unique values.
- Since category is an important feature, it's important to remove these NaN values. They are not plenty so it should not affect the results that much. Thus, we can drop them.
- Country is also an important feature and it cannot have a NaN value. Since we cannot infer the country of a data point due to limited supporting features, the best method of imputation is dropping them.
- As we can see, after dropping the rows without countries, the rows with NaN values have significantly dropped.
- Investigating on subscribers_for_last_30_days and video_views_for_the_last_30_days on why it has a lot of missing values. It turns out `NaN` is the default value for `0`. These NaN are made into value of 0.
"""

res_q = """

## **How can we develop a content-based recommendation system that identifies and suggests similar YouTube channels to a given creator—based on their content category, channel type, and audience size—to foster creativity and strategic growth?**

"""

res_code = """

from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import TfidfVectorizer

youtube_df = youtube_df.dropna(subset=['channel_type'])

features_df = youtube_df[['youtuber', 'category', 'channel_type', 'country', 'subscribers', 'video views']].copy()

categorical_features = ['category', 'channel_type', 'country']
encoder = OneHotEncoder(handle_unknown='ignore')
encoded_categorical_features = encoder.fit_transform(features_df[categorical_features]).toarray()

numerical_features = ['subscribers', 'video views']
scaler = MinMaxScaler()
scaled_numerical_features = scaler.fit_transform(features_df[numerical_features])

X = pd.concat([pd.DataFrame(encoded_categorical_features), pd.DataFrame(scaled_numerical_features)], axis=1)
cosine_sim = cosine_similarity(X, X)

def recommend_channel(youtuber_name, cosine_sim_matrix, df, top_n=5):
    # Get the index of the youtuber
    youtuber_index = df[df['youtuber'] == youtuber_name].index[0]

    # Get the pairwise similarity scores of all youtubers with that youtuber
    sim_scores = list(enumerate(cosine_sim_matrix[youtuber_index]))

    # Sort the youtubers based on the similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get the scores of the top_n most similar youtubers
    sim_scores = sim_scores[1:top_n+1]

    # Get the youtuber indices
    youtuber_indices = [i[0] for i in sim_scores]

    # Return the top_n most similar youtubers
    return df['youtuber'].iloc[youtuber_indices]
"""

res2_q = """
Aside from the implementation above, another technique widely used is to acuqire a word embedding/vector from a given text.

The team utilized a Term Frequency-Inverse Document Frequency (Tfidf) vectorizer that does counts the frequency of the word among the corpus document which is in this case is made from the category, country and channel_type features.
"""
res2_code = """

## FUNCTIONS FOR MODELLING BELOW!! Proceed with caution here please :)
# --- Step 0: Clean and pad input --- FROM JOSH: PHRASE SIMILARITY
def clean_user_input(text):
    for word in text.lower().split():
        if word in ENGLISH_STOP_WORDS:
            text = text.replace(word, "")
    return text


def pad_string(string, max_len):
    token = string.split()
    needed_token = max_len - len(token)
    if needed_token > 0:
        token += ["fillerword"] * needed_token
    return " ".join(token)


# --- Step 1: Preprocessing and vectorizing ---
yt_df["recommender_string"] = (
    yt_df["category"].fillna("")
    + " "
    + yt_df["country"].fillna("")
    + " "
    + yt_df["channel_type"].fillna("")
).str.lower()

max_tokens = yt_df["recommender_string"].apply(lambda x: len(x.split())).max()
yt_df["recommender_string"] = yt_df["recommender_string"].apply(
    lambda x: pad_string(x, max_tokens)
)

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(yt_df["recommender_string"])

# --- Step 2: Recommender function ---
def recommend_from_phrase(user_input, top_n):
    user_input_clean = clean_user_input(user_input)
    user_input_padded = pad_string(user_input_clean, max_tokens)
    user_vector = vectorizer.transform([user_input_padded])

    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
    yt_df["similarity_score"] = similarity_scores

    top_creators = yt_df.sort_values(
        by=["similarity_score", "subscribers"], ascending=[False, False]
    ).head(top_n)
    return top_creators[
        ["youtuber", "category", "country", "channel_type", "similarity_score"]
    ]
"""

data_modelling = """

## Data Preprocessing
The data was already cleaned. However, for this specialized operation, we still need to clean `channel_type`
as this will be a part of the analysis. The missing values cannot be infered 
since each youtube has a unique `channel_type` and cannot be imputed with the mode value.

## Feature Engineering

To compare YouTubers, we need to convert their attributes into a numerical format that our model can understand. This process is called feature engineering.

We selected the following features to define a YouTuber's profile:
* `category`
* `channel_type`
* `country`
* `subscribers`
* `video views`

These features would define how two Youtube channels are similar. These are a mix of categorical and numerical data.

* For the categorical features (`category`, `channel_type`, `country`) we used one-hot encoding.
* For the numerical features (`subscribers`, `video views`), we used Min-Max scaling. This is important because it prevents features with large values from disproportionately influencing the similarity calculation over features with smaller values.

## Calculating Similarity with Cosine Similarity
We can calculate the similarity between any two YouTubers. We'll use cosine similarity for this task.

Cosine similarity is very effective operation for this kind of recommendation system because it focuses on the "direction" of the feature vectors rather than their magnitude, making it robust to differences in, for example, absolute subscriber counts.

## Creating the Recommendation Function
Now we'll create a function that takes a YouTuber's name as input and returns a list of the most similar YouTubers

"""
conclusion = """

## CONTENT BASED FILTERING
The content-based filtering approach, using cosine similarity successfully provides relevant YouTube channel recommendations. The model is lightweight, interpretable, and effectively uses Youtuber channel data to facilitate content discovery for creators.

To enhance the system's performance and provide more nuanced recommendations, future work could focus on expanding the dataset to include emerging creators and channels with fewer than 1 million subscribers to provide valuable insights for creators at all stages of their growth.

## TFIDF-BASED RECOMMENDER
The phrase-based recommender system successfully demonstrates a content-based filtering approach for suggesting similar YouTube creators, using only metadata such as category, channel type, and country. It is lightweight, interpretable, and works well for high-level discovery.

However, statistical limitations arise from the nature of TF-IDF:

* When evaluating phrases containing multiple categories, such as "Tech and Entertainment", TF-IDF assigns higher weight to frequent or longer tokens, skewing similarity scores.

Thus, while the system aligns with the research goal of promoting content discovery and growth strategy, future improvements could involve:

*  Term weighting (e.g., adjusting TF-IDF or switching to other embedding models)

*  Richer user preferences (beyond subscribers, like niche-level, content tone, or engagement style)

*   More diverse datasets (including emerging creators under 1M subs)

"""
