import os
import pandas as pd
import gradio as gr
import io
import sys
import plotly.express as px
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# local files
from markdown import (
    data_description,
    data_cleaning,
    conclusion,
    res_q,
    res_code,
    res2_code,
    res2_q,
    data_modelling,
)
from eda import (
    eda_info,
    stat_info,
    mlr,
    mlr_preprocessing,
    mlr_results,
    mlr_interpretation,
    anova_info,
    anova_interpretation,
    anova_results,
    anova2,
    anova2_interpretation,
    anova2_results,
)

# Load your dataset
yt_df = pd.read_csv("youtube-data-cleaned.csv")
yt_df = yt_df.dropna(subset=["channel_type"])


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
yt_df1 = yt_df.copy()
yt_df1["recommender_string"] = (
    yt_df1["category"].fillna("")
    + " "
    + yt_df1["country"].fillna("")
    + " "
    + yt_df1["channel_type"].fillna("")
).str.lower()

max_tokens = yt_df1["recommender_string"].apply(lambda x: len(x.split())).max()
yt_df["recommender_string"] = yt_df1["recommender_string"].apply(
    lambda x: pad_string(x, max_tokens)
)

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(yt_df1["recommender_string"])


# --- Step 2: Recommender function ---
def recommend_from_phrase(user_input, top_n=10):
    user_vector = vectorizer.transform([user_input])
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
    yt_df1["similarity_score"] = similarity_scores

    # Sort by similarity
    similar = yt_df1.sort_values(by="similarity_score", ascending=False)

    # Top 3 similar high-profile creators
    top_creators = similar.sort_values(
        by=["similarity_score", "subscribers"], ascending=[False, False]
    ).head(top_n)

    return top_creators[
        ["youtuber", "category", "country", "channel_type", "similarity_score"]
    ]


## FROM ZACH COSINE SIMILARIRTY
features_df = yt_df[
    ["youtuber", "category", "channel_type", "country", "subscribers", "video views"]
].copy()

categorical_features = ["category", "channel_type", "country"]
encoder = OneHotEncoder(handle_unknown="ignore")
encoded_categorical_features = encoder.fit_transform(
    features_df[categorical_features]
).toarray()

numerical_features = ["subscribers", "video views"]
scaler = MinMaxScaler()
scaled_numerical_features = scaler.fit_transform(features_df[numerical_features])

X = pd.concat(
    [
        pd.DataFrame(encoded_categorical_features),
        pd.DataFrame(scaled_numerical_features),
    ],
    axis=1,
)
cosine_sim = cosine_similarity(X, X)


def recommend_channel(youtuber_name, top_n=5):
    if youtuber_name not in yt_df["youtuber"].unique():
        return f"Channel '{youtuber_name}' not found in the dataset. Please try again."

    # Get the index of the youtuber
    youtuber_index = yt_df[yt_df["youtuber"] == youtuber_name].index[0]

    # Get the pairwise similarity scores of all youtubers with that youtuber
    # Sort the youtubers based on the similarity scores
    sim_scores = list(enumerate(cosine_sim[youtuber_index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1 : top_n + 1]

    # Get the scores of the top_n most similar youtubers
    sim_df = yt_df.iloc[[i[0] for i in sim_scores]].copy()
    sim_df["similarity_score"] = [i[1] for i in sim_scores]

    # FOR THE BELOW 3_UNDER THE RADAR, get the median
    median_similarity = sim_df["similarity_score"].median()
    below_median_df = sim_df[sim_df["similarity_score"] < median_similarity]

    top_3 = sim_df.nlargest(3, "similarity_score")
    below_median_3 = below_median_df.nlargest(3, "similarity_score")

    # Return the top_n most similar youtubers and the youtubers under the radar
    return "", top_3, below_median_3


# Preview Data
channel_preview_df = pd.concat([yt_df.head(10), yt_df.tail(10)])
channel_preview_df = channel_preview_df[
    ["youtuber", "category", "country", "channel_type", "subscribers"]
].copy()

# --- GRADIO INTERFACE HERE! ---
with gr.Blocks(theme="JohnSmith9982/small_and_pretty") as demo:
    gr.Markdown("# 📺 YouTube Channel Recommender")
    gr.Markdown(
        "YT recommender system based from the `YT Global Kaggle Dataset`. As demonstration for our minor DATA102 class"
    )
    gr.Markdown(
        "**The team**: Zach De Leon, Mari Lopez, [Ferds Magallanes](https://ferds003.github.io/), Josh Ng, Jana Niu"
    )
    with gr.Tab("Phrase Recommender Demo"):
        with gr.Row():
            text_input = gr.Textbox(
                label="Enter a phrase (e.g., 'tech channels in india')", lines=1
            )
            slider = gr.Slider(
                minimum=1,
                maximum=20,
                value=5,
                step=1,
                label="Number of recommendations",
            )
        recommend_button = gr.Button("Get Recommendations")
        output_df = gr.Dataframe(
            headers=[
                "Youtuber",
                "Category",
                "Country",
                "Channel Type",
                "Similarity Score",
            ],
            datatype=["str", "str", "str", "str", "number"],
            label="Recommended Channels",
        )
        recommend_button.click(
            fn=recommend_from_phrase, inputs=[text_input, slider], outputs=output_df
        )
    with gr.Tab("Cosine SImilarity Recommender"):
        channel_input = gr.Dropdown(
            label="Enter YouTube Channel Name",
            choices=yt_df["youtuber"].dropna().unique().tolist(),
            info="Only channels found in the dataset are allowed",
            allow_custom_value=False,
        )

        recommend_btn = gr.Button("Find Similar Channels")
        warning_box = gr.Textbox(
            label="Warning: Only channels found in the dataset are allowed",
            interactive=False,
            visible=False,
        )

        top_out = gr.Dataframe(
            label="Top‑3 Similar (Most Subscribers)",
            headers=[
                "Youtuber",
                "Category",
                "Country",
                "Channel Type",
                "Subscribers",
                "Similarity",
            ],
            datatype=["str", "str", "str", "str", "number", "number"],
            interactive=True,
        )

        bottom_out = gr.Dataframe(
            label="Bottom－3 Under－the－Radar",
            headers=[
                "Youtuber",
                "Category",
                "Country",
                "Channel Type",
                "Subscribers",
                "Similarity",
            ],
            datatype=["str", "str", "str", "str", "number", "number"],
            interactive=True,
        )

        recommend_btn.click(
            fn=recommend_channel,
            inputs=[channel_input],
            outputs=[warning_box, top_out, bottom_out],
        )

    with gr.Tab("Data Curation"):
        gr.Markdown("## Dataset Description")
        gr.Markdown(data_description)
        gr.Dataframe(
            value=yt_df.head(200),
            headers=yt_df.columns.tolist(),
            datatype=[
                ("str" if pd.api.types.is_string_dtype(dtype) else "number")
                for dtype in yt_df.dtypes
            ],
            label="YT Global Statistics 2023 Dataset",
            wrap=False,
        )

        gr.Markdown("## Data Cleaning")
        gr.Markdown(data_cleaning)
        buffer = io.StringIO()
        yt_df.info(buf=buffer)
        info_str = buffer.getvalue()
        gr.Code(
            value=info_str,
            language="python",
            label="YT Global Statistics 2023 Dataset Info",
        )

    with gr.Tab("EDA and Stat Inference"):
        gr.Markdown("## Descriptive Statistics")
        gr.Markdown(stat_info)
        summary_df = yt_df[["subscribers", "video views", "uploads"]].describe()
        gr.Dataframe(
            value=summary_df, label="YT Global Statistics 2023 Dataset Summary"
        )

        gr.Markdown("## Exploratory Data Analysis")
        gr.Markdown(eda_info)
        gr.Image(value="img/fig1.png", label="Pairplot")
        gr.Image(value="img/fig2.png", label="Heatmap")

        gr.Markdown("## Visualizations")
        gr.Image(
            value="img/fig3.png", label="What are the Top 10 Categories of YouTubers?"
        )
        gr.Image(
            value="img/fig4.png", label="What are the Top 10 Countries of YouTubers?"
        )
        gr.Image(
            value="img/fig5.png",
            label="What are the Top 10 Channel Types of YouTubers?",
        )
        gr.Image(
            value="img/fig6.png", label="Scatterplot of Subscribers and Video Views"
        )
        gr.Image(
            value="img/fig7.png",
            label="Scatterplot of Relationship between Uploads and Subscribers",
        )

        gr.Markdown("## Multiple Linear Regression")
        gr.Markdown(mlr)
        gr.Code(
            value=mlr_preprocessing,
            language="python",
            label="Multiple Linear Regression Preprocessing",
        )
        gr.Markdown("### MLR Results")
        gr.Code(
            value=mlr_results,
            language="python",
            label="Multiple Linear Regression Results",
        )
        gr.Markdown(mlr_interpretation)

        gr.Markdown("## Three Way ANOVA")
        gr.Markdown(anova_info)
        gr.Code(value=anova_results, language="python", label="Three Way ANOVA Results")
        gr.Markdown(anova_interpretation)

        gr.Markdown(anova2)
        gr.Code(
            value=anova2_results, language="python", label="Three Way ANOVA Results"
        )
        gr.Markdown(anova2_interpretation)

    with gr.Tab("Modelling"):
        gr.Markdown(res_q)
        gr.Markdown(data_modelling)
        gr.Code(value=res_code, language="python", label="Modelling Code")
        gr.Markdown(res2_q)
        gr.Code(value=res2_code, language="python", label="TF-IDF Code")

    with gr.Tab("Conclusion and Future Works"):
        gr.Markdown(conclusion)

    gr.Markdown(
        "**Acknowledgements:** The team would like to thank Sir Ken Libranza for his teachings and guidance for the completion of this project :))"
    )

if __name__ == "__main__":
    # Hugging Face sets this ENV variable during deployment
    if os.environ.get("HF_SPACE_ID"):
        demo.launch()
    else:
        demo.launch(server_name="0.0.0.0", server_port=7860)
