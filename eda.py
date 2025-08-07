eda_info = """

Some of columns were imputed as these values were deemed not needed for the youtube recommender system in the perspective of our target audience. Based on observing the pairplots and the correlation heatmap and annotated values we can conlude the following features have high correlation to each other that can be used for the recommender system:

- category is highly overall correlated with channel_type
- channel_type is highly overall correlated with category
- highest_monthly_earnings is highly overall correlated with highest_yearly_earnings and 5 other fields
- highest_yearly_earnings is highly overall correlated with highest_monthly_earnings and 5 other fields
- lowest_monthly_earnings is highly overall correlated with highest_monthly_earnings and 5 other fields
- lowest_yearly_earnings is highly overall correlated with highest_monthly_earnings and 5 other fields
- rank is highly overall correlated with subscribers and 1 other fields
- subscribers is highly overall correlated with rank and 1 other fields
- uploads is highly overall correlated with video_views_rank
- video views is highly overall correlated with highest_monthly_earnings and 6 other fields
- video_views_for_the_last_30_days is highly overall correlated with highest_monthly_earnings and 4 other fields
- video_views_rank is highly overall correlated with highest_monthly_earnings and 6 other fields
"""
stat_info = """
The dataset consists of 834 YouTube channels. On average, these channels have approximately 22.99 million subscribers, 11.39 billion video views, and have uploaded around 10,834 videos. 
However, the standard deviations are quite large, indicating a wide range in channel sizes and activity. 
For example, while the mean subscriber count is about 23 million, the maximum reaches 245 million. Similarly, video views range from 0 to 228 billion, and uploads span from 0 to over 301,000 videos, 
highlighting the presence of outliers. The medians (17.6M subscribers, 7.77B views, 949 uploads) suggest that most channels are smaller than the average, meaning the data is right-skewed due to a few extremely large channels.

"""
##MLR:

mlr = """

To understand the key factors influencing a channel's total video views, we conducted a multiple linear regression analysis. 
First, we cleaned the dataset by removing irrelevant columns (e.g., names, dates, identifiers) and handled missing values. 
Categorical variables were encoded using one-hot encoding, and only numeric, non-constant features were retained.

"""
mlr_preprocessing = """"

# Make a copy to preserve the original
df = yt_df.copy()

# Drop clearly irrelevant columns for modeling
irrelevant_cols = ['Unnamed: 0', 'youtuber', 'title', 'abbreviation', 'created_date']
df = df.drop(columns=[col for col in irrelevant_cols if col in df.columns], errors='ignore')

# Identify categorical columns to dummy-code
categorical_cols = df.select_dtypes(include='object').columns.tolist()

# Convert categorical to dummy variables
df_dummies = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Drop rows with any missing values
df_clean = df_dummies.dropna()

# Ensure all columns are numeric
df_clean = df_clean.apply(pd.to_numeric, errors='coerce')
df_clean = df_clean.rename(columns={'video views': 'video_views'})
# Show resulting shape and sample
print("Final cleaned data shape:", df_clean.shape)
df_clean.head()

"""
mlr_results = """

Add  subscribers                    | p-value 0.000000
Add  uploads                        | p-value 0.000003
                            OLS Regression Results                            
==============================================================================
Dep. Variable:            video_views   R-squared:                       0.641
Model:                            OLS   Adj. R-squared:                  0.641
Method:                 Least Squares   F-statistic:                     733.5
Date:                Fri, 01 Aug 2025   Prob (F-statistic):          2.29e-183
Time:                        14:34:40   Log-Likelihood:                -20035.
No. Observations:                 823   AIC:                         4.008e+04
Df Residuals:                     820   BIC:                         4.009e+04
Df Model:                           2                                         
Covariance Type:            nonrobust                                         
===============================================================================
                  coef    std err          t      P>|t|      [0.025      0.975]
-------------------------------------------------------------------------------
const       -4.015e+09   5.14e+08     -7.818      0.000   -5.02e+09   -3.01e+09
subscribers   653.8846     17.436     37.502      0.000     619.660     688.109
uploads      3.992e+04   8495.136      4.699      0.000    2.32e+04    5.66e+04
==============================================================================
Omnibus:                      417.245   Durbin-Watson:                   2.039
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            51815.687
Skew:                          -1.272   Prob(JB):                         0.00
Kurtosis:                      41.789   Cond. No.                     4.77e+07
==============================================================================

Notes:
[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
[2] The condition number is large, 4.77e+07. This might indicate that there are
strong multicollinearity or other numerical problems.

=========== REGRESSION EQUATION ===========

video_views = -4014719768.472 + 653.885·subscribers + 39917.476·uploads

"""
mlr_interpretation = """

After selection, two features remained in the final model: subscribers and uploads.

These variables were used to predict the target variable video_views.

The final regression model had an R-squared of 0.641, indicating that approximately 64.1% of the variance in video views is explained by the number of subscribers and uploads.

Both predictors were highly statistically significant (p-values < 0.001), suggesting strong evidence of their impact on video views.

The estimated regression equation is:
video_views = -4014719768.472 + 653.885·subscribers + 39917.476·uploads

This implies:

*  Every additional subscriber is associated with an increase of ~654 views on average.
*  Every additional upload contributes ~39,917 more views, holding subscribers constant.

"""

anova_info = """

### Do youtubers with similar categories, channel_type, and country of origin show significant difference in subscribers?

Since we are analyzing the effects of three categorical variables (category, country, and channel type) on subscriber count, we will use Three-Way ANOVA for this. Thus, we need to define hypotheses for each main effect, two-way interaction, and the three-way interaction.

Main Effects:

*   H₀ (Category): There is no difference in mean subscriber count across different content categories.
*   H₀ (Country): There is no difference in mean subscriber count across countries.
*   H₀ (Channel Type): There is no difference in mean subscriber count across channel types.


Two-Way Interactions:

*   H₀ (Category × Country): There is no interaction effect between category and country on subscriber count.

*   H₀ (Category × Channel Type): There is no interaction effect between category and channel type on subscriber count.

*   H₀ (Country × Channel Type): There is no interaction effect between country and channel type on subscriber count.

Three-Way Interaction:

*   H₀ (Category × Country × Channel Type): There is no three-way interaction effect between category, country, and channel type on subscriber count.

For each hypothesis, the alternative (H₁) states that there is a significant effect or interaction.

"""

anova_results = """

C(category)                            -1.410951e+03    9.0 -4.411234e-13   
C(country)                              8.139132e+02    9.0  2.544639e-13   
C(channel_type)                         2.431332e+03    9.0  7.601378e-13   
C(category):C(country)                  6.906684e+16   81.0  2.399249e+00   
C(category):C(channel_type)             3.625217e+16   81.0  1.259330e+00   
C(country):C(channel_type)              1.937922e+16   81.0  6.731965e-01   
C(category):C(country):C(channel_type)  1.587787e+17  729.0  6.128518e-01   
Residual                                1.727212e+17  486.0           NaN   

                                          PR(>F)  
C(category)                             1.000000  
C(country)                              1.000000  
C(channel_type)                         1.000000  
C(category):C(country)                  0.049277  
C(category):C(channel_type)             0.285080  
C(country):C(channel_type)              0.610813  
C(category):C(country):C(channel_type)  0.999513  
Residual                                     NaN

"""

anova_interpretation = """

Based on the three-way ANOVA results, we find that none of the main effects (category, country, or channel type) have a statistically significant impact on subscriber count individually, as indicated by their extremely high p-values (all = 1.000). This suggests that, when considered alone, these factors do not account for meaningful differences in subscribers.

Among the interaction terms, only the interaction between category and country (C(category):C(country)) is statistically significant (F = 2.40, p = 0.049), indicating that the effect of content category on subscribers varies across different countries.

All other two-way and three-way interaction terms (e.g., category × channel type, country × channel type, and the full category × country × channel type interaction) were not statistically significant (p > 0.05). This suggests no meaningful combined influence of these factors on subscriber count.

In summary, only the interaction between content category and country appears to influence subscriber count, while other individual and combined effects do not show statistical significance.

"""

anova2 = """

### Do youtubers with similar categories, channel_type, and country of origin show significant difference in video views?
Since we are analyzing the effects of three categorical variables (category, country, and channel type) on video view count, we will use Three-Way ANOVA for this. Thus, we need to define hypotheses for each main effect, two-way interaction, and the three-way interaction.

Main Effects:
*   H₀ (Category): There is no difference in mean video view count across different content categories.

*   H₀ (Country): There is no difference in mean video view count across countries.

*   H₀ (Channel Type): There is no difference in mean video view count across channel types.

Two-Way Interactions:
*   H₀ (Category × Country): There is no interaction effect between category and country on video view count.

*   H₀ (Category × Channel Type): There is no interaction effect between category and channel type on video view count.

*   H₀ (Country × Channel Type): There is no interaction effect between country and channel type on video view count.

Three-Way Interaction:
*   H₀ (Category × Country × Channel Type): There is no three-way interaction effect between category, country, and channel type on video view count.

For each hypothesis, the alternative (H₁) states that there is a significant effect or interaction.

"""
anova2_results = """

C(category)                            -6.057676e+08    9.0 -2.933072e-13   
C(country)                             -5.112599e+10    9.0 -2.475474e-11   
C(channel_type)                        -3.686755e+07    9.0 -1.785094e-14   
C(category):C(country)                  4.531225e+21   81.0  2.437754e-01   
C(category):C(channel_type)             2.294039e+22   81.0  1.234170e+00   
C(country):C(channel_type)              2.059152e+22   81.0  1.107803e+00   
C(category):C(country):C(channel_type)  7.652673e+22  729.0  4.574513e-01   
Residual                                1.115262e+23  486.0           NaN   

                                          PR(>F)  
C(category)                             1.000000  
C(country)                              1.000000  
C(channel_type)                         1.000000  
C(category):C(country)                  0.913394  
C(category):C(channel_type)             0.295409  
C(country):C(channel_type)              0.352116  
C(category):C(country):C(channel_type)  1.000000  
Residual                                     NaN  

"""

anova2_interpretation = """

In this three-way ANOVA examining the effect of category, country, and channel type (and their interactions) on video view count, the results show that none of the main effects or interaction terms are statistically significant.

All main effects (C(category), C(country), and C(channel_type)) have p-values of 1.000, indicating that, individually, these variables do not explain any significant variance in video views.

Similarly, all interaction effects—whether two-way (C(category):C(country), C(category):C(channel_type), C(country):C(channel_type)) or three-way (C(category):C(country):C(channel_type))—have p-values well above 0.05, suggesting no significant combined effects between these categorical variables on video views.

The residual sum of squares remains extremely high relative to all other sources of variance, further supporting that the predictors used in this model do not meaningfully account for the differences in video views across the dataset.

In summary, none of the factors or their interactions appear to significantly influence video view count in this dataset. This could suggest that other variables may play a more important role in explaining variations in view counts.

"""
