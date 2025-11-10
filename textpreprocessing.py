import pandas as pd 
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import ngrams
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from collections import Counter
import string

# nltk.download('vader_lexicon')
# nltk.download('punkt')
# nltk.download('stopwords')

def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = "".join([char for char in text if char not in string.punctuation])
    
    # Tokenize the text
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    
    return filtered_tokens

def main():
    sample_size = 20  # limit the sample size of the dataset. Requirement: 20
    data = pd.read_csv('disney.csv', encoding="latin1") # load the relevant columns dataset
    print(data.head()) # print the first 5 rows of the dataset
    sampled_data = data.sample(n=sample_size, random_state=1, ignore_index=True).copy() # sample the dataset
    print(sampled_data) # print the shape of the sampled dataset

    # Preprocess the review texts using semantics preprocessing and using VADER for sentiment analysis
    sia = SentimentIntensityAnalyzer()
    
    # 1. Get the full sentiment score dictionary
    sampled_data['sentiment_scores'] = sampled_data['Review_Text'].astype(str).apply(
        lambda text: sia.polarity_scores(text)
    )
    
    # 2. Extract the 'compound' score (the main score from -1 to +1)
    sampled_data['compound_score'] = sampled_data['sentiment_scores'].apply(
        lambda score_dict: score_dict['compound']
    )

    # 3. Create a simple 'Positive', 'Negative', 'Neutral' label
    def get_sentiment_label(compound_score):
        if compound_score >= 0.05:
            return 'Positive'
        elif compound_score <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    sampled_data['sentiment_label'] = sampled_data['compound_score'].apply(get_sentiment_label)

    # Preprocess the review texts using N-Grams
    # 1. Apply the cleaning function to the 'Review_Text'
    sampled_data['cleaned_tokens'] = sampled_data['Review_Text'].astype(str).apply(
        lambda text: preprocess_text(text)
    )
    
    # 2. Create one giant list (a "bag of words") from all reviews
    all_words = [word for tokens_list in sampled_data['cleaned_tokens'] for word in tokens_list]
    
    # 3. Generate and count bigrams (2-word phrases)
    bigrams = ngrams(all_words, 2)
    bigram_counts = Counter(bigrams)
    
    # 4. Generate and count trigrams (3-word phrases)
    trigrams = ngrams(all_words, 3)
    trigram_counts = Counter(trigrams)

    # ------------------------------------------------------------------
    # STEP 4: DISPLAY ALL RESULTS FOR YOUR REPORT
    # ------------------------------------------------------------------
    print("\n========================================================")
    print("           ANALYSIS RESULTS FOR YOUR REPORT           ")
    print("========================================================")

    # --- Sample of the completed DataFrame ---
    print("\n--- 1. Sample of Processed Data (First 5 Reviews) ---")
    print("This table shows the new columns you created.")
    print(sampled_data[['Rating', 'sentiment_label', 'compound_score', 'Review_Text', 'cleaned_tokens']])
    
    # --- Sentiment Analysis Results (for your pie chart) ---
    print("\n--- 2. Sentiment Analysis Results ---")
    print("Use these percentages for your pie chart.")
    sentiment_distribution = sampled_data['sentiment_label'].value_counts(normalize=True) * 100
    print(sentiment_distribution.to_string(float_format="%.2f%%"))

    # --- N-gram Analysis Results (for your tables/charts) ---
    print("\n--- 3. N-gram Analysis Results ---")
    
    print("\nTop 20 Bigrams (2-word phrases):")
    print("---------------------------------")
    for (phrase, count) in bigram_counts.most_common(20):
        print(f"'{' '.join(phrase)}': {count} times")
        
    print("\nTop 20 Trigrams (3-word phrases):")
    print("----------------------------------")
    for (phrase, count) in trigram_counts.most_common(20):
        print(f"'{' '.join(phrase)}': {count} times")
        
    print("\n========================================================")
    print("                    ANALYSIS COMPLETE                     ")
    print("========================================================")

main()