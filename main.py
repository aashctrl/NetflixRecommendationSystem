import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# Load dataset
df = pd.read_csv("netflix_titles.csv")
# Keep only useful columns
df = df[["title", "listed_in", "type"]]
# Remove missing values
df["listed_in"] = df["listed_in"].fillna("")
# Convert genres into vectors
cv = CountVectorizer(stop_words="english")
genre_matrix = cv.fit_transform(df["listed_in"])
# Calculate similarity
similarity = cosine_similarity(genre_matrix)
def recommend(name, num_recommendations=5):
    # Find index
    matches = df[df["title"].str.lower() == name.lower()]
    if matches.empty:
        print("Movie/Show not found in dataset.")
        return
    index = matches.index[0]
    # Get similarity scores
    scores = list(enumerate(similarity[index]))
    # Sort by similarity
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
    print(f"\nRecommendations for '{name}':\n")
    count = 0
    for i in sorted_scores[1:]:
        print(df.iloc[i[0]]["title"])
        count += 1
        if count == num_recommendations:
            break
# Example
name_input=input("Enter Movie/Show Name: ")
recommend(name_input)

import matplotlib.pyplot as plt
genre_counts = df["listed_in"].str.split(", ").explode().value_counts().head(10)
plt.figure(figsize=(10, 6))
genre_counts.plot(kind="bar")
plt.title("Top 10 Genres in Netflix Dataset")
plt.xlabel("Genre")
plt.ylabel("Number of Titles")
plt.tight_layout()
plt.savefig("top_genres.png")
plt.show()