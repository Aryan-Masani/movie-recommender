import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

data = pd.read_csv('moviefile.csv')
#print(data.head())

df = pd.DataFrame(data)

df.drop(["Poster_Url","Original_Language","Release_Date","Vote_Count","Popularity"], axis=1, inplace=True)
#print(df.info())

genre_dummies = df['Genre'].str.get_dummies(sep=', ')
df = df.drop('Genre', axis=1).join(genre_dummies)
df['Overview'] = df['Overview'].fillna('No overview available')
genre_array = genre_dummies.values.astype(float) 
df['Vote_Average'] = pd.to_numeric(df['Vote_Average'], errors='coerce')
df['Vote_Average'] = df['Vote_Average'].fillna(df['Vote_Average'].mean())


#print(df.head())


tfidf = TfidfVectorizer(stop_words='english') # Remove common words
tfidf_matrix = tfidf.fit_transform(df['Overview'])

cosine = cosine_similarity(tfidf_matrix, tfidf_matrix)


rating_vector = np.array(df['Vote_Average']).reshape(-1, 1).astype(float)

# Combine: TF-IDF + genres + rating
X = hstack([tfidf_matrix, genre_array, rating_vector])

knn = NearestNeighbors(n_neighbors=3, metric='cosine', algorithm='brute')
knn.fit(X)

X = csr_matrix(X)  
"""distances, indices = knn.kneighbors(X[0])
print(indices)
similar_movie_indices = indices[0]  # first row
similar_movies = df['Title'].iloc[similar_movie_indices]
print(similar_movies)"""

def recommend(movie_name, k=5):
    idx = df[df['Title'] == movie_name].index[0]
    distances, indices = knn.kneighbors(X[idx], n_neighbors=k+1)
    rec_movies = df['Title'].iloc[indices[0][1:]].values
    return rec_movies
    

movie = input("Enter a movie name: ")
recommended = recommend(movie, k=5)
print("Top 5 similar movies:")
for m in recommended:
    print("-", m)
