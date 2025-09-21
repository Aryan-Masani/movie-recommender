import pandas as pd

# Read the txt file
df = pd.read_csv("movie.txt", delimiter=",")  # use ',' or ' ' depending on your file

# Save as CSV
df.to_csv("moviefile.csv", index=False)
