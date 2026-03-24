import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. Load Dataset
# =====================
df = pd.read_csv("netflix_titles.csv")

print("First 5 Rows:\n", df.head())

print("\nDataset Info:\n")
df.info()

print("\nMissing Values:\n", df.isnull().sum())


# =========================
# 2. Data Cleaning
# =========================
df['director'] = df['director'].fillna("Unknown")
df['country'] = df['country'].fillna("Unknown")
df['cast'] = df['cast'].fillna("Unknown")
df['rating'] = df['rating'].fillna("Unknown")

# Convert date column
df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')

# Create new column
df['year_added'] = df['date_added'].dt.year

print("\nAfter Cleaning:\n", df.head())


# =========================
# 3. Data Analysis
# =========================

# Movies vs TV Shows (FIXED)
type_counts = df['type'].value_counts()
print("\nContent Type:\n", type_counts)

# Top Countries (Improved)
countries = df['country'].str.split(", ").explode()
top_countries = countries[countries != "Unknown"].value_counts().head(10)

# Content added over years
content_year = df['year_added'].value_counts().sort_index()

# Genre analysis (Improved)
genres = df['listed_in'].str.split(", ").explode()
top_genres = genres.value_counts().head(10)

# Numpy analysis
years = df['release_year'].to_numpy()

print("\nAverage Release Year:", np.mean(years))
print("Oldest Content:", np.min(years))
print("Newest Content:", np.max(years))


# =========================
# 4. Visualization
# =========================
plt.figure(figsize=(16,10))

# 1. Movies vs TV Shows
plt.subplot(2,2,1)
plt.bar(type_counts.index, type_counts.values)
plt.title("Movies Vs TV Shows")
plt.xlabel("Type")
plt.ylabel("Count")

# 2. Top Countries
plt.subplot(2,2,2)
plt.bar(top_countries.index, top_countries.values)
plt.title("Top 10 Countries")
plt.xticks(rotation=45)
plt.xlabel("Country")
plt.ylabel("Count")

# 3. Content Over Years
plt.subplot(2,2,3)
plt.plot(content_year.index, content_year.values)
plt.title("Content Added Over Years")
plt.xlabel("Year")
plt.ylabel("Count")

# 4. Top Genres
plt.subplot(2,2,4)
plt.bar(top_genres.index, top_genres.values)
plt.title("Top 10 Genres")
plt.xticks(rotation=45)
plt.xlabel("Genre")
plt.ylabel("Count")

plt.tight_layout()
plt.show()


# =========================
# 5. Save Cleaned Dataset
# =========================
df.to_csv("netflix_cleaned.csv", index=False)

print("\n✅ Project Completed Successfully")