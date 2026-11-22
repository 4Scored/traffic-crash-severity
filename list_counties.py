import pandas as pd

df = pd.read_csv('GA_Accidents.csv', usecols=['County'])
counties = sorted(df['County'].str.strip().str.title().unique())

print(f"{len(counties)} counties")
for c in counties:
    print(c)
