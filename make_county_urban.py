import pandas as pd

# Urban = Atlanta core counties plus other large metro counties (an assumption, not a Census definition).
URBAN = {
    'Bibb', 'Chatham', 'Cherokee', 'Clayton', 'Cobb', 'Dekalb', 'Douglas', 'Fayette',
    'Forsyth', 'Fulton', 'Gwinnett', 'Henry', 'Muscogee', 'Richmond', 'Rockdale',
}

df = pd.read_csv('GA_Accidents.csv', usecols=['County'])
county = df['County'].str.strip().str.title()

counts = county.value_counts()
out = pd.DataFrame({'County': counts.index, 'Accident_Count': counts.values})
out['Is_Urban'] = out['County'].isin(URBAN)
out = out.sort_values('County')[['County', 'Is_Urban', 'Accident_Count']]

missing = URBAN - set(out['County'])
assert not missing, f'urban counties not found in data: {missing}'

out.to_csv('GA_county_urban.csv', index=False)
print(out['Is_Urban'].value_counts())
