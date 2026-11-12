# Traffic Accident Severity (CS7641 Group 15)
## Gauri Dadu, Kevin Lin, John Wong, Akul Ghulyani, Rajit Goel 

Midterm checkpoint. Changes since the proposal are listed at the end of Methods.

## Introduction/Background
In Georgia alone, according to [[1]](#ref0), over 300,000 car accidents occur annually. These crashes, though abrupt, aren’t random. They depend on weather conditions, road features, and cluster in certain locations. This is why we believe accident severity and crash hotspots are worth studying. 
For determining severity level, studies like [[2]](#ref1) have found that tree-based methods like random forest generally outperform gradient-boosting methods such as XGBoost. However, recurring issues like imbalanced data (i.e., vast majority of accidents being of mild severity) have led to poorer predictions for the minority severity levels (non-severe and severe). For hotspots, studies like [[3]](#ref2) have combined K-Means and Kernel Density Estimation to map accident clusters in London to group them by several weather, time, and viewability conditions.  
The dataset we are planning to use is a car accident dataset [[4-6]](#ref3) covering 49 US states, that has 7.7 million records collected from February 2016 to March 2023. We plan to use just Georgia data, bringing it down to ~170,000 records. The features include start/end longitude and latitude, accident time, weather, temperature, visibility, and road structures (e.g., whether the accident occurred at a junction, roundabout, traffic signal, etc.) 

## Problem Definition 
Models are trained on imbalanced data due to a relative lack of severe accidents. Considering that challenge, we want to predict, in Georgia, the severity level of accidents, and geographic hotspots, given car accident conditions such as weather, time of day, and road features? 
Ethically, we are motivated to reduce the risk of driver/passenger/pedestrian injury or fatality. Bringing attention to severity level and hotspot areas can help infrastructure planners make better decisions regarding road features. There is also an economic factor. Article [[7]](#ref6) reports around $18.8 billion in annual cumulative damage due to medical costs and property damage. 
In the dataset, severity is a number from 1 to 4 that shows how much a crash affected traffic. 1 means a short delay and 4 means a long delay [[4]](#ref3).

## Methods 
### Data Preprocessing Methods: 
Code: data_preprocessing.ipynb. Output: GA_Accidents.csv.
1. Georgia filter: 7.7 million US rows down to 169,234 Georgia crashes.
2. Irrelevant column removal: we removed 23 columns. These are IDs and free text (ID, Source, Description), facts known only after the crash is cleared (End_Time, End_Lat, End_Lng, Distance(mi)), place names that latitude and longitude already cover (Street, City, Zipcode, Airport_Code), and columns that are the same for every Georgia row or repeat other columns (State, Country, Timezone, Bump, Roundabout, Turning_Loop, Weather_Timestamp, Wind_Chill(F), the three twilight columns, Wind_Direction). We kept County for the urban/rural flag.
3. Data type correction of features: Start_Time is split into Hour, Day_of_Week, Month and Year. Sunrise_Sunset becomes a true/false Is_Night column, with missing values set to the most common value.
4. Duplicate removal: 169,234 rows down to 161,510.
5. Null value filling with median: for temperature, humidity, pressure, visibility, wind speed and precipitation. The median is robust to the skew and outliers common in weather data.
6. Weather grouping and encoding: Weather_Condition has many raw labels, such as "Light Rain" and "Heavy T-Storm". We group them into Clear, Cloudy, Fog, Rain, Heavy Rain, Snow/Ice, Thunderstorm and Unknown, then one-hot encode them with Unknown as the baseline.
7. Normalization of features: skipped for now. Random Forest splits on thresholds, so feature scale does not change it.

The Random Forest notebook adds these steps on top of GA_Accidents.csv:
1. Drop 2023: the data stops in March 2023, and the 2023 rows have no Severity 3 crashes (Figure 1).
2. Merge Severity 1 into Severity 2: Severity 1 has only 972 rows (0.6%), almost all from 2020 and 2022, which is too few to learn from. The model predicts 3 classes: minor (old Severity 1 and 2), Severity 3 and Severity 4.
3. Drop Year as a feature: the severity mix shifts a lot by year (Figure 1), so Year mostly tells the model how the dataset labeled that year.
4. Urban/rural flag: a crash is urban if its County is one of 15 large metro counties (the Atlanta core counties plus Chatham, Richmond, Bibb and Muscogee). GA_county_urban.csv lists which counties are urban. We use the flag only for weighting and the urban/rural goal. Neither the flag nor County is a model input.
5. Stratified 80/20 train/test split (seed 42): each class keeps the same share in both sets. The test set has 30,828 crashes.

### Supervised Learning Methods: 
1. HistGradientBoostingClassifier (in progress for the final report)
  * Using histograms, the HistGradientBoostingClassifier can handle large datasets more efficiently than traditional gradient boosting methods which is beneficial when dealing with tens of thousands of samples. 
  * Has built-in support for missing values, which allows it to handle datasets with incomplete data without requiring imputation. 
  * Features are numeric weather values, booleans, encoded categories and time features. Boosted trees consistently do best on this kind of data. 
2. RandomForestClassifier (implemented)
  * Can handle large datasets and high-dimensional data. 
  * Combines predictions from many decision trees, reducing the risk of overfitting compared to a single decision tree. 
  * Robust to noisy data and works well with categorical data. 
  * Supports class and sample weights, which we need for our imbalanced classes.

Our Random Forest (random_forest.ipynb, scikit-learn 1.9.1) gives each urban/rural and severity group the same total weight through sample_weight. Severity 4 is about 20% of rural crashes but only 5% of urban ones, so plain class weights would mostly learn rural severe crashes. Settings: 100 trees, max_depth=20, min_samples_leaf=5, max_features=0.5. The notebook labels the classes 1 (minor), 2 (Severity 3) and 3 (Severity 4).

### Unsupervised Learning Methods: 
1. HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise) (moved to the final report)
  * Has relatively simple parameterization as number of clusters does not need to be specified beforehand unlike other clustering algorithms like K-Means. 
  * Allows for arbitrary shapes of clusters which are effective when working with hotspots that follow non spherical patterns, like car accidents on a certain road. 

Our TA approved two supervised models for the midterm, with HDBSCAN after. For the final report, we will cluster Severity 4 crash locations from the training set and test whether a nearest-hotspot feature raises macro F1.

### Changes from the Proposal:

| Change | Reason |
| :--- | :--- |
| HDBSCAN moved to the final report | Approved by our TA |
| Severity 1 merged into Severity 2 | Too few Severity 1 rows (0.6%) |
| 2023 dropped | Only January to March, with no Severity 3 crashes |
| Year removed as a feature | It tracks labeling changes by year (Figure 1) |
| No normalization | Tree models do not need it |

## Results/Discussion
### Supervised Quantitative Metrics (For predicting severity level)
* Macro F1-score: weighs every severity level equally, so models can’t score well by predicting only the common minor class. 
* Balanced accuracy: average recall across classes, as plain accuracy can be misleading on imbalanced data. 
* Severity 4 recall: missing a severe crash is costly, so we will track it separately.
* Urban/rural gap: the difference in Severity 4 recall between urban and rural counties.

### Unsupervised Quantitative Metrics (For finding crash hotspots)
* Density-Based Clustering Validation: will measure how connected and well separated the hotspot DBSCAN clusters are (final report). 

### Severity Labels by Year:
![Severity mix by year](assets/img/severity_by_year.png)

Figure 1: share of each severity level by year. Severity 3 falls from 55% of crashes in 2016 to 34% in 2021, then to 13% in 2022 and 0% in 2023.

Real crash patterns are unlikely to change this fast, so the shift most likely comes from how the dataset was collected or labeled over time. That is why we dropped 2023 and left Year out of the features.

### Random Forest Results:
Test set of 30,828 crashes from 2016-2022, with 3 classes and no Year feature:

| Metric | Score |
| :--- | :---: |
| Macro F1 | 0.585 |
| Balanced accuracy | 0.611 |
| Severity 4 recall | 0.447 |
| Severity 4 recall, urban / rural | 0.411 / 0.481 |
| Urban/rural gap | 7.1 points |

![Random Forest results](assets/img/rf_results.png)

Figure 2: precision and recall for each class (left) and Severity 4 recall for all, urban and rural crashes (right).

* Minor and Severity 3: recall is 0.66 and 0.73, precision 0.77 and 0.68.
* Severity 4 is the hardest class. The weights push its recall to 0.45, well above the 0.13 in [[8]](#ref7), but precision is only 0.28: most crashes the model calls Severity 4 are not. This is the trade-off we expected from weighting. Severity 4 is 7.6% of the test set, and it measures traffic delay, which likely depends on things the dataset lacks, like lane count, crash type and clearing time.
* Urban/rural: the model finds 41% of urban and 48% of rural Severity 4 crashes. The 7.1-point gap is under our 10-point goal, even though Severity 4 is four times rarer in urban counties.
* These scores come from a random split. Because the labels shift by year (Figure 1), the model would likely score lower on a later year.

### Project Goals 

| Goal | Status |
| :--- | :--- |
| Exceed the 0.13 Severity 4 recall reported in prior work [[8]](#ref7) | Met (0.447). |
| Keep macro F1 at or above our unweighted model's | Not checked yet. Needs an unweighted run on the same split. |
| Compare Random Forest and HistGradientBoosting on all three supervised metrics | In progress. |
| Keep the Severity 4 recall gap between urban and rural counties under 10 points | Met (7.1 points). |
| Test whether nearest-hotspot membership improves macro F1 | Final report, after HDBSCAN. |

### Next Steps
1. Compare HistGradientBoosting with Random Forest on the same split and metrics, including training time.
2. Train an unweighted Random Forest on the same split as the baseline for our macro F1 goal.
3. Tune the Random Forest with a randomized search scored on macro F1, and raise Severity 4 precision without reopening the urban/rural gap.
4. Run HDBSCAN on training-set Severity 4 locations, score the clusters with Density-Based Clustering Validation, and test nearest-hotspot membership as a feature.
5. Train on earlier years and test on a later one to see how the model holds up as labels shift.
6. Check the Source column we dropped. If sources label severity differently and their mix changes by year, that would explain Figure 1.

### Expected Results 
We expect both models to struggle on the rarest severity levels, as in [[8]](#ref7). Class weighting should raise Severity 4 recall at some cost to precision. We expect severe-crash hotspots to appear along high-speed interstates and highways such as I-75, I-85, and I-285, where long delays are likely. We also expect hotspot membership to modestly improve severity prediction. 

## Gantt Chart 
[Gantt_Chart_Group15.xlsx](https://gtvault-my.sharepoint.com/:x:/g/personal/aghulyani3_gatech_edu/IQC0PLpGmYaDQ4mENIMcXAW3AZUlsO5-7gQyrJF1V3rtLT8?e=6iUURL)

<!-- TODO(Rajit): update the chart for the midterm changes -->

## Midterm Contribution Table

<!-- TODO: each person confirm their row -->

| Name | Midterm Contributions |
| :--- | :--- |
| Gauri Dadu | Data preprocessing, urban/rural county data, Random Forest implementation |
| Kevin Lin | Random Forest methods and results write-up (with Gauri) |
| John Wong | HistGradientBoosting implementation (in progress), GitHub Pages formatting |
| Akul Ghulyani | HistGradientBoosting implementation (in progress) |
| Rajit Goel | Gantt chart, midterm report write-up (preprocessing, changes from the proposal, results, next steps), report figures |

## Proposal Contribution Table

| Name | Contribution |
| :--- | :--- |
| Akul Ghulyani  | Gantt Chart, Data Visualization, Results/Discussions (Quantitative Metrics), Video Creation |
| Kevin Lin | Data cleaning methods, Unsupervised Learning methods, Video creation  |
| John Wong | Introduction/Background, Problem Definition, GitHub Pages Creation/Editing, Video Creation |
| Gauri Dadu | Data cleaning methods, Supervised Learning methods, GitHub Repository Creation, Video Creation  |
| Rajit Goel  | Results/Discussions (Quantitative Metrics, Project Goals, Expected Results), Video Creation  |

## References
<a id="ref0"></a>[1] “Georgia car accident statistics,” Burrow & Associates, https://legalatlanta.com/personal-injury-resources/accident-statistics (accessed Sep. 23, 2026).   
<a id="ref1"></a>[2] J. Tang, Y. Huang, D. Liu, L. Xiong, and R. Bu, “Research on traffic accident severity level prediction model based on improved machine learning,” Systems, vol. 13, no. 1, p. 31, Jan. 2025. doi:10.3390/systems13010031  
<a id="ref2"></a>[3] T. K. Anderson, “Kernel density estimation and K-means clustering to profile road accident hotspots,” Accident Analysis &amp; Prevention, vol. 41, no. 3, pp. 359–364, May 2009. doi:10.1016/j.aap.2008.12.014  
<a id="ref3"></a>[4] S. Moosavi, “US accidents (2016 - 2023),” Kaggle, https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents (accessed Sep. 21, 2026).  
<a id="ref4"></a>[5] S. Moosavi, M. H. Samavatian, S. Parthasarathy, R. Teodorescu, and R. Ramnath, “Accident risk prediction based on heterogeneous sparse data,” Proceedings of the 27th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems, pp. 33–42, Nov. 2019. doi:10.1145/3347146.3359078  
<a id="ref5"></a>[6] S. Moosavi, M. H. Samavatian, S. Parthasarathy, and R. Ramnath, "A Countrywide Traffic Accident Dataset," 2019, doi: 10.48550/arXiv.1906.05409.  
<a id="ref6"></a>[7] M. Wetherington, “Georgia car accident statistics: Current Data and Safety trends,” Wetherington Law Firm, https://wfirm.com/georgia-car-accident-statistics/ (accessed Sep. 23, 2026).  
<a id="ref7"></a>[8] Y. Bellec, R. Kaman, S. Cui, A. Agrawal, and C. Chen, "The Weather Paradox: Why Precipitation Fails to Predict Traffic Accident Severity in Large-Scale US Data," 2026, doi: 10.48550/arXiv.2601.00152.
