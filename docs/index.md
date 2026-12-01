# Traffic Accident Severity (CS7641 Group 15) - Final Report
## Gauri Dadu, Kevin Lin, John Wong, Akul Ghulyani, Rajit Goel 
(Changes since the midterm checkpoint are listed at the end of the Implementations section)

[Project Proposal](project_proposal.md)  
[Midterm Checkpoint](midterm_checkpoint.md)  
Final Report  

## Introduction/Background
In Georgia alone, according to [[1]](#ref0), over 300,000 car accidents occur annually. These crashes, though abrupt, aren’t random. They depend on weather conditions, road features, and cluster in certain locations. This is why we believe accident severity and crash hotspots are worth studying. 
For determining severity level, studies like [[2]](#ref1) have found that tree-based methods like random forest generally outperform gradient-boosting methods such as XGBoost. However, recurring issues like imbalanced data (i.e., vast majority of accidents being of mild severity) have led to poorer predictions for the minority severity levels (non-severe and severe). For hotspots, studies like [[3]](#ref2) have combined K-Means and Kernel Density Estimation to map accident clusters in London to group them by several weather, time, and viewability conditions.  
The dataset we are planning to use is a car accident dataset [[4-6]](#ref3) covering 49 US states, that has 7.7 million records collected from February 2016 to March 2023. We plan to use just Georgia data, bringing it down to ~170,000 records. The features include start/end longitude and latitude, accident time, weather, temperature, visibility, and road structures (e.g., whether the accident occurred at a junction, roundabout, traffic signal, etc.) 

## Problem Definition 
Models are trained on imbalanced data due to a relative lack of severe accidents. Considering that challenge, we want to predict, in Georgia, the severity level of accidents, and geographic hotspots, given car accident conditions such as weather, time of day, and road features. 
Ethically, we are motivated to reduce the risk of driver/passenger/pedestrian injury or fatality. Bringing attention to severity level and hotspot areas can help infrastructure planners make better decisions regarding road features. There is also an economic factor. Article [[7]](#ref6) reports around $18.8 billion in annual cumulative damage due to medical costs and property damage. 

## Implementations 
### Data Preprocessing Methods: 

General preprocessing:
- Code: data_preprocessing.ipynb  
- Output: GA_Accidents.csv  

1. Filter for Georgia: 7.7 million US rows down to 169,234 Georgia crashes.
2. Irrelevant column removal: we removed 23 columns. These are IDs and free text (ID, Source, Description), facts known only after the crash is cleared (End_Time, End_Lat, End_Lng, Distance(mi)), place names that latitude and longitude already cover (Street, City, Zipcode, Airport_Code), and columns that are the same for every Georgia row or repeat other columns (State, Country, Timezone, Bump, Roundabout, Turning_Loop, Weather_Timestamp, Wind_Chill(F), the three twilight columns, Wind_Direction). We kept County for the urban/rural flag.
3. Data type correction of features: Start_Time is split into Hour, Day_of_Week, Month and Year. Sunrise_Sunset becomes a true/false Is_Night column, with missing values set to the most common value.
4. Duplicate removal: 169,234 rows down to 161,510.
5. Null value filling with median: for temperature, humidity, pressure, visibility, wind speed and precipitation. The median is robust to the skew and outliers common in weather data.
6. Weather grouping and encoding: Weather_Condition has many raw labels, such as "Light Rain" and "Heavy T-Storm". We group them into Clear, Cloudy, Fog, Rain, Heavy Rain, Snow/Ice, Thunderstorm and Unknown, then one-hot encode them.

Additional preprocessing in hist_gradient.ipynb and random_forest.ipynb on top of the GA_Accidents.csv data: 
1. Drop 2023: the data stops in March 2023, and the 2023 rows have no Severity 3 crashes.
2. Merge Severity 1 into Severity 2: In the dataset, severity is a number from 1 to 4 that shows how much a crash affected traffic (1 means a short delay and 4 means a long delay [[4]](#ref3)). Severity 1 has only 972 rows (0.6%), almost all from 2020 and 2022, which is too few to learn from. The model predicts 3 classes: Severity 2 (merged Severity 1 and 2), Severity 3 and Severity 4.
3. Drop Year as a feature: the severity mix shifts a lot by year (Figure 1), so Year mostly tells the model how the dataset labeled that year.
4. Urban/rural flag: a crash is urban if its County is one of 15 large metro counties (the Atlanta core counties plus Chatham, Richmond, Bibb and Muscogee). GA_county_urban.csv lists which counties are urban. We use the flag only for weighting and the urban/rural goal. Neither the flag nor County is a model input.
5. Stratified 80/20 train/test split (and seed/random state = 42): each class keeps the same share in both sets. The test set has 30,828 crashes.

### Supervised Learning Methods: 
1. HistGradientBoostingClassifier 
  * Using histograms, the HistGradientBoostingClassifier can handle large datasets more efficiently than traditional gradient boosting methods which is beneficial when dealing with tens of thousands of samples. 
  * Has built-in support for missing values, which allows it to handle datasets with incomplete data without requiring imputation. 
  * Features are numeric weather values, booleans, encoded categories and time features. Boosted trees consistently do best on this kind of data. 

Our Histogram-based Gradient Boosting implementation (hist_gradient.ipynb) handles class imbalance with class_weight="balanced" which weighs each severity level inversely to its frequency. Each crash's county was labeled as urban or rural, which was only used for evaluation and not counted as a feature. The HistGradient model was also tested against an unweighted (no relevant parameter) version of HistGradient on the same data, whose results can be seen in the Results section. For the model itself, learning rates between 0.05 and 0.2 were tested, and 0.1 provided the best results. Settings: class_weight="balanced", max_iter = 300, learning_rate=0.1, early_stopping =True. The notebook labels the classes 1 (Severity 1+2), 2 (Severity 3), and 3 (Severity 4).

2. RandomForestClassifier 
  * Can handle large datasets and high-dimensional data. 
  * Combines predictions from many decision trees, reducing the risk of overfitting compared to a single decision tree. 
  * Robust to noisy data and works well with categorical data. 
  * Supports class and sample weights, which we need for our imbalanced classes.  

Our Random Forest implementation (random_forest.ipynb) gives each urban/rural and severity group the same total weight through sample_weight. Severity 4 is about 20% of rural crashes but only 5% of urban ones, so plain class weights would mostly learn rural severe crashes. Settings: 100 trees, max_depth=20, min_samples_leaf=5, max_features=0.5, picked with 5-fold cross-validation (Figure 4). The notebook labels the classes 1 (Severity 1+2), 2 (Severity 3) and 3 (Severity 4).

### Unsupervised Learning Methods: 
1. HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise)
  * Has relatively simple parameterization as number of clusters does not need to be specified beforehand unlike other clustering algorithms like K-Means. 
  * Allows for arbitrary shapes of clusters which are effective when working with hotspots that follow non spherical patterns, like car accidents on a certain road. 

Our HDBSCAN implementation clusters the locations of the 9,310 Severity 4 crashes in the training set, using the same preprocessing and stratified 80/20 split as the supervised models. Latitude and longitude are converted to kilometres before clustering. We compared 30 parameter settings using Density-Based Clustering Validation (DBCV) and required at least 10 crashes per hotspot, since DBCV kept rising as clusters became very small. Settings: min_cluster_size=10, min_samples=10, cluster_selection_method="eom".   

To test nearest-hotspot membership, we gave each crash its distance to the nearest hotspot, whether it is within 250 m of it, and the size of that hotspot if so. To prevent label leakage, training crashes use hotspots built from the other folds of a 10-fold split, and test crashes use hotspots built from the training data. The Random Forest and HistGradientBoosting models were trained with and without these features. 

### Changes from the Midterm Checkpoint:

| Change | Reason |
| :--- | :--- |
| Implemented for Random Forest and HistGradient | For Urban/Rural comparison |
| Implemented HDBSCAN | In our project goals |
| Added Comparison section for the Algorithms | Highlighting the model differences |

## Results/Discussion
### Supervised Quantitative Metrics Used
* Macro F1-score: weighs every severity level equally, so models can’t score well by predicting only the common severity 1+2 class. 
* Balanced accuracy: average recall across classes, as plain accuracy can be misleading on imbalanced data. 
* Severity 4 recall: missing a severe crash is costly, so we will track it separately.
* Urban/rural gap: the difference in Severity 4 recall between urban and rural counties.

### Unsupervised Quantitative Metrics Used 
* Density-Based Clustering Validation: will measure how connected and well separated the HDBSCAN hotspot clusters are. 

### Severity Labels by Year (for the original, non-preprocessed data):
![Severity mix by year](assets/img/severity_by_year.png)

**Figure 1**: Share of each severity level by year. Severity 3 falls from 55% of crashes in 2016 to 34% in 2021, then to 13% in 2022 and 0% in 2023.

Real crash patterns are unlikely to change this fast, so the shift most likely comes from how the dataset was collected or labeled over time. That is why we dropped 2023 and left Year out of the features.

### Histogram-based Gradient Boosting Results:
Test set of 30,828 crashes from 2016-2022, with 3 classes and no Year feature:

| Metric | Score |
| :--- | :---: |
| Macro F1 | 0.595 |
| Balanced accuracy | 0.663 |
| Severity 4 recall | 0.631 |
| Severity 4 recall, urban / rural | 0.386 / 0.864 |
| Urban/rural gap | 47.8 points |
  
![HistGradientBoosting results](assets/img/hg_results.png)  
  **Figure 2**: Macro-f1, balanced accuracy, and severity 4 recall for the weighted and unweighted HistGradient models. The weighted model shows a very marginal improvement in Macro-f1, and noticeable improvements in balanced accuracy and severity 4 recall.

* Severity 2 and Severity 3: recall is 0.61 and 0.75, and precision is 0.82 and 0.72 respectively.
* Severity 4 still seems hard to predict. With class weighting, recall climbs from 0.15 in the unweighted model to 0.63, which is comfortably above the 0.13 mentioned in [[8]](#ref7). In terms of precision, however, it is just 0.25, meaning that there is a relatively large share of Severity 4 predictions being false alarms. Since only 7.6% of test crashes are severity 4, there are likely other relevant factors that are unfortunately not recorded.
* Compared with the unweighted baseline model, the weighted model improves the macro-f1 from 0.592 to 0.595, and the balanced accuracy from 0.58 to 0.66, so there is a relatively good gain in overall performance.
* Performance differs a lot relative to the area. Around ~86% of rural severity 4 crashes are caught, but only ~39% of urban ones are. The resulting 47.8 point gap is much larger than our target of 10 points. Since severe crashes are more common in rural counties (around 19.8% rural vs 4.6% urban), and since the model balances by severity and has knowledge of crash location, it leans towards predicting Severity 4 in rural areas.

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
**Figure 3**: precision and recall for each class (left) and Severity 4 recall for all, urban and rural crashes (right).

* Severity 2 and Severity 3: recall is 0.66 and 0.73, precision is 0.77 and 0.68 respectively.
* Severity 4 is the hardest class. The weights push its recall to 0.45, well above the 0.13 in [[8]](#ref7), but precision is only 0.28: most crashes the model calls Severity 4 are not. This is the trade-off we expected from weighting. Severity 4 is 7.6% of the test set, and it measures traffic delay, which likely depends on things the dataset lacks, like lane count, crash type and clearing time.
* Urban/rural: the model finds 41% of urban and 48% of rural Severity 4 crashes. The 7.1-point gap is under our 10-point goal, even though Severity 4 is four times rarer in urban counties.
* These scores come from a random split. Because the labels shift by year (Figure 1), the model would likely score lower on a later year.

![Random Forest hyperparameter tuning](assets/img/hyperparam_tuning.png)
**Figure 4**: 5-fold cross-validation macro F1 and Severity 4 recall for each Random Forest setting. The dashed line marks the value we chose. The urban/rural gap stays under 10 points at every value except max_depth=5.

### HDBSCAN Results:
Clusters of the 9,310 training-set Severity 4 crashes: 

| Metric | Score |
| :--- | :---: |
| DBCV (Density-Based Clustering Validation) | 0.405 |
| Hotspots | 292 |
| Severity 4 crashes inside a hotspot | 0.672 (67.2%) |

![HDBSCAN Results](assets/img/hdbscan_hotspots.png)
**Figure 5**: Training-set Severity 4 crashes in Georgia (left) and metro Atlanta (right). Blue points belong to a hotspot and grey points are noise. 

Test set of 30,828 crashes from 2016-2022: 

| Metric | RF | RF + hotspot | HGB | HGB + hotspot |
| :--- | :---: | :---: | :---: | :---: |
| Macro F1 | 0.585 | 0.604 | 0.595 | 0.609 |
| Severity 4 recall | 0.447 | 0.395 | 0.631 | 0.592 |
| Severity 4 precision | 0.279 | 0.305 | 0.249 | 0.261 |
| Urban/Rural gap (points) | 7.1 | 5.5 | 47.8 | 42.1 |

![HDBSCAN Results](assets/img/hdbscan_results.png)
**Figure 6**: Macro F1, Severity 4 recall and Severity 4 precision with and without hotspot features, for Random Forest (left) and HistGradientBoosting (right). 

* Many hotspots follow long, narrow lines, which is consistent with our expectation of hotspots along interstates and highways.  
* A DBCV of 0.405 (range -1 to 1) indicates moderately well-defined clusters. 
* Hotspot features improve macro F1 from 0.585 to 0.604 for Random Forest (RF) and from 0.595 to 0.609 for HistGradientBoosting (HGB). 
* Severity 4 recall falls while precision rises slightly. Severity 4 F1 is essentially unchanged, so the macro F1 gain comes from Severity 2 and 3. 
* The urban/rural Severity 4 recall gap narrows from 7.1 to 5.5 points for RF, staying within our 10-point goal, and from 47.8 to 42.1 for HGB, which remains well above it.  

### Comparison of Algorithms:
We compare the two supervised models, Random Forest (RF) and Histogram-based Gradient Boosting (HistGradient), under three weighting schemes: no weights, class weights, and group weights. To keep the comparison fair, every model is trained on the same preprocessed data (154,139 crashes from 2016 to 2022), uses the same 29 features, and is evaluated on the same stratified 80/20 split (random_state=42), which leaves 30,828 crashes in the test set. HDBSCAN is left out of this comparison because it is unsupervised and answers a different question (where crashes cluster, not how severe they are). 

**Metrics:** Because only 7.6% of test crashes are Severity 4, accuracy is not informative: predicting the majority class for every crash already gives about 53% accuracy while missing every severe crash. We therefore report macro F1, which weighs all three classes equally, together with Severity 4 recall and precision. To measure whether the models work equally well across Georgia, we also report the urban/rural gap, defined as the absolute difference between Severity 4 recall on crashes in urban counties and on crashes in rural counties. The urban/rural label is never given to the models as a feature; it is used only to build the group weights and to split the evaluation. 

The test-set results for both models and weighting schemes are as follows:  

| Model | Macro F1 | Severity 4 recall | Severity 4 precision | Urban/rural gap |
| :--- | :--- | :--- | :--- | :--- |
Random baseline (class frequencies) | 0.33 | 0.07 | 0.08 | – |
RF, class weights | 0.603 | 0.553 | 0.30 | 42.0 pts |
RF, group weights | 0.585 | 0.447 | 0.28 | 7.1 pts |
HistGB, class weights | 0.595 | 0.631 | 0.25 | 47.8 pts |
HistGB, group weights | 0.575 | 0.514 | 0.23 | 2.7 pts |

**Overall accuracy:** Both models are far above the random baseline, which reaches a macro F1 of 0.33 and catches only 7% of Severity 4 crashes. Between the two models, the differences in macro F1 are small: every weighted model falls between 0.575 and 0.603. In other words, on this data neither algorithm is clearly more accurate than the other, and the choice of weighting scheme has a larger effect on behavior than the choice of algorithm. 

**Detecting severe crashes:** Without any weighting, both models almost ignore Severity 4, with recall of 0.14 for RF and 0.15 for HistGradient, since the rare class contributes little to the training loss. Class weights raise Severity 4 recall sharply, to 0.553 for RF and 0.631 for HistGradient, but at the cost of precision: only 25 to 30% of Severity 4 predictions are correct. HistGradient consistently finds more severe crashes than RF under the same weights, while RF is slightly more precise and has a slightly higher macro F1. 

**Fairness across urban and rural areas:** The largest difference between the configurations is in the urban/rural gap. With class weights, both models show a gap of more than 40 points; for RF, Severity 4 recall is 0.76 in rural counties but only 0.34 in urban ones. We believe this comes from an imbalance that class weights ignore. Severity 4 makes up 19.5% of rural training crashes but only 4.7% of urban ones. Class weights multiply every Severity 4 crash by the same factor (about 4.4), so after weighting, Severity 4 makes up 60.4% of the training weight in rural counties and only 23.2% in urban counties. The model can tell rural crashes through latitude and longitude, its two most important features, so it learns that crashes in rural locations tend to be severe and miss most urban ones. Group weights instead balance each (area, severity) group, which makes Severity 4 exactly 33.3% of the training weight in both areas. This reduces the gap to 7.1 points for RF and 2.7 points for HistGradient, while lowering overall Severity 4 recall by roughly 10 points and macro F1 by about 0.015 to 0.02. 

**Trade-offs and model choices:** Against our three goals (Severity 4 recall above 0.13, macro F1 at or above the unweighted model, and an urban/rural gap under 10 points), both models pass only when group weights are used. The two group-weighted models differ mainly in where they sit on the recall/precision trade-off: HistGradient catches more severe crashes (recall 0.514 vs. 0.447) and has a smaller gap, while RF has a slightly higher macro F1 and precision. We keep RF with group weights as our final model because it balances all three goals with the highest macro F1, but HistGradient with group weights is a reasonable alternative when missing a severe crash is considered more costly than a false alarm. 

**Limitations:** Both models use a random split, so they are evaluated on crashes from the same years they were trained on. A time-based split was not possible, since the last months of 2022 contain almost no Severity 3 labels. Part of the labelling shift between data providers may therefore remain in both models and inflate their scores. In addition, the urban/rural label is based on a hand-picked list of 15 metro counties rather than an official definition, and the gap is measured only for Severity 4, so we do not know whether similar gaps exist for the other classes. 

### Project Goals 

| Goal | Status |
| :--- | :--- |
| Exceed the 0.13 Severity 4 recall reported in prior work [[8]](#ref7) | Met (Random Forest: 0.447, HistGradient: 0.514) |
| Keep macro F1 at or above our unweighted model's | Met (HistGradient - weighted: 0.595, unweighted: 0.592) |
| Compare Random Forest and HistGradientBoosting on all three supervised quantitative metrics | Met (Random Forest w/ group weights and HistGradient w/ group weights pass) |
| Keep the Severity 4 recall gap between urban and rural counties under 10 points | Met (Random Forest: 7.1 points, HistGradient: 2.7 points) |
| Test whether nearest-hotspot membership improves macro F1 | Met (Yes, refer to HDBSCAN Results) |

### Expected Results 
Our expectations were largely met. Both models (Random Forest and HistGradient) scored a much lower F1 on Severity 4 than on Severities 2 and 3. Class weighting raised Severity 4 recall from 0.14 to 0.553 for Random Forest and 0.15 to 0.631 for HistGradient, but precision stayed low (0.30 for Random Forest, and 0.25 for HistGradient). Hotspots followed I-285, I-75, and I-85 very clearly for Atlanta (refer to Figure 5). Hotspot features modestly raised the macro F1 scores for both Random Forest and HistGradient models, though not Severity 4 performance.

### Next Steps
If we were to continue this project moving forward, we would probably focus on:  
1. Adding road-level features: Severity measures delay in traffic, so features like road type (interstate or local), lane count, speed limit, and traffic volume could help Severity 4. This type of data could be merged from outside sources.
2. Adding timing and event features: Events like rush hour or major holidays affect how long crashes delay traffic when compared to normal circumstances.
3. Clustering all crashes: Clustering all crashes, then working out the share of them that are Severity 4 allows us to separate locations that are severe from locations that are just busy.

## Gantt Chart 
![Gantt chart](assets/img/gantt_chart.png)

[Gantt_Chart_Group15_Final.xlsx](https://gtvault-my.sharepoint.com/:x:/g/personal/rgoel80_gatech_edu/IQBud4P1ZdnnSKhL9GN7NZ8IAffBqrKSH9pd-JKN4fQIjvA?e=fbD2T8)

## Final Report Contribution Table

| Name | Contributions |
| :--- | :--- |
| Gauri Dadu | Data Preprocessing (Urban/Rural), Random Forest implementation, HDBSCAN implementation, Final Report write-up (HDBSCAN, Next Steps) |
| Kevin Lin | Data Preprocessing (General), Random Forest implementation, HDBSCAN implementation, Midterm Report write-up (Random Forest), Final Report write-up (Algorithm Comparison, Expected Results) |
| John Wong | Data Preprocessing (General), HistGradient implementation, HDBSCAN implementation, Midterm Report write-up (HistGradient), Final Report write-up (HDBSCAN, Next Steps), GitHub Pages Formatting |
| Akul Ghulyani | Data Preprocessing (General), HistGradient implementation, HDBSCAN implementation, Final Report write-up (HDBSCAN, Algorithm Comparison, Graphs) |
| Rajit Goel | Random Forest implementation, HDBSCAN implementation, Midterm Report Write-up (Changes from the proposal, General Results, Next Steps, Graphs), Final Report write-up (HDBSCAN, Algorithm Comparison, Expected Results), Gantt Chart |

## References
<a id="ref0"></a>[1] “Georgia car accident statistics,” Burrow & Associates, https://legalatlanta.com/personal-injury-resources/accident-statistics (accessed Sep. 23, 2026).   
<a id="ref1"></a>[2] J. Tang, Y. Huang, D. Liu, L. Xiong, and R. Bu, “Research on traffic accident severity level prediction model based on improved machine learning,” Systems, vol. 13, no. 1, p. 31, Jan. 2025. doi:10.3390/systems13010031  
<a id="ref2"></a>[3] T. K. Anderson, “Kernel density estimation and K-means clustering to profile road accident hotspots,” Accident Analysis &amp; Prevention, vol. 41, no. 3, pp. 359–364, May 2009. doi:10.1016/j.aap.2008.12.014  
<a id="ref3"></a>[4] S. Moosavi, “US accidents (2016 - 2023),” Kaggle, https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents (accessed Sep. 21, 2026).  
<a id="ref4"></a>[5] S. Moosavi, M. H. Samavatian, S. Parthasarathy, R. Teodorescu, and R. Ramnath, “Accident risk prediction based on heterogeneous sparse data,” Proceedings of the 27th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems, pp. 33–42, Nov. 2019. doi:10.1145/3347146.3359078  
<a id="ref5"></a>[6] S. Moosavi, M. H. Samavatian, S. Parthasarathy, and R. Ramnath, "A Countrywide Traffic Accident Dataset," 2019, doi: 10.48550/arXiv.1906.05409.  
<a id="ref6"></a>[7] M. Wetherington, “Georgia car accident statistics: Current Data and Safety trends,” Wetherington Law Firm, https://wfirm.com/georgia-car-accident-statistics/ (accessed Sep. 23, 2026).  
<a id="ref7"></a>[8] Y. Bellec, R. Kaman, S. Cui, A. Agrawal, and C. Chen, "The Weather Paradox: Why Precipitation Fails to Predict Traffic Accident Severity in Large-Scale US Data," 2026, doi: 10.48550/arXiv.2601.00152.
