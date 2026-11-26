# Traffic Accident Severity (CS7641 Group 15)
## Gauri Dadu, Kevin Lin, John Wong, Akul Ghulyani, Rajit Goel 

Project Proposal  
[Midterm Checkpoint](midterm_checkpoint.md)  
[Final Report](index.md)

## Introduction/Background
In Georgia alone, according to [[1]](#ref0), over 300,000 car accidents occur annually. These crashes, though abrupt, aren’t random. They depend on weather conditions, road features, and cluster in certain locations. This is why we believe accident severity and crash hotspots are worth studying. 
For determining severity level, studies like [[2]](#ref1) have found that tree-based methods like random forest generally outperform gradient-boosting methods such as XGBoost. However, recurring issues like imbalanced data (i.e., vast majority of accidents being of mild severity) have led to poorer predictions for the minority severity levels (non-severe and severe). For hotspots, studies like [[3]](#ref2) have combined K-Means and Kernel Density Estimation to map accident clusters in London to group them by several weather, time, and viewability conditions.  
The dataset we are planning to use is a car accident dataset [[4-6]](#ref3) covering 49 US states, that has 7.7 million records collected from February 2016 to March 2023. We plan to use just Georgia data, bringing it down to ~170,000 records. The features include start/end longitude and latitude, accident time, weather, temperature, visibility, and road structures (e.g., whether the accident occurred at a junction, roundabout, traffic signal, etc.) 

## Problem Definition 
Models are trained on imbalanced data due to a relative lack of severe accidents. Considering that challenge, we want to predict, in Georgia, the severity level of accidents, and geographic hotspots, given car accident conditions such as weather, time of day, and road features? 
Ethically, we are motivated to reduce the risk of driver/passenger/pedestrian injury or fatality. Bringing attention to severity level and hotspot areas can help infrastructure planners make better decisions regarding road features. There is also an economic factor. Article [[7]](#ref6) reports around $18.8 billion in annual cumulative damage due to medical costs and property damage. 

## Methods 
### Data Preprocessing Methods:	 
1. Null value filling with median: median is robust to the skew and outliers common in weather data. 
2. Irrelevant column removal: there are about 46 columns in the dataset, and features like Civil_Twilight, Description, etc. are not relevant to detecting severity. Hence, we decrease number of features to focus model. 
3. Data type correction of features: Correct types make the datetime features usable and keep encoders and models from misreading the columns. 
4. Normalization of features: Ensures that features with larger magnitudes will not dominate features with lower magnitudes. 

### Supervised Learning Methods: 
1. HistGradientBoostingClassifier 
  * Using histograms, the HistGradientBoostingClassifier can handle large datasets more efficiently than traditional gradient boosting methods which is beneficial when dealing with tens of thousands of samples. 
  * Has built-in support for missing values, which allows it to handle datasets with incomplete data without requiring imputation. 
  * Features are numeric weather values, booleans, encoded categories and time features. Boosted trees consistently do best on this kind of data. 
2. RandomForestClassifier 
  * Can handle large datasets and high-dimensional data. 
  * Combines predictions from many decision trees, reducing the risk of overfitting compared to a single decision tree. 
  * Robust to noisy data and works well with categorical data. 

### Unsupervised Learning Methods: 
1. HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise) 
  * Has relatively simple parameterization as number of clusters does not need to be specified beforehand unlike other clustering algorithms like K-Means. 
  * Allows for arbitrary shapes of clusters which are effective when working with hotspots that follow non spherical patterns, like car accidents on a certain road. 

## Results/Discussion
### Supervised Quantitative Metrics (For predicting severity level)
* Macro F1-score: weighs every severity level equally, so models can’t score well by predicting only the common Severity 2 class of accidents. 
* Balanced accuracy: average recall across classes, as plain accuracy can be misleading on imbalanced data. 
* Severity 4 recall: missing a severe crash is costly, so we will track it separately.

### Unsupervised Quantitative Metrics (For finding crash hotspots)
* Density-Based Clustering Validation: will measure how connected and well separated the hotspot DBSCAN clusters are. 

### Project Goals 
* We want to exceed the 0.13 Severity 4 recall reported in prior work [[8]](#ref7) while keeping macro F1 at or above our unweighted model's. 
* We want to compare Random Forest and HistGradientBoosting on all three supervised metrics. 
* We want to cluster Severity 4 crash locations (training data only) and test whether nearest-hotspot membership improves macro F1. 
* We want to keep the Severity 4 recall gap between urban and rural counties under 10 points and prefer the faster-training model when scores are close. 

### Expected Results 
We expect both models to struggle on the rarest severity levels, as in [[8]](#ref7). Class weighting should raise Severity 4 recall at some cost to precision. We expect severe-crash hotspots to appear along high-speed interstates and highways such as I-75, I-85, and I-285, where long delays are likely. We also expect hotspot membership to modestly improve severity prediction. 

## Gantt Chart 
[Gantt_Chart_Group15.xlsx](https://gtvault-my.sharepoint.com/:x:/g/personal/aghulyani3_gatech_edu/IQC0PLpGmYaDQ4mENIMcXAW3AZUlsO5-7gQyrJF1V3rtLT8?e=6iUURL)

## Contribution Table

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
