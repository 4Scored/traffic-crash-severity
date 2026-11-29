# Traffic Accident Severity
## Directory and File Structure

- `/data_preprocessing.ipynb`: Cleans and filters US data to Georgia, then outputs GA_Accidents.csv.
- `/GA_Accidents.csv`: Cleaned Georgia accident data used by both models.
- `/GA_county_urban.csv`: Urban/rural flag for each Georgia county.
- `/random_forest.ipynb`: Weighted Random Forest severity classifier.
- `/hist_gradient.ipynb`: HistGradientBoosting severity classifier.
- `/hdbscan.ipynb`: HDBSCAN hotspot identifier.
- `/list_counties.py`: Lists counties.
- `/make_county_urban.py`: Builds Urban/Rural label for crashes.
- `/docs/`: Source files for the GitHub Pages website.
- `/docs/README.md`: Explains repository directories and files.
- `/docs/index.md`: Final Report.
- `/docs/midterm_checkpoint.md`: Midterm Checkpoint.
- `/docs/project_proposal.md`: Project proposal.
- `/docs/assets/img/`: Figures used in the reports.
- `/docs/assets/img/gantt_chart.png`: Project timeline and task assignments.
- `/docs/assets/img/severity_by_year.png`: Severity share by year.
- `/docs/assets/img/rf_results.png`: Random Forest precision, recall and urban/rural results.
- `/docs/assets/img/hg_results.png`: HistGradient macro-f1, balanced accuracy, and severity 4 recall.
- `/docs/assets/img/hdbscan_hotspots.png`: Hotspot visualization of Georgia and Atlanta for HDBSCAN results.
- `/docs/assets/img/hdbscan_results.png`: Random Forest and HistGradient metrics with and without hotspots.
