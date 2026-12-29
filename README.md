# Bee-Activity-Machine-Learning
Analyzes the data of bee entry and exit using machine learning algorithms (XGBoost, Random Forest, and Multilayer Perceptron) to create a predictive system and comparison of such algorithms.

The data comes from the logger in [Bee-Monitoring-System](https://github.com/vince-tn/Bee-Monitoring-System).

https://github.com/user-attachments/assets/01e5ad45-590c-4a3b-aae5-e1e54d8cc956

> **The files in `Sample Bee Data` are simulated.** They are for trying out the program. Scores from them say nothing about real bees.

## Setup
Needs Python 3 with Tkinter.

```
pip install -r requirements.txt
python BeeDataAnalyzer.py
```

Choose a folder when asked. Results are saved there in `Bee Summaries`. The decision tree chart also needs [Graphviz](https://graphviz.org/download/) installed.

## Steps
1. **Summarize Data**: select all the daily CSV files.
2. **Train Models**: trains and scores the three models.
3. **Visualize Metrics**: shows the calibration, decision tree, partial dependence and LIME charts.
4. **Predict**: select a CSV file with at least 10 hours of one day.

**Classify Data** splits the files by species. **Merge Data** joins them into one file.

## How the models work
- They use the hour and how busy that hour was compared with the hive's own average that day. A big colony and a small one are treated the same way.
- They use hours between 6:00 and 18:00, and train on days with at least 10 recorded hours.
- Minutes when the logger was off are left out instead of being counted as no activity.

## How the models are scored
| Recorded hives | Tested on | What the scores show |
| --- | --- | --- |
| 1 of either species | Days the model never saw | Whether those hives can be told apart, not the species |
| 2 or more per species | Hives the model never saw | Whether the pattern carries over to other hives |

With 2 or more hives per species, the program also compares the average daily patterns of the two species. It reshuffles which hives belong to which species and reports how often a difference at least as large comes up (the p-value). At least 4 hives per species are needed for this to go below 0.05.

In simulations where the two species behaved the same, one hive per species still gave 92% of days correct on average, because any two hives differ. Testing on unseen hives gave 47%, close to guessing.

## Files saved
| File | Contents |
| --- | --- |
| `training_results.csv` | Scores of each model |
| `heldout_predictions.csv` | The prediction for every hour, made by a model that never saw that hive or day |
| `daily_counts.csv` | Entries and exits per minute, hive and day |
| `cerana_summary.csv`, `mellifera_summary.csv` | Totals per minute of the day |

`(Sample) Bee Summaries` was made by the first version of the program. Its two summary files are the data behind the confusion matrices in the thesis, so keep them. Its model files no longer work. Run Train Models to make new ones.

## CSV format
| Column | Example |
| --- | --- |
| time | 08:15:02 |
| bee type | 1 for Apis Cerana, 2 for Apis Mellifera |
| in or out | In, Out, or Online (the logger was running) |
| sensor | 3 |
| date | 2027-04-01 |
| hive | C1 |

Files with only the first three columns still work. Each file is then treated as one day, with one hive per species.

## Tests
```
python tests/test_analyzer.py
```
