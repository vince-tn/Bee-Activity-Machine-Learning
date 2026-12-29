import os
from itertools import combinations
from math import comb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox, PhotoImage
import xgboost as xgb
from xgboost import XGBClassifier
import graphviz
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import PartialDependenceDisplay
from sklearn.calibration import CalibrationDisplay
from lime import lime_tabular
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


START_HOUR = 6
END_HOUR = 18
MIN_HOUR_MINUTES = 30
FULL_DAY_HOURS = 10
MIN_TRAINING_DAYS = 5
CV_FOLDS = 5
MIN_HIVES = 2
MAX_SHUFFLES = 10000
ONLINE = 'Online'
FEATURES = ['hour', 'relative_activity']
BEE_NAMES = {1: "Apis Cerana", 2: "Apis Mellifera"}
UNNAMED_HIVES = {1: "Cerana hive", 2: "Mellifera hive"}
HIVE_DAY = ['bee type', 'hive', 'day']

SUMMARY_FOLDER = None
root = None
status_var = None
models_trained = False


def load_events(csv_files):
    frames = []
    for file in csv_files:
        df = pd.read_csv(file, dtype={'hive': str})
        name = os.path.basename(file)
        if 'day' in df.columns:
            day = name + ":" + df['day'].astype(str)
        else:
            day = pd.Series(name, index=df.index)
        if 'date' in df.columns:
            day = df['date'].astype(str).where(df['date'].notna(), day)
        df['day'] = day
        if 'bee type' not in df.columns:
            df['bee type'] = 0
        unnamed = df['bee type'].map(UNNAMED_HIVES).fillna("Hive")
        df['hive'] = df['hive'].fillna(unnamed) if 'hive' in df.columns else unnamed
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def minute_counts(events):
    df = events.dropna(subset=['time', 'in or out']).copy()
    df['in or out'] = df['in or out'].astype(str).str.strip()
    df = df[df['in or out'].isin(['In', 'Out', ONLINE])]
    times = pd.to_datetime(df['time'], format="%H:%M:%S")
    df = df[(times.dt.hour >= START_HOUR) & (times.dt.hour < END_HOUR)].copy()
    if df.empty:
        raise ValueError(f"The selected files have no activity between {START_HOUR}:00 and {END_HOUR}:00.")
    species = df.groupby('hive')['bee type'].nunique()
    mixed = ", ".join(species[species > 1].index)
    if mixed:
        raise ValueError(f"Recorded as both species: {mixed}. Correct the bee type in a copy of the files, then try again.")
    times = times[df.index]
    df['minute_of_day'] = (times.dt.hour * 60 + times.dt.minute).astype(int)

    counts = (df.groupby(HIVE_DAY + ['minute_of_day', 'in or out']).size()
                .unstack('in or out', fill_value=0))
    for column in ['In', 'Out']:
        if column not in counts.columns:
            counts[column] = 0
    counts = counts[['In', 'Out']]

    df['tracked'] = df['in or out'].eq(ONLINE)
    tracked = df.groupby(HIVE_DAY)['tracked'].any()
    untracked_days = tracked[~tracked].index.get_level_values('day')
    spans = df[df['day'].isin(untracked_days)].groupby('day')['minute_of_day'].agg(['min', 'max'])
    grid = []
    for key, minutes in df.groupby(HIVE_DAY)['minute_of_day']:
        if tracked[key]:
            recorded = np.sort(minutes.unique())
        else:
            first, last = spans.loc[key[2]]
            recorded = range(first, last + 1)
        grid.extend((*key, minute) for minute in recorded)
    grid = pd.MultiIndex.from_tuples(grid, names=HIVE_DAY + ['minute_of_day'])
    counts = counts.reindex(grid, fill_value=0).reset_index()
    counts['hour'] = counts['minute_of_day'] // 60
    counts['minute'] = counts['minute_of_day'] % 60
    return counts


def summarize_minutes(counts):
    return (counts.groupby(['bee type', 'hour', 'minute'])
                  .agg(in_sum=('In', 'sum'), in_median=('In', 'median'), in_std=('In', 'std'),
                       out_sum=('Out', 'sum'), out_median=('Out', 'median'), out_std=('Out', 'std'),
                       days=('day', 'nunique'), hives=('hive', 'nunique'))
                  .reset_index())


def hourly_pattern(counts):
    df = counts.assign(total=counts['In'] + counts['Out'])
    daily_average = df.groupby(HIVE_DAY)['total'].transform('mean')
    df['relative_activity'] = df['total'] / daily_average.replace(0, np.nan)
    pattern = (df.groupby(HIVE_DAY + ['hour'])
                 .agg(relative_activity=('relative_activity', 'mean'), minutes=('total', 'size'))
                 .reset_index())
    pattern = pattern[pattern['minutes'] >= MIN_HOUR_MINUTES].dropna(subset=['relative_activity'])
    pattern['hours_recorded'] = pattern.groupby(HIVE_DAY)['hour'].transform('nunique')
    return pattern.reset_index(drop=True)


def feature_frame(pattern):
    return pattern[FEATURES].astype(float)


def build_models():
    #XGB
    xgb_model = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=10,
                              subsample=1.0, colsample_bytree=1, reg_lambda=2, reg_alpha=0.5,
                              objective='binary:logistic', eval_metric='logloss')
    #RF
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=None, max_features=None,
                                      min_samples_leaf=4, min_samples_split=2, random_state=42)
    #MLP
    mlp_model = make_pipeline(StandardScaler(),
                              MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000,
                                            random_state=42))
    return {'XGB': xgb_model, 'RF': rf_model, 'MLP': mlp_model}


def holdout_folds(pattern):
    hives = pattern.groupby('bee type')['hive'].unique()
    fewest = min(len(names) for names in hives)
    if fewest < MIN_HIVES:
        splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
        return list(splitter.split(pattern, pattern['bee type'], pattern['day'])), False

    fold_of = {(bee_type, name): position % fewest
               for bee_type, names in hives.items()
               for position, name in enumerate(sorted(names))}
    fold = np.array([fold_of[key] for key in zip(pattern['bee type'], pattern['hive'])])
    return [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(fewest)], True


def evaluate_models(pattern, folds):
    X = feature_frame(pattern)
    y = pattern['bee type'] - 1
    heldout = pattern[HIVE_DAY + ['hour', 'relative_activity']].copy()
    results = {}
    for name, model in build_models().items():
        heldout[name] = cross_val_predict(model, X, y, cv=folds, method='predict_proba')[:, 1]
        correct = (heldout[name] >= 0.5) == (y == 1)
        days = heldout.groupby(HIVE_DAY)[name].mean().reset_index()
        hives = days.groupby(['bee type', 'hive'])[name].mean().reset_index()
        scores = np.array([correct.iloc[test_idx].mean() for _, test_idx in folds])
        false_positives, true_positives, _ = roc_curve(y, heldout[name])
        results[name] = {
            'accuracy': scores.mean(),
            'accuracy_std': scores.std(),
            'f1': f1_score(y, heldout[name] >= 0.5, average='weighted'),
            'auc': auc(false_positives, true_positives),
            'days_right': int(((days[name] >= 0.5) == (days['bee type'] == 2)).sum()),
            'days_total': len(days),
            'hives_right': int(((hives[name] >= 0.5) == (hives['bee type'] == 2)).sum()),
            'hives_total': len(hives),
        }
    return heldout, results


def species_difference(pattern):
    days = pattern.pivot_table(index=HIVE_DAY, columns='hour', values='relative_activity')
    hives = days.groupby(level=['bee type', 'hive']).mean().dropna(axis=1)
    curves = hives.to_numpy()
    mellifera = np.flatnonzero(hives.index.get_level_values('bee type') == 2)
    total, chosen = len(curves), len(mellifera)

    def distance(group):
        inside = np.isin(np.arange(total), group)
        return np.linalg.norm(curves[inside].mean(axis=0) - curves[~inside].mean(axis=0))

    if comb(total, chosen) <= MAX_SHUFFLES:
        groups = combinations(range(total), chosen)
    else:
        rng = np.random.default_rng(42)
        groups = [mellifera] + [rng.permutation(total)[:chosen] for _ in range(MAX_SHUFFLES - 1)]
    distances = np.array([distance(list(group)) for group in groups])
    lowest = (2 if chosen * 2 == total else 1) / comb(total, chosen)
    return float(np.mean(distances >= distance(mellifera) - 1e-9)), lowest


def results_table(results, pattern, by_hive):
    hives = pattern.groupby('bee type')['hive'].nunique()
    table = pd.DataFrame.from_dict(results, orient='index').rename_axis('model').reset_index()
    table.insert(1, 'tested_on', 'unseen hives' if by_hive else 'unseen days of the same hives')
    table.insert(2, 'cerana_hives', hives[1])
    table.insert(3, 'mellifera_hives', hives[2])
    if by_hive:
        table['species_difference_p'] = species_difference(pattern)[0]
    else:
        table = table.drop(columns=['hives_right', 'hives_total'])
    return table


def results_message(results, pattern, by_hive):
    hives = pattern.groupby('bee type')['hive'].nunique()
    hive_days = pattern.groupby(HIVE_DAY).ngroups
    lines = [f"Trained on {hive_days} hive-days from {hives[1]} Cerana and {hives[2]} Mellifera hives.", ""]
    if by_hive:
        lines += ["Each hive was tested by models that never saw it.", "", "Hives identified correctly:"]
        lines += [f"{name}: {r['hives_right']} of {r['hives_total']}" for name, r in results.items()]
        p_value, lowest = species_difference(pattern)
        lines += ["", f"Difference between the species' daily patterns: p = {p_value:.3f}"]
        if lowest > 0.05:
            lines.append(f"With this few hives, p cannot go below {lowest:.2f}. Record at least 4 hives per species.")
        else:
            lines.append("Below 0.05 is usually taken as a real difference.")
    else:
        lines += ["Only one hive was recorded for at least one species, so these scores show how well "
                  "the hives can be told apart, not the species. "
                  f"Record at least {MIN_HIVES} hives per species to test the species.", "",
                  "Each day was tested by models that never saw it."]
    lines += ["", "Days identified correctly:"]
    lines += [f"{name}: {r['days_right']} of {r['days_total']}" for name, r in results.items()]
    lines += ["", "Hourly scores:"]
    lines += [f"{name}: Cross Validation Accuracy {r['accuracy']:.2f} (+/- {r['accuracy_std']:.2f}), "
              f"F1 {r['f1']:.2f}, AUC-ROC {r['auc']:.2f}" for name, r in results.items()]
    return "\n".join(lines)


def summarize_data():
    try:
        status_var.set("⏳ Summarizing Data ⏳")
        root.update_idletasks()

        csv_files = filedialog.askopenfilenames(filetypes=[("CSV files", "*.csv")])
        if len(csv_files) == 0:
            messagebox.showwarning("Summarizer", "No CSV file selected.")
            return

        counts = minute_counts(load_events(csv_files))
        counts.to_csv(os.path.join(SUMMARY_FOLDER, "daily_counts.csv"), index=False)
        summary = summarize_minutes(counts)

        bee1_summary = summary[summary['bee type'] == 1].drop(columns=['bee type'])
        bee2_summary = summary[summary['bee type'] == 2].drop(columns=['bee type'])

        bee1_file = os.path.join(SUMMARY_FOLDER, "cerana_summary.csv")
        bee2_file = os.path.join(SUMMARY_FOLDER, "mellifera_summary.csv")

        bee1_summary.to_csv(bee1_file, index=False)
        bee2_summary.to_csv(bee2_file, index=False)

        bee1_summary['time_float'] = bee1_summary['hour'] + bee1_summary['minute'] / 60.0
        bee2_summary['time_float'] = bee2_summary['hour'] + bee2_summary['minute'] / 60.0

        bee1_summary_sorted = bee1_summary.sort_values('time_float')
        bee2_summary_sorted = bee2_summary.sort_values('time_float')

        plt.figure(figsize=(12, 6))

        plt.plot(bee1_summary_sorted['time_float'], bee1_summary_sorted['in_sum'],
                 marker='o', color='blue', label='Cerana In Sum')
        plt.plot(bee1_summary_sorted['time_float'], bee1_summary_sorted['out_sum'],
                 marker='o', color='cyan', label='Cerana Out Sum')

        plt.plot(bee2_summary_sorted['time_float'], bee2_summary_sorted['in_sum'],
                 marker='o', color='green', label='Mellifera In Sum')
        plt.plot(bee2_summary_sorted['time_float'], bee2_summary_sorted['out_sum'],
                 marker='o', color='lime', label='Mellifera Out Sum')

        plt.xlabel("Time (Hour of the Day)")
        plt.ylabel("Total Sum of Detections")
        plt.title("Total Sum of In/Out Detections Over Time by Bee Type")
        plt.xticks(range(START_HOUR, END_HOUR + 1))
        plt.legend()
        plt.grid(True)
        plt.show()

        status_var.set("𓆤 Bee Train ML 𓆤")
        root.update_idletasks()

        messagebox.showinfo("Summarizer", f"Data summarization complete.\n\nSummary files saved at:\n{bee1_file}\n{bee2_file}")
    except Exception as e:
        messagebox.showerror("Summarizer Error", str(e))
    finally:
        status_var.set("𓆤 Bee Train ML 𓆤")

def merge_and_classify_data():
    try:
        csv_files = filedialog.askopenfilenames(filetypes=[("CSV files", "*.csv")])
        if not csv_files:
            messagebox.showwarning("Classify Data", "No CSV file selected.")
            return

        combined_df = load_events(csv_files).dropna(subset=['time', 'in or out'])

        bee1_df = combined_df[combined_df["bee type"] == 1]
        bee2_df = combined_df[combined_df["bee type"] == 2]

        bee1_file = os.path.join(SUMMARY_FOLDER, "cerana_raw.csv")
        bee2_file = os.path.join(SUMMARY_FOLDER, "mellifera_raw.csv")

        bee1_df.to_csv(bee1_file, index=False)
        bee2_df.to_csv(bee2_file, index=False)

        crossings = combined_df[combined_df['in or out'].astype(str).str.strip() != ONLINE]
        hours = pd.to_datetime(crossings['time'], format="%H:%M:%S").dt.hour
        bee1_hourly = hours[crossings["bee type"] == 1].value_counts().sort_index()
        bee2_hourly = hours[crossings["bee type"] == 2].value_counts().sort_index()

        status_var.set("⏳ Classifying Data ⏳")
        root.update_idletasks()

        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        plt.bar(bee1_hourly.index, bee1_hourly.values, color="blue")
        plt.title("Hourly Activity for Bee Type 1")
        plt.xlabel("Hour of the Day")
        plt.ylabel("Detection Count")
        plt.xticks(range(START_HOUR, END_HOUR + 1))

        plt.subplot(1, 2, 2)
        plt.bar(bee2_hourly.index, bee2_hourly.values, color="green")
        plt.title("Hourly Activity for Bee Type 2")
        plt.xlabel("Hour of the Day")
        plt.ylabel("Detection Count")
        plt.xticks(range(START_HOUR, END_HOUR + 1))

        plt.tight_layout()
        plt.show()

        messagebox.showinfo("Merge & Classify", f"Raw CSV files saved at:\n{bee1_file}\n{bee2_file}")

        status_var.set("𓆤 Bee Train ML 𓆤")
        root.update_idletasks()

    except Exception as e:
        messagebox.showerror("Merge & Classify Error", str(e))
    finally:
        status_var.set("𓆤 Bee Train ML 𓆤")

def merge_data():
    try:
        csv_files = filedialog.askopenfilenames(filetypes=[("CSV files", "*.csv")])
        if not csv_files:
            messagebox.showwarning("Merge Data", "No CSV file selected.")
            return
        status_var.set("⏳ Merging Data ⏳")
        root.update_idletasks()

        merged_df = load_events(csv_files)

        merged_filename = os.path.join(SUMMARY_FOLDER, "merged_bee_activity.csv")
        merged_df.to_csv(merged_filename, index=False)

        messagebox.showinfo("Merge Data", f"Merged data saved at:\n{merged_filename}")
        status_var.set("𓆤 Bee Train ML 𓆤")
        root.update_idletasks()
    except Exception as e:
        messagebox.showerror("Merge Data Error", str(e))
    finally:
        status_var.set("𓆤 Bee Train ML 𓆤")

def train_models():
    try:
        global X, y, heldout, xgb_model, rf_model, mlp_model, models_trained
        status_var.set("⏳ Training in Progress ⏳")
        root.update_idletasks()
        daily_counts_file = os.path.join(SUMMARY_FOLDER, "daily_counts.csv")

        if not os.path.exists(daily_counts_file):
            messagebox.showerror("Training", "daily_counts.csv not found. Please run Summarize Data on the daily CSV files first.")
            return

        counts = pd.read_csv(daily_counts_file, dtype={'day': str, 'hive': str})
        if 'hive' not in counts.columns:
            messagebox.showerror("Training", "daily_counts.csv was made by an older version. Run Summarize Data again.")
            return

        pattern = hourly_pattern(counts)
        pattern = pattern[pattern['bee type'].isin([1, 2]) & (pattern['hours_recorded'] >= FULL_DAY_HOURS)]
        pattern = pattern.reset_index(drop=True)
        days = [pattern.loc[pattern['bee type'] == bee_type, 'day'].nunique() for bee_type in (1, 2)]

        if min(days) < MIN_TRAINING_DAYS:
            messagebox.showerror("Training", f"Training needs at least {MIN_TRAINING_DAYS} days per species with "
                                 f"{FULL_DAY_HOURS} or more hours recorded.\n\n"
                                 f"Found: Cerana {days[0]}, Mellifera {days[1]}.")
            return

        folds, by_hive = holdout_folds(pattern)
        heldout, results = evaluate_models(pattern, folds)
        X = feature_frame(pattern)
        y = pattern['bee type'] - 1

        models = build_models()
        for name, model in models.items():
            model.fit(X, y)
            model.tested_on_unseen_hives = by_hive
            joblib.dump(model, os.path.join(SUMMARY_FOLDER, f"{name.lower()}_model.pkl"))
        xgb_model, rf_model, mlp_model = models['XGB'], models['RF'], models['MLP']

        results_table(results, pattern, by_hive).to_csv(os.path.join(SUMMARY_FOLDER, "training_results.csv"), index=False)
        heldout.to_csv(os.path.join(SUMMARY_FOLDER, "heldout_predictions.csv"), index=False)

        tested_on = "Unseen Hives" if by_hive else "Unseen Days"
        plt.figure(figsize=(8, 6))
        for name, label, color in [('XGB', 'XGBoost', 'blue'), ('RF', 'Random Forest', 'green'), ('MLP', 'MLP', 'red')]:
            false_positives, true_positives, _ = roc_curve(y, heldout[name])
            plt.plot(false_positives, true_positives, color=color, lw=2, label=f"{label} (AUC = {results[name]['auc']:.2f})")
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Chance')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Receiver Operating Characteristic (ROC) Curves: {tested_on}')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.show(block=False)

        models_trained = True
        status_var.set("𓆤  Bee Train ML 𓆤")
        root.update_idletasks()

        for name, label, colors in [('XGB', 'XGBoost', plt.cm.Blues), ('RF', 'Random Forest', plt.cm.Greens), ('MLP', 'MLP', plt.cm.Reds)]:
            matrix = confusion_matrix(y, heldout[name] >= 0.5, labels=[0, 1])
            display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=['Cerana', 'Mellifera'])
            display.plot(cmap=colors)
            plt.title(f"{label} Confusion Matrix: {tested_on}")
            plt.show(block=False)

        info_msg = results_message(results, pattern, by_hive) + f"\n\nModels and results saved at:\n{SUMMARY_FOLDER}"
        messagebox.showinfo("Training Results", info_msg)

    except Exception as e:
        messagebox.showerror("Training Error", str(e))
    finally:
        status_var.set("𓆤 Bee Train ML 𓆤")

def predict_with_model(model_path, model_name):
    try:
        file_path = filedialog.askopenfilename(
            title=f"Select CSV File for {model_name} Prediction",
            filetypes=[("CSV files", "*.csv")]
        )
        if not file_path:
            return

        if not os.path.exists(model_path):
            messagebox.showerror("Prediction", f"{model_name} model file not found.")
            return

        status_var.set("⏳ Predicting ⏳")
        root.update_idletasks()

        model = joblib.load(model_path)
        if list(getattr(model, 'feature_names_in_', [])) != FEATURES:
            messagebox.showerror("Prediction", f"This {model_name} model was trained by an older version. Run Train Models again.")
            return

        counts = minute_counts(load_events([file_path]))
        pattern = hourly_pattern(counts)

        results = []
        partial_day = False
        for (bee_type, hive), minutes in counts.groupby(['bee type', 'hive']):
            group = pattern[(pattern['bee type'] == bee_type) & (pattern['hive'] == hive)]
            if group.empty:
                results.append(f"{hive}: Not enough activity recorded")
                continue
            hourly = group.assign(mellifera=model.predict_proba(feature_frame(group))[:, 1])
            mellifera = float(hourly.groupby('day')['mellifera'].mean().mean())
            predicted_bee_type = BEE_NAMES[2] if mellifera >= 0.5 else BEE_NAMES[1]
            results.append(f"{hive}: {predicted_bee_type} (average probability {max(mellifera, 1 - mellifera):.0%})")
            partial_day = partial_day or group['hours_recorded'].min() < FULL_DAY_HOURS

        if partial_day:
            results.append(f"\nLess than {FULL_DAY_HOURS} hours were recorded, so this prediction is unreliable.")
        if not getattr(model, 'tested_on_unseen_hives', False):
            results.append("\nThis model was not tested on hives it never saw, so it may not work on other hives.")

        messagebox.showinfo(f"{model_name} Prediction", "Predicted Bee Type:\n" + "\n".join(results))
        status_var.set("𓆤 Bee Train ML 𓆤")
        root.update_idletasks()

    except Exception as e:
        messagebox.showerror(f"{model_name} Prediction Error", str(e))
    finally:
        status_var.set("𓆤 Bee Train ML 𓆤")

def predict_rf():
    rf_model_path = os.path.join(SUMMARY_FOLDER, "rf_model.pkl")
    predict_with_model(rf_model_path, "Random Forest")

def predict_xgb():
    xgb_model_path = os.path.join(SUMMARY_FOLDER, "xgb_model.pkl")
    predict_with_model(xgb_model_path, "XGBoost")

def predict_mlp():
    mlp_model_path = os.path.join(SUMMARY_FOLDER, "mlp_model.pkl")
    predict_with_model(mlp_model_path, "MLP")


def visualize_metrics():
    try:
        if not models_trained:
            messagebox.showwarning("Visualize Metrics", "Train the models first.")
            return

        status_var.set("⏳ Visualizing ⏳")
        root.update_idletasks()

        plt.figure(figsize=(12, 6))

        ax = plt.gca()
        CalibrationDisplay.from_predictions(y, heldout['XGB'], n_bins=10, name="XGBoost", ax=ax)
        CalibrationDisplay.from_predictions(y, heldout['RF'], n_bins=10, name="Random Forest", ax=ax)
        CalibrationDisplay.from_predictions(y, heldout['MLP'], n_bins=10, name="MLP", ax=ax)

        plt.title("Prediction Calibration (Reliability Diagram)")
        plt.grid(True)
        plt.show(block=False)

        #XGB DT
        tree_figure, tree_ax = plt.subplots()
        try:
            xgb.plot_tree(xgb_model, ax=tree_ax)
            plt.title("Extreme Gradient Boost: Decision Tree")
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            plt.show(block=False)
        except graphviz.ExecutableNotFound:
            plt.close(tree_figure)
            messagebox.showwarning("Visualize Metrics", "The decision tree chart needs Graphviz installed (graphviz.org). Showing the other charts.")

        #RF PDP
        features = list(range(len(FEATURES)))
        PartialDependenceDisplay.from_estimator(rf_model, X, features=features, feature_names=X.columns)
        plt.suptitle("Random Forest: Partial Dependence Plot")
        #Y axis = Model Prediction Probability, straight line = meh
        plt.show(block=False)

        #MLP LIME
        explainer = lime_tabular.LimeTabularExplainer(
            X.values,
            feature_names=X.columns,
            class_names=['Apis Cerana', 'Apis Mellifera'],
            mode='classification'
        )
        instance_index = min(100, len(X) - 1)
        exp = explainer.explain_instance(
            X.values[instance_index],
            lambda rows: mlp_model.predict_proba(pd.DataFrame(rows, columns=X.columns)),
            num_features=len(X.columns)
        )
        fig = exp.as_pyplot_figure()
        plt.title("MLP LIME Explanation for Instance {}".format(instance_index))
        plt.show(block=False)

        status_var.set("𓆤 Bee Train ML 𓆤")
        root.update_idletasks()

    except Exception as e:
        messagebox.showerror("Visualization Error", str(e))
    finally:
        status_var.set("𓆤 Bee Train ML 𓆤")


def main():
    global SUMMARY_FOLDER, root, status_var

    root = tk.Tk()
    root.withdraw()

    base_folder = filedialog.askdirectory(title="Select Directory for Bee Data")
    if not base_folder:
        root.destroy()
        return

    SUMMARY_FOLDER = os.path.join(base_folder, "Bee Summaries")
    os.makedirs(SUMMARY_FOLDER, exist_ok=True)

    root.deiconify()
    root.title("Bee Train ML")
    #icon = PhotoImage(file=os.path.join(BASE_FOLDER, "Assets/bee-icon.png"))
    #root.iconphoto(True, icon)

    root.geometry("300x370")
    root.resizable(False, False)


    status_var = tk.StringVar()
    status_var.set("𓆤 Bee Train ML 𓆤")

    status_label = tk.Label(root, textvariable=status_var, fg="blue", font=("Arial", 12, "bold"))
    status_label.pack(pady=10)

    btn_summarize = tk.Button(root, text="Summarize Data", width=30, command=summarize_data)
    btn_merge_classify = tk.Button(root, text="Classify Data", width=30, command=merge_and_classify_data)
    btn_merge = tk.Button(root, text="Merge Data", width=30, command=merge_data)
    btn_train = tk.Button(root, text="Train Models", width=30, command=train_models)
    btn_predict_rf = tk.Button(root, text="Predict using Random Forest", width=30, command=predict_rf)
    btn_predict_xgb = tk.Button(root, text="Predict using XGBoost", width=30, command=predict_xgb)
    btn_predict_mlp = tk.Button(root, text="Predict using MLP", width=30, command=predict_mlp)
    btn_visualize_metrics = tk.Button(root, text="Visualize Metrics", width=30, command=visualize_metrics)

    btn_summarize.pack(padx=10, pady=5)
    btn_merge_classify.pack(padx=10, pady=5)
    btn_merge.pack(padx=10, pady=5)
    btn_train.pack(padx=10, pady=5)
    btn_predict_rf.pack(padx=10, pady=5)
    btn_predict_xgb.pack(padx=10, pady=5)
    btn_predict_mlp.pack(padx=10, pady=5)
    btn_visualize_metrics.pack(padx=10, pady=5)

    footer_label = tk.Label(root, text="--- Alcantara | Arada | Ortiz | Urquiola ---", font=("Arial", 7, "bold"))
    footer_label.pack(side="bottom", pady=10)

    root.mainloop()


if __name__ == "__main__":
    main()
