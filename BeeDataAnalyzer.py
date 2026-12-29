import os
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
from sklearn.metrics import accuracy_score, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import PartialDependenceDisplay
from sklearn.calibration import CalibrationDisplay
from lime import lime_tabular
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


START_HOUR = 6
END_HOUR = 18
MIN_HOUR_MINUTES = 30
FULL_DAY_HOURS = 10
MIN_TRAINING_DAYS = 5
CV_FOLDS = 5
FEATURES = ['hour', 'relative_activity']
BEE_NAMES = {1: "Apis Cerana", 2: "Apis Mellifera"}

SUMMARY_FOLDER = None
root = None
status_var = None
models_trained = False


def load_events(csv_files):
    frames = []
    for file in csv_files:
        df = pd.read_csv(file)
        name = os.path.basename(file)
        if 'date' in df.columns:
            df['day'] = df['date'].astype(str)
        elif 'day' in df.columns:
            df['day'] = name + ":" + df['day'].astype(str)
        else:
            df['day'] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def minute_counts(events):
    df = events.dropna(subset=['time', 'in or out']).copy()
    if 'bee type' not in df.columns:
        df['bee type'] = 0
    df['in or out'] = df['in or out'].astype(str).str.strip()
    times = pd.to_datetime(df['time'], format="%H:%M:%S")
    df = df[(times.dt.hour >= START_HOUR) & (times.dt.hour < END_HOUR)].copy()
    times = times[df.index]
    df['minute_of_day'] = (times.dt.hour * 60 + times.dt.minute).astype(int)

    counts = (df.groupby(['bee type', 'day', 'minute_of_day', 'in or out']).size()
                .unstack('in or out', fill_value=0))
    for column in ['In', 'Out']:
        if column not in counts.columns:
            counts[column] = 0
    counts = counts[['In', 'Out']]

    spans = df.groupby('day')['minute_of_day'].agg(['min', 'max'])
    grid = [(bee_type, day, minute)
            for bee_type in sorted(df['bee type'].unique())
            for day, (first, last) in spans.iterrows()
            for minute in range(first, last + 1)]
    grid = pd.MultiIndex.from_tuples(grid, names=['bee type', 'day', 'minute_of_day'])
    counts = counts.reindex(grid, fill_value=0).reset_index()
    counts['hour'] = counts['minute_of_day'] // 60
    counts['minute'] = counts['minute_of_day'] % 60
    return counts


def summarize_minutes(counts):
    return (counts.groupby(['bee type', 'hour', 'minute'])
                  .agg(in_sum=('In', 'sum'), in_median=('In', 'median'), in_std=('In', 'std'),
                       out_sum=('Out', 'sum'), out_median=('Out', 'median'), out_std=('Out', 'std'),
                       days=('day', 'nunique'))
                  .reset_index())


def hourly_pattern(counts):
    df = counts.assign(total=counts['In'] + counts['Out'])
    daily_average = df.groupby(['bee type', 'day'])['total'].transform('mean')
    df['relative_activity'] = df['total'] / daily_average.replace(0, np.nan)
    pattern = (df.groupby(['bee type', 'day', 'hour'])
                 .agg(relative_activity=('relative_activity', 'mean'), minutes=('total', 'size'))
                 .reset_index())
    pattern = pattern[pattern['minutes'] >= MIN_HOUR_MINUTES].dropna(subset=['relative_activity'])
    pattern['hours_recorded'] = pattern.groupby(['bee type', 'day'])['hour'].transform('nunique')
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


def cross_validate_days(X, y, hive_days, folds):
    results = {}
    for name, model in build_models().items():
        probabilities = cross_val_predict(model, X, y, cv=folds, method='predict_proba')[:, 1]
        correct = (probabilities >= 0.5) == (y == 1)
        daily = pd.DataFrame({'hive_day': hive_days, 'probability': probabilities, 'truth': y}).groupby('hive_day').mean()
        results[name] = {
            'scores': np.array([correct.iloc[test_idx].mean() for _, test_idx in folds]),
            'day_accuracy': float(((daily['probability'] >= 0.5) == (daily['truth'] == 1)).mean()),
            'hive_days': len(daily),
        }
    return results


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

        bee1_hourly = pd.to_datetime(bee1_df['time'], format="%H:%M:%S").dt.hour.value_counts().sort_index()
        bee2_hourly = pd.to_datetime(bee2_df['time'], format="%H:%M:%S").dt.hour.value_counts().sort_index()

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
        global y_test, xgb_preds, rf_preds, mlp_preds, xgb_model, rf_model, mlp_model, X_train, X_test, models_trained
        status_var.set("⏳ Training in Progress ⏳")
        root.update_idletasks()
        daily_counts_file = os.path.join(SUMMARY_FOLDER, "daily_counts.csv")

        if not os.path.exists(daily_counts_file):
            messagebox.showerror("Training", "daily_counts.csv not found. Please run Summarize Data on the daily CSV files first.")
            return

        pattern = hourly_pattern(pd.read_csv(daily_counts_file, dtype={'day': str}))
        pattern = pattern[pattern['bee type'].isin([1, 2])]
        all_days = pattern['day'].nunique()
        pattern = pattern[pattern['hours_recorded'] >= FULL_DAY_HOURS].reset_index(drop=True)
        used_days = pattern['day'].nunique()
        days_per_hive = [pattern.loc[pattern['bee type'] == bee_type, 'day'].nunique() for bee_type in (1, 2)]

        if min(days_per_hive) < MIN_TRAINING_DAYS:
            messagebox.showerror("Training", f"Training needs at least {MIN_TRAINING_DAYS} days per hive with "
                                 f"{FULL_DAY_HOURS} or more hours recorded.\n\n"
                                 f"Found: Cerana {days_per_hive[0]}, Mellifera {days_per_hive[1]}.")
            return

        X = feature_frame(pattern)
        y = pattern['bee type'] - 1
        hive_days = pattern['bee type'].astype(str) + ":" + pattern['day']

        splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
        folds = list(splitter.split(X, y, pattern['day']))
        train_idx, test_idx = folds[0]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        models = build_models()
        xgb_model, rf_model, mlp_model = models['XGB'], models['RF'], models['MLP']
        xgb_model.fit(X_train, y_train)
        rf_model.fit(X_train, y_train)
        mlp_model.fit(X_train, y_train)

        xgb_preds = xgb_model.predict(X_test)
        rf_preds = rf_model.predict(X_test)
        mlp_preds = mlp_model.predict(X_test)

        acc_xgb = accuracy_score(y_test, xgb_preds)
        acc_rf = accuracy_score(y_test, rf_preds)
        acc_mlp = accuracy_score(y_test, mlp_preds)

        xgb_model_path = os.path.join(SUMMARY_FOLDER, "xgb_model.pkl")
        rf_model_path = os.path.join(SUMMARY_FOLDER, "rf_model.pkl")
        mlp_model_path = os.path.join(SUMMARY_FOLDER, "mlp_model.pkl")
        joblib.dump(xgb_model, xgb_model_path)
        joblib.dump(rf_model, rf_model_path)
        joblib.dump(mlp_model, mlp_model_path)

        cv_results = cross_validate_days(X, y, hive_days, folds)

        xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
        rf_probs = rf_model.predict_proba(X_test)[:, 1]
        mlp_probs = mlp_model.predict_proba(X_test)[:, 1]

        fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_probs)
        roc_auc_xgb = auc(fpr_xgb, tpr_xgb)

        fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
        roc_auc_rf = auc(fpr_rf, tpr_rf)

        fpr_mlp, tpr_mlp, _ = roc_curve(y_test, mlp_probs)
        roc_auc_mlp = auc(fpr_mlp, tpr_mlp)

        #F1 scores
        xgb_report = classification_report(y_test, xgb_preds, output_dict=True)
        rf_report = classification_report(y_test, rf_preds, output_dict=True)
        mlp_report = classification_report(y_test, mlp_preds, output_dict=True)

        f1_xgb = xgb_report['weighted avg']['f1-score']
        f1_rf = rf_report['weighted avg']['f1-score']
        f1_mlp = mlp_report['weighted avg']['f1-score']

        plt.figure(figsize=(8, 6))
        plt.plot(fpr_xgb, tpr_xgb, color='blue', lw=2, label=f'XGBoost (AUC = {roc_auc_xgb:.2f})')
        plt.plot(fpr_rf, tpr_rf, color='green', lw=2, label=f'Random Forest (AUC = {roc_auc_rf:.2f})')
        plt.plot(fpr_mlp, tpr_mlp, color='red', lw=2, label=f'MLP (AUC = {roc_auc_mlp:.2f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Chance')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curves')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.show(block=False)

        models_trained = True
        status_var.set("𓆤  Bee Train ML 𓆤")
        root.update_idletasks()

        cv_msg = ""
        day_msg = ""
        for name, result in cv_results.items():
            cv_msg += f"{name}: {result['scores'].mean():.2f} (+/- {result['scores'].std():.2f})\n"
            day_msg += f"{name}: {result['day_accuracy']:.2f}\n"

        info_msg = (f"Trained on hourly patterns from {used_days} of {all_days} days.\n\n"
                f"Test Set Accuracy:\nXGB: {acc_xgb:.2f}\nRF: {acc_rf:.2f}\nMLP: {acc_mlp:.2f}\n\n"
                f"F1 Scores:\nXGB: {f1_xgb:.2f}\nRF: {f1_rf:.2f}\nMLP: {f1_mlp:.2f}\n\n"
                f"Cross Validation Accuracy:\n{cv_msg}\n"
                f"Whole-Day Accuracy ({cv_results['XGB']['hive_days']} held-out hive-days):\n{day_msg}\n"
                f"Models saved at:\n{xgb_model_path}\n{rf_model_path}\n{mlp_model_path}")

        #CM XGBoost
        cm_xgb = confusion_matrix(y_test, xgb_preds, labels=[0, 1])
        disp_xgb = ConfusionMatrixDisplay(confusion_matrix=cm_xgb, display_labels=['Cerana', 'Mellifera'])
        disp_xgb.plot(cmap=plt.cm.Blues)
        plt.title("XGBoost Confusion Matrix")
        plt.show(block=False)

        #CM Random Forest
        cm_rf = confusion_matrix(y_test, rf_preds, labels=[0, 1])
        disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=['Cerana', 'Mellifera'])
        disp_rf.plot(cmap=plt.cm.Greens)
        plt.title("Random Forest Confusion Matrix")
        plt.show(block=False)

        #CM MLP
        cm_mlp = confusion_matrix(y_test, mlp_preds, labels=[0, 1])
        disp_mlp = ConfusionMatrixDisplay(confusion_matrix=cm_mlp, display_labels=['Cerana', 'Mellifera'])
        disp_mlp.plot(cmap=plt.cm.Reds)
        plt.title("MLP Confusion Matrix")
        plt.show(block=False)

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
        for bee_type in sorted(counts['bee type'].unique()):
            label = f"Bee type {bee_type}: " if bee_type in BEE_NAMES else ""
            group = pattern[pattern['bee type'] == bee_type]
            if group.empty:
                results.append(f"{label}Not enough activity recorded")
                continue
            mellifera = float(np.mean(model.predict_proba(feature_frame(group))[:, 1]))
            predicted_bee_type = BEE_NAMES[2] if mellifera >= 0.5 else BEE_NAMES[1]
            results.append(f"{label}{predicted_bee_type} (average probability {max(mellifera, 1 - mellifera):.0%})")
            partial_day = partial_day or group['hours_recorded'].min() < FULL_DAY_HOURS

        if partial_day:
            results.append(f"\nLess than {FULL_DAY_HOURS} hours were recorded, so this prediction is unreliable.")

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

        xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
        rf_probs = rf_model.predict_proba(X_test)[:, 1]
        mlp_probs = mlp_model.predict_proba(X_test)[:, 1]

        plt.figure(figsize=(12, 6))

        ax = plt.gca()
        CalibrationDisplay.from_predictions(y_test, xgb_probs, n_bins=10, name="XGBoost", ax=ax)
        CalibrationDisplay.from_predictions(y_test, rf_probs, n_bins=10, name="Random Forest", ax=ax)
        CalibrationDisplay.from_predictions(y_test, mlp_probs, n_bins=10, name="MLP", ax=ax)

        plt.title("Prediction Calibration (Reliability Diagram)")
        plt.grid(True)
        plt.show(block=False)

        #XGB DT
        tree_figure, tree_ax = plt.subplots()
        try:
            xgb.plot_tree(xgb_model, num_trees=0, ax=tree_ax)
            plt.title("Extreme Gradient Boost: Decision Tree")
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            plt.show(block=False)
        except graphviz.ExecutableNotFound:
            plt.close(tree_figure)
            messagebox.showwarning("Visualize Metrics", "The decision tree chart needs Graphviz installed (graphviz.org). Showing the other charts.")

        #RF PDP
        features = list(range(len(FEATURES)))
        PartialDependenceDisplay.from_estimator(rf_model, X_train, features=features, feature_names=X_train.columns)
        plt.suptitle("Random Forest: Partial Dependence Plot")
        #Y axis = Model Prediction Probability, straight line = meh
        plt.show(block=False)

        #MLP LIME
        explainer = lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=X_train.columns,
            class_names=['Apis Cerana', 'Apis Mellifera'],
            mode='classification'
        )
        instance_index = min(100, len(X_test) - 1)
        exp = explainer.explain_instance(
            X_test.values[instance_index],
            lambda rows: mlp_model.predict_proba(pd.DataFrame(rows, columns=X_train.columns)),
            num_features=len(X_train.columns)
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
