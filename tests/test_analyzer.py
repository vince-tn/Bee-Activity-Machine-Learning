import os
import sys
import tempfile
import types
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import BeeDataAnalyzer as analyzer

HOURS = np.arange(6, 18)


def simulated_counts(hives_per_species, days, species_differ, hives_differ, seed, volume=5):
    rng = np.random.default_rng(seed)
    minutes = np.arange(360, 1080)
    frames = []
    for bee_type in (1, 2):
        for number in range(1, hives_per_species + 1):
            peak = 12 + rng.normal(0, 2.5) * hives_differ + (3 if bee_type == 2 else -3) * species_differ
            curve = 0.4 + np.exp(-((HOURS - peak) ** 2) / 8)
            for day in range(days):
                rates = np.repeat(curve * rng.lognormal(0, 0.15, len(HOURS)) * volume, 60)
                frames.append(pd.DataFrame({
                    'bee type': bee_type, 'hive': f"{'CM'[bee_type - 1]}{number}", 'day': f"day{day:02d}",
                    'minute_of_day': minutes, 'In': rng.poisson(rates), 'Out': rng.poisson(rates),
                    'hour': minutes // 60, 'minute': minutes % 60}))
    return pd.concat(frames, ignore_index=True)


def log_rows(hive, bee_type, day, minutes, direction="In"):
    return [(f"{m // 60:02d}:{m % 60:02d}:10", bee_type, direction, 1, day, hive) for m in minutes]


class AnalyzerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.shown = []
        analyzer.SUMMARY_FOLDER = self.folder
        analyzer.status_var = types.SimpleNamespace(set=lambda value: None)
        analyzer.root = types.SimpleNamespace(update_idletasks=lambda: None)
        for kind in ("showinfo", "showwarning", "showerror"):
            setattr(analyzer.messagebox, kind, lambda title, text, kind=kind: self.shown.append((kind, text)))
        analyzer.plt.show = lambda *args, **kwargs: analyzer.plt.close("all")

    def write_log(self, name, rows):
        path = os.path.join(self.folder, name)
        pd.DataFrame(rows, columns=["time", "bee type", "in or out", "sensor", "date", "hive"]).to_csv(path, index=False)
        return path

    def test_hives_of_one_species_stay_separate(self):
        day = "2027-04-01"
        busy, quiet = range(360, 1080), range(360, 1080, 4)
        files = [self.write_log("a.csv", log_rows("C1", 1, day, busy)), self.write_log("b.csv", log_rows("C2", 1, day, quiet))]
        counts = analyzer.minute_counts(analyzer.load_events(files))
        self.assertEqual(counts.groupby('hive')['In'].sum().to_dict(), {"C1": 720, "C2": 180})
        self.assertEqual(analyzer.hourly_pattern(counts).groupby(analyzer.HIVE_DAY).ngroups, 2)

    def test_hive_recorded_as_both_species_is_refused(self):
        files = [self.write_log("a.csv", log_rows("C1", 1, "2027-04-01", [480])),
                 self.write_log("b.csv", log_rows("C1", 2, "2027-04-02", [480]))]
        with self.assertRaisesRegex(ValueError, "both species: C1"):
            analyzer.minute_counts(analyzer.load_events(files))

    def test_outage_is_not_counted_as_quiet(self):
        day = "2027-04-01"
        online = [m for m in range(360, 1080) if not 600 <= m < 720]
        rows = log_rows("C1", 1, day, online, "Online") + log_rows("C1", 1, day, range(370, 600, 10))
        counts = analyzer.minute_counts(analyzer.load_events([self.write_log("a.csv", rows)]))
        self.assertEqual(len(counts), 600)
        self.assertNotIn(10, counts['hour'].unique())
        self.assertEqual(counts.loc[counts['hour'] == 15, 'In'].sum(), 0)
        self.assertEqual(int((counts['hour'] == 15).sum()), 60)

    def test_old_logs_fill_quiet_minutes(self):
        path = os.path.join(self.folder, "old.csv")
        pd.DataFrame([("06:00:00", 1, "In"), ("06:09:00", 2, "Out")], columns=["time", "bee type", "in or out"]).to_csv(path, index=False)
        counts = analyzer.minute_counts(analyzer.load_events([path]))
        self.assertEqual(counts.groupby('hive').size().to_dict(), {"Cerana hive": 10, "Mellifera hive": 10})

    def test_merging_old_and_new_logs_keeps_days_apart(self):
        files = []
        for name in ("old1.csv", "old2.csv"):
            path = os.path.join(self.folder, name)
            pd.DataFrame([("08:00:00", 1, "In")], columns=["time", "bee type", "in or out"]).to_csv(path, index=False)
            files.append(path)
        files.append(self.write_log("new.csv", log_rows("C1", 1, "2027-04-01", [480])))
        merged = os.path.join(self.folder, "merged.csv")
        analyzer.load_events(files).to_csv(merged, index=False)
        self.assertEqual(analyzer.load_events([merged])['day'].nunique(), 3)

    def test_every_hive_is_scored_by_models_that_never_saw_it(self):
        pattern = analyzer.hourly_pattern(simulated_counts(3, 3, 1, 1, seed=1))
        extra = pattern[pattern['hive'] == "M1"].assign(hive="M4")
        pattern = pd.concat([pattern, extra], ignore_index=True)
        folds, by_hive = analyzer.holdout_folds(pattern)
        self.assertTrue(by_hive)
        tested = np.concatenate([test for _, test in folds])
        self.assertEqual(sorted(tested), list(range(len(pattern))))
        for train, test in folds:
            self.assertFalse(set(pattern['hive'].iloc[train]) & set(pattern['hive'].iloc[test]))
            self.assertEqual(set(pattern['bee type'].iloc[train]), {1, 2})
            self.assertEqual(set(pattern['bee type'].iloc[test]), {1, 2})

    def test_one_hive_per_species_is_flagged(self):
        simulated_counts(1, 6, 1, 1, seed=2).to_csv(os.path.join(self.folder, "daily_counts.csv"), index=False)
        analyzer.train_models()
        kind, text = self.shown[-1]
        self.assertEqual(kind, "showinfo")
        self.assertIn("not the species", text)
        table = pd.read_csv(os.path.join(self.folder, "training_results.csv"))
        self.assertEqual(set(table['tested_on']), {"unseen days of the same hives"})
        self.assertNotIn('hives_right', table.columns)

    def test_real_species_difference_is_found(self):
        simulated_counts(4, 5, 1, 0.3, seed=3).to_csv(os.path.join(self.folder, "daily_counts.csv"), index=False)
        analyzer.train_models()
        table = pd.read_csv(os.path.join(self.folder, "training_results.csv")).set_index('model')
        self.assertEqual(set(table['tested_on']), {"unseen hives"})
        self.assertTrue((table['hives_right'] == 8).all())
        self.assertEqual(len(pd.read_csv(os.path.join(self.folder, "heldout_predictions.csv"))), 8 * 5 * 12)
        self.shown.clear()
        analyzer.visualize_metrics()
        self.assertFalse([text for kind, text in self.shown if kind == "showerror"])

    def test_hive_differences_do_not_pass_as_species_differences(self):
        forest = analyzer.build_models()['RF']
        original = analyzer.build_models
        self.addCleanup(setattr, analyzer, 'build_models', original)
        analyzer.build_models = lambda: {'RF': forest}
        one_hive_each, four_hives_each = [], []
        for seed in range(10):
            pattern = analyzer.hourly_pattern(simulated_counts(1, 14, 0, 1, seed=seed))
            result = analyzer.evaluate_models(pattern, analyzer.holdout_folds(pattern)[0])[1]['RF']
            one_hive_each.append(result['days_right'] / result['days_total'])
            pattern = analyzer.hourly_pattern(simulated_counts(4, 5, 0, 1, seed=seed))
            result = analyzer.evaluate_models(pattern, analyzer.holdout_folds(pattern)[0])[1]['RF']
            four_hives_each.append(result['hives_right'] / result['hives_total'])
        self.assertGreater(np.mean(one_hive_each), 0.8)
        self.assertLess(np.mean(four_hives_each), 0.65)

    def test_species_difference(self):
        different = analyzer.hourly_pattern(simulated_counts(4, 3, 2, 0.1, seed=1))
        self.assertAlmostEqual(analyzer.species_difference(different)[0], 2 / 70)
        same = [analyzer.species_difference(analyzer.hourly_pattern(simulated_counts(4, 2, 0, 1, seed=seed)))[0]
                for seed in range(20)]
        self.assertGreater(np.mean(same), 0.3)
        self.assertLessEqual(sum(p <= 0.05 for p in same), 3)

    def test_species_difference_with_many_hives(self):
        pattern = analyzer.hourly_pattern(simulated_counts(9, 1, 2, 0.1, seed=1))
        self.assertLess(analyzer.species_difference(pattern)[0], 0.001)

    def test_prediction_names_each_hive(self):
        simulated_counts(4, 5, 1, 0.3, seed=3).to_csv(os.path.join(self.folder, "daily_counts.csv"), index=False)
        analyzer.train_models()
        rows = []
        for hive, bee_type, peak in (("C9", 1, 9), ("M9", 2, 15)):
            for m in range(360, 1080):
                count = 1 + int(6 * np.exp(-((m / 60 - peak) ** 2) / 8))
                rows += log_rows(hive, bee_type, "2027-05-01", [m] * count)
        path = self.write_log("new_hives.csv", rows)
        analyzer.filedialog.askopenfilename = lambda **kwargs: path
        self.shown.clear()
        analyzer.predict_rf()
        self.assertIn("C9: Apis Cerana", self.shown[-1][1])
        self.assertIn("M9: Apis Mellifera", self.shown[-1][1])
        self.assertNotIn("never saw", self.shown[-1][1])

    def test_old_daily_counts_ask_for_a_new_summary(self):
        simulated_counts(1, 5, 1, 1, seed=1).drop(columns=['hive']).to_csv(os.path.join(self.folder, "daily_counts.csv"), index=False)
        analyzer.train_models()
        self.assertEqual(self.shown[-1][0], "showerror")
        self.assertIn("Run Summarize Data again", self.shown[-1][1])


if __name__ == "__main__":
    unittest.main()
