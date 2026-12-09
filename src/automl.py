import pandas as pd
from pathlib import Path
from datetime import datetime
from time import perf_counter

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

from autogluon.tabular import TabularPredictor

from src.utils.ml_utils import evaluate_binary, plot_curves, plot_cv_curves
from src.audits import get_prior, endpoint_prior, endpoint_prior_loo

class Dataset:
    def __init__(
        self,
        df,
        label="y",
        endpoints=None,
        fold_col="fold",
        split_col=None,
        feature_mode="embedding",
        metadata_cols=(),
    ):
        if feature_mode not in ("embedding", "prior", "prior_loo"):
            raise ValueError(f"Unknown feature_mode: {feature_mode}")
        if feature_mode != "embedding" and (endpoints is None or len(endpoints) == 0):
            raise ValueError("Prior features require endpoint columns.")

        self.df = df
        self.label = label
        self.endpoints = endpoints
        self.fold_col = fold_col
        self.split_col = split_col
        self.feature_mode = feature_mode
        self.data_split()

        # prior methods
        self.prior_methods = {
            "prior": endpoint_prior,
            "prior_loo": endpoint_prior_loo,
        }

        # cols to drop
        self.drop_cols = [fold_col, *metadata_cols]
        if split_col is not None:
            self.drop_cols.append(split_col)

        if endpoints is not None:
            self.drop_cols.extend(endpoints)
        if label in self.drop_cols:
            raise ValueError("The label cannot also be a metadata, fold, split or endpoint column.")

    def data_split(self):
        if self.split_col is None:
            self.train_df = self.df.copy()
            self.valid_df = None
            self.test_df = None
        else:
            self.train_df = self.df.loc[self.df[self.split_col] == "train"].copy()
            self.valid_df = self.df.loc[self.df[self.split_col] == "valid"].copy()
            self.test_df = self.df.loc[self.df[self.split_col] == "test"].copy()

    

    def build_train_features(self, train):
        if self.feature_mode in ["prior", "prior_loo"]:
            prior_func = self.prior_methods[self.feature_mode]

            X_train = prior_func(train, endpoints=self.endpoints, label=self.label)
            X_train[self.label] = train[self.label]
            train = X_train

        elif self.feature_mode == "embedding":
            train = train.drop(columns=self.drop_cols)

        return train
    
    def build_query_features(self, reference, query):
        if query is None:
            return None
        
        if self.feature_mode in ["prior", "prior_loo"]:
            X_test = get_prior(reference, query, endpoints=self.endpoints, label=self.label)
            X_test[self.label] = query[self.label]
            query = X_test

        elif self.feature_mode == "embedding":
            query = query.drop(columns=self.drop_cols)

        return query

    def get_fixed_split(self):
        train = self.build_train_features(self.train_df)
        valid = self.build_query_features(self.train_df, self.valid_df)
        test = self.build_query_features(self.train_df, self.test_df)

        return train, valid, test


    # fold data generator
    def iter_folds(self):
        folds = sorted(self.train_df[self.fold_col].unique())

        for fold in folds:
            mask = self.train_df[self.fold_col] == fold
            train = self.train_df.loc[~mask].copy()
            fold_test = self.train_df.loc[mask].copy()

            # apply feature mode
            fold_test = self.build_query_features(train, fold_test)
            train = self.build_train_features(train)

            yield fold, train, fold_test


def linear_baseline():
    return make_pipeline(
        StandardScaler().set_output(transform="pandas"),
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        )
    )
    

class Baseline:
    def __init__(
        self,
        dataset,
        data_dir=None,
        results_dir=None,
        automl_models=None,
        num_cpus="auto",
        num_gpus="auto",
        backend="autogluon",
        model=None,
        note=None,
        folder_name=None
    ):
        self.dataset = dataset
        self.label = dataset.label
        if backend not in ("autogluon", "sklearn"):
            raise ValueError(f"Unknown backend: {backend}")
        self.backend = backend
        self.folder_name = folder_name
        self.model_name = "AutoGluon"
        if backend == "sklearn":
            self.model = linear_baseline() if model is None else model
            if not callable(getattr(self.model, "predict_proba", None)):
                raise ValueError("The sklearn model must support predict_proba().")
            self.model_name = "LogisticRegression" if model is None else type(model).__name__

        if results_dir is None or (backend == "autogluon" and data_dir is None):
            raise ValueError("results_dir is required, and AutoGluon also requires data_dir.")

        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        run_folder = f"{self.folder_name}_{self.run_id}" if self.folder_name else self.run_id
        self.plot_title = (note or "").strip().partition("\n")[0] or self.folder_name
        self.results_dir = Path(results_dir) / run_folder
        self.results_dir.mkdir(parents=True, exist_ok=False)
        if note is not None:
            try:
                with (self.results_dir / "README.md").open("x", encoding="utf-8", newline="") as readme:
                    readme.write(note)
            except FileExistsError:
                pass


        if backend == "autogluon":
            self.model_dir = Path(data_dir) / "autogluon_models" / run_folder
            self.model_dir.mkdir(parents=True, exist_ok=False)
            self.final_model_path = self.model_dir / "final"
            self.num_cpus = num_cpus
            self.num_gpus = num_gpus
            self.automl_models = automl_models
            if self.automl_models is None:
                print("No automl models specified, running default baseline models LR, RF, GBM, XGB, NN_TORCH.")
                self.automl_models = {
                    "LR": {},
                    "RF": {"criterion": "entropy"},
                    "GBM": {},
                    "XGB": {},
                    "NN_TORCH": {},
                }

        self.cv_dir = self.results_dir / "cv"
        self.test_dir = self.results_dir / "test"
        self.oof_path = self.cv_dir / "oof_predictions.csv"
        self.metrics_path = self.cv_dir / "fold_metrics.csv"
        self.test_predictions_path = self.test_dir / "predictions.csv"
        self.test_metrics_path = self.test_dir / "metrics.csv"
        self.leaderboard_path = self.cv_dir / "leaderboard.csv" if backend == "autogluon" else None
        self.predictions = {self.model_name: []}

    def save_results(self, y_true, y_score, fold, row_index, leaderboard=None):
        self.cv_dir.mkdir(exist_ok=True)
        # 1. predictions
        self.predictions[self.model_name].append((y_true, y_score))
        oof_fold = pd.DataFrame({
            "row_index": row_index,
            "fold": fold,
            "y_true": y_true,
            "y_score": y_score
        })
        oof_fold.to_csv(
            self.oof_path,
            mode="a",
            header=not self.oof_path.exists(),
            index=False
        )

        # 2. metrics
        metrics = pd.DataFrame([{"fold": fold, **evaluate_binary(y_true, y_score)}])
        metrics.to_csv(
            self.metrics_path,
            mode="a",
            header=not self.metrics_path.exists(),
            index=False
        )

        # 3. leaderboard
        if leaderboard is not None:
            leaderboard["fold"] = fold
            leaderboard.to_csv(
                self.leaderboard_path,
                mode="a",
                header=not self.leaderboard_path.exists(),
                index=False
            )

    def fit_model(self, train, valid=None, path=None):
        if self.backend == "autogluon":
            predictor = TabularPredictor(
                label=self.label,
                problem_type="binary",
                eval_metric="roc_auc",
                path=path
            )

            tuning = {}
            if valid is not None and not valid.empty:
                tuning["tuning_data"] = valid

            predictor.fit(
                train_data=train,
                presets="medium_quality",
                hyperparameters=self.automl_models,
                num_cpus=self.num_cpus,
                num_gpus=self.num_gpus,
                **tuning,
            )

        else:
            predictor = clone(self.model)

            predictor.fit(
                train.drop(columns=self.label),
                train[self.label]
            )
        return predictor

    def predict_scores(self, predictor, query):
        X = query.drop(columns=self.label)

        if self.backend == "sklearn":
            positive_col = list(predictor.classes_).index(1)
            y_score = predictor.predict_proba(X)[:, positive_col]
        else:
            y_score = predictor.predict_proba(X, as_multiclass=False).to_numpy()

        return y_score

    def _record_runtime(self, stage, started_at):
        elapsed = perf_counter() - started_at
        path = self.results_dir / "runtime.csv"
        pd.DataFrame([{"stage": stage, "seconds": elapsed}]).to_csv(
            path, mode="a", header=not path.exists(), index=False
        )

    def run_cv(self, plotting=False):
        started_at = perf_counter()
        self.predictions[self.model_name] = []

        self.oof_path.unlink(missing_ok=True)
        self.metrics_path.unlink(missing_ok=True)
        if self.leaderboard_path is not None:
            self.leaderboard_path.unlink(missing_ok=True)

        for fold, train, fold_test in self.dataset.iter_folds():
            path = str(self.model_dir / f"fold_{fold}") if self.backend == "autogluon" else None
            predictor = self.fit_model(train, path=path)

            y_score = self.predict_scores(predictor, fold_test)
            y_true = fold_test[self.label].to_numpy()


            leaderboard = None

            if self.backend == "autogluon":
                leaderboard = predictor.leaderboard(
                    fold_test,
                    extra_metrics=["average_precision"],
                    silent=True
                )

            self.save_results(y_true, y_score, fold, fold_test.index, leaderboard=leaderboard)
        self._record_runtime("cv", started_at)

        if plotting:
            started_at = perf_counter()
            plot_cv_curves(
                {self.model_name: self.predictions[self.model_name]},
                show_folds=True,
                save_dir=self.cv_dir,
                title=self.plot_title,
            )
            self._record_runtime("cv_plotting", started_at)

    
    def fit_final(self):
        started_at = perf_counter()
        dataset = self.dataset
        train = dataset.build_train_features(dataset.train_df)
        valid = None
        path = None
        if self.backend == "autogluon":
            valid = dataset.build_query_features(dataset.train_df, dataset.valid_df)
            path = str(self.final_model_path)
        self.final_predictor = self.fit_model(train, valid=valid, path=path)
        self._record_runtime("final_fit", started_at)
        if self.backend == "autogluon":
            leaderboard = self.final_predictor.leaderboard(silent=True)
            train_dir = self.results_dir / "train"
            train_dir.mkdir(exist_ok=True)
            leaderboard.to_csv(train_dir / "leaderboard.csv", index=False)
        return self.final_predictor


    def evaluate_test(self, plotting=False, load_autogluon=None):
        started_at = perf_counter()
        dataset = self.dataset
        if dataset.test_df is None or dataset.test_df.empty:
            raise ValueError("No test set available.")
        test = dataset.build_query_features(dataset.train_df, dataset.test_df)

        predictor = getattr(self, "final_predictor", None)

        if load_autogluon is not None:
            predictor = TabularPredictor.load(str(load_autogluon))

        elif predictor is None:
            if self.backend == "autogluon":
                predictor = TabularPredictor.load(
                    str(self.final_model_path)
                )
            else:
                raise ValueError("Run fit_final() first.")

        self.final_predictor = predictor

        y_true = test[self.label].to_numpy()
        y_score = self.predict_scores(predictor, test)
        metrics = evaluate_binary(y_true, y_score)
        self.test_dir.mkdir(exist_ok=True)
        pd.DataFrame({
            "row_index": test.index.to_list(),
            "y_true": y_true,
            "y_score": y_score,
        }).to_csv(self.test_predictions_path, index=False)
        pd.DataFrame([metrics]).to_csv(self.test_metrics_path, index=False)
        self._record_runtime("test_evaluation", started_at)

        if plotting:
            started_at = perf_counter()
            plot_curves(y_true, y_score, save_dir=self.test_dir, title=self.plot_title)
            self._record_runtime("test_plotting", started_at)
        return metrics