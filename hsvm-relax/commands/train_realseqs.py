"""
train Soft-Margin Hyperbolic SVM models
"""

# load packages
import os
from time import time
import json
from typing import Tuple
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# load files
from utils import load_config, name_exp

parser = argparse.ArgumentParser()

# data related
parser.add_argument(
    "--data_path",
    default="gaussian",
    type=str,
    help='path to the data to train/test on. Use "gaussian" for simulated data',
)
parser.add_argument(
    "--label_path", default=None, type=str, help="name of the data file"
)
parser.add_argument(
    "--N", default=200, type=int, help="number of points to simulate per class"
)
parser.add_argument(
    "--dim", default=2, type=int, help="the dimension of simulated dataset"
)
parser.add_argument(
    "--scale", default=0.5, type=float, help="the standard deviation of gaussian data"
)
parser.add_argument("--seed", default=730, type=int, help="the random seed")
parser.add_argument(
    "--K", default=2, type=int, help="the number of classes to generate"
)
parser.add_argument("--folds", default=5, type=int, help="the number of folds")

# model
parser.add_argument("--model", default="sdp", type=str, help="select model")
parser.add_argument(
    "--C", default=1, type=float, help="the penalty strength, must be positive"
)
parser.add_argument("--lr", default=0.001, type=float, help="the learning rate for PGD")
parser.add_argument("--kappa", default=2, type=int, help="the relaxation order")
parser.add_argument(
    "--refine",
    default=False,
    action="store_true",
    help="turn on to enable local refinement",
)
parser.add_argument(
    "--refine-method",
    default="COBYLA",
    type=str,
    help="the method for local refinement",
)
parser.add_argument(
    "--verbose", default=False, action="store_true", help="print mosek logging"
)
parser.add_argument(
    "--multi-class",
    default="ovr",
    type=str,
    help="the multiclass training scheme",
    choices=["ovr", "ovo"],
)
parser.add_argument("--rho", default=0.0, type=float, help="the robust multiplier")

# technical
parser.add_argument("--tag", default="exp", type=str, help="the tag for loading data")
parser.add_argument(
    "--dump",
    default=False,
    action="store_true",
    help="use this flag to dump trained parameters",
)

args = parser.parse_args()
if args.data_path != "gaussian" and args.label_path is None:
    parser.error("--label_path is required when loading features from a file")
args.data = Path(args.data_path).stem

# get path
paths = load_config(args.tag)

# name the experiment
exp_name = name_exp(args)
print(f"==== {exp_name} =====")
model_path = os.path.join(paths["model_dir"], exp_name)
result_path = os.path.join(paths["result_dir"], exp_name)
os.makedirs(model_path, exist_ok=True)
os.makedirs(result_path, exist_ok=True)


def load_data() -> Tuple[np.ndarray]:
    """get data"""
    if args.data_path == "gaussian":
        from data import hyperbolic_gaussian

        return hyperbolic_gaussian(
            dim=args.dim, K=args.K, n=args.N, seed=args.seed, scale=args.scale
        )
    else:
        # load data from the specified path
        X = np.load(args.data_path)
        y = np.load(args.label_path)

    return X, y


def load_model():
    """get model"""
    if args.model.lower() == "gd":
        from models import HyperbolicSVMSoft

        model = HyperbolicSVMSoft(
            args.C, args.lr, multi_class=args.multi_class, seed=args.seed
        )
    elif args.model.lower() == "sdp":
        from models import HyperbolicSVMSoftSDP

        model = HyperbolicSVMSoftSDP(
            args.C,
            multi_class=args.multi_class,
            refine=args.refine,
            refine_method=args.refine_method,
        )
    elif args.model.lower() == "moment":
        from models import HyperbolicSVMSoftSOSSparsePrimal

        model = HyperbolicSVMSoftSOSSparsePrimal(
            args.C,
            multi_class=args.multi_class,
            refine=args.refine,
            refine_method=args.refine_method,
        )
    elif args.model.lower() == "euclidean":
        # treats hyperbolic features as living in the ambient space
        from models import EuclideanSVMSoft

        model = EuclideanSVMSoft(
            args.C, multi_class=args.multi_class, fit_intercept=False
        )
    elif args.model.lower() == "sdp_inf":
        from models import HyperbolicSVMSoftSDPRobustInf

        model = HyperbolicSVMSoftSDPRobustInf(
            args.C,
            multi_class=args.multi_class,
            rho=args.rho,
            refine=args.refine,
            refine_method=args.refine_method,
        )
    elif args.model.lower() == "sdp_1":
        from models import HyperbolicSVMSoftSDPRobust1

        model = HyperbolicSVMSoftSDPRobust1(
            args.C,
            multi_class=args.multi_class,
            rho=args.rho,
            refine=args.refine,
            refine_method=args.refine_method,
        )
    else:
        raise NotImplementedError(f"model {args.model} not implemented")
    return model


def sa95(y_true, posterior):
    """Maximum sensitivity at an empirical false-positive rate of at most 5%."""
    fpr, tpr, _ = roc_curve(
        y_true, posterior, pos_label=1, drop_intermediate=False
    )
    return float(tpr[fpr <= 0.05].max())


def train(X, y):
    """train loop, log K-fold validation acc and loss"""
    # set up KFold validation
    kf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    info = {}
    posterior = np.empty(len(y))
    fold_id = np.empty(len(y), dtype=int)
    start_time = time()
    for i, (train_index, test_index) in enumerate(kf.split(X, y)):
        fold_info = {}
        train_X, train_y = X[train_index], y[train_index]
        test_X, test_y = X[test_index], y[test_index]

        # initialize a new model
        model = load_model()

        # kappa argument only used for SOS
        model.fit(train_X, train_y, verbose=args.verbose, kappa=args.kappa)

        # Fit a sigmoid to training margins only. Each saved posterior is
        # for a sample held out from both SVM fitting and calibration.
        calibrator = make_pipeline(StandardScaler(), LogisticRegression())
        calibrator.fit(model.decision_function(train_X).reshape(-1, 1), train_y)
        posterior[test_index] = calibrator.predict_proba(
            model.decision_function(test_X).reshape(-1, 1)
        )[:, 1]
        fold_id[test_index] = i + 1
        fold_info["test_sa95"] = sa95(test_y, posterior[test_index])

        # get train test acc and f1 score
        train_pred = model.predict(train_X)
        test_pred = model.predict(test_X)
        train_acc = (train_pred == train_y).mean()
        test_acc = (test_pred == test_y).mean()
        train_f1 = f1_score(train_y, train_pred, average="weighted")
        test_f1 = f1_score(test_y, test_pred, average="weighted")

        fold_info["train_acc"] = train_acc
        fold_info["test_acc"] = test_acc
        fold_info["train_f1"] = train_f1
        fold_info["test_f1"] = test_f1

        # get loss
        if args.model.lower() != "euclidean":
            train_loss = model.get_train_loss()
            test_loss = model.get_test_loss(test_X, test_y, args.C)

            fold_info["train_loss"] = train_loss
            fold_info["test_loss"] = test_loss

        # get optimality gap
        if args.model.lower() == "sdp" or args.model.lower() == "moment":
            fold_info["optimality_gap"] = model.get_optimality_gap()

        info[f"fold_{i + 1}"] = fold_info

        # dump model parameters
        if args.dump:
            model.save(model_path, f"fold_{i + 1}")

    end_time = time()
    time_elapse = end_time - start_time
    info["time"] = time_elapse
    info["mean_test_sa95"] = float(np.mean([
        info[f"fold_{i + 1}"]["test_sa95"] for i in range(args.folds)
    ]))
    np.savez(
        os.path.join(result_path, "posteriors.npz"),
        positive_probability=posterior, y_true=y, fold=fold_id,
    )

    return info


def main():
    X, y = load_data()
    y = np.asarray(y).reshape(-1)
    if len(y) != len(X) or not np.array_equal(np.unique(y), [0, 1]):
        parser.error("Expected one binary 0/1 label per row for posterior and SA95 evaluation.")
    if np.bincount(y.astype(int)).min() < args.folds:
        parser.error("Each class needs at least one sample per fold for SA95.")
    info = train(X, y)
    print(f"Mean test SA95: {info['mean_test_sa95']:.2%}")

    # dump training information to file
    with open(os.path.join(result_path, "info.json"), "w") as f:
        json.dump(info, f)


if __name__ == "__main__":
    main()
