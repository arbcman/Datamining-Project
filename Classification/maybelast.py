# this script may be the last version it matches the courses materials
# it built based on the course materials provided from 
# sections labs sheets and other session slides

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

ATTACK_MAP = {
    "normal": "normal",
    # DoS
    "neptune": "dos", "back": "dos", "land": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "mailbomb": "dos", "apache2": "dos",
    "processtable": "dos", "udpstorm": "dos",
    # Probe
    "satan": "probe", "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "mscan": "probe", "saint": "probe",
    # R2L (including worm)
    "guess_passwd": "r2l", "ftp_write": "r2l", "imap": "r2l", "phf": "r2l",
    "multihop": "r2l", "warezmaster": "r2l", "warezclient": "r2l", "spy": "r2l",
    "xlock": "r2l", "xsnoop": "r2l", "snmpguess": "r2l", "snmpgetattack": "r2l",
    "httptunnel": "r2l", "sendmail": "r2l", "named": "r2l", "worm": "r2l",
    # U2R
    "buffer_overflow": "u2r", "loadmodule": "u2r", "rootkit": "u2r", "perl": "u2r",
    "sqlattack": "u2r", "xterm": "u2r", "ps": "u2r",
}


def map_label(raw_label: str) -> str:
    cleaned = str(raw_label).strip().lower()
    return ATTACK_MAP.get(cleaned, "other_attack")


def main() -> None:
    # 1. Import & clean dataset
    train_df = (
        pd.read_csv("KDDTrain+.txt", names=COLUMNS)
        .drop(columns=["difficulty"])
        .drop_duplicates()
    )
    test_df = pd.read_csv("KDDTest+.txt", names=COLUMNS).drop(columns=["difficulty"])

    train_df["class"] = train_df["label"].apply(map_label)
    test_df["class"] = test_df["label"].apply(map_label)

    # 2. Inspect class imbalance (Lab 4)
    class_counts = train_df["class"].value_counts()
    print("Training Class Distribution:\n", class_counts)
    class_counts.plot(kind="bar", title="Training Class Distribution (Imbalance Check)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("class_distribution.png")
    plt.close()

    feature_cols = [c for c in train_df.columns if c not in ("label", "class")]
    cat_cols = ["protocol_type", "service", "flag"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X_train, y_train_raw = train_df[feature_cols], train_df["class"]
    X_test, y_test_raw = test_df[feature_cols], test_df["class"]

    # Encode target labels
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)
    class_names = list(le.classes_)

    # 3. Preprocessing: Imputation + OneHotEncoder (nominal) + StandardScaler (numeric)
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ]
    )

    # 4. Models from Lectures 6 & 7 (Decision Tree, KNN, SVM, Naive Bayes, Random Forest)
    models = {
        "DecisionTree_Entropy": DecisionTreeClassifier(
            criterion="entropy", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, criterion="entropy", random_state=42, n_jobs=-1
        ),
        "KNN_k5": KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=-1),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
        "GaussianNB": GaussianNB(),
    }

    for name, clf in models.items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = accuracy_score(y_test, preds)
        err = 1.0 - acc
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

        cm = confusion_matrix(y_test, preds)
        cm_path = f"cm_{name}.png"
        plt.figure(figsize=(7, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted Value")
        plt.ylabel("Actual Value")
        plt.tight_layout()
        plt.savefig(cm_path, dpi=200)
        plt.close()

        print(f"\n=== {name} ===")
        print(
            f"Accuracy: {acc:.4f} | Error Rate: {err:.4f} | "
            f"Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}"
        )
        print(f"Confusion Matrix saved to: {cm_path}")
        print(
            classification_report(
                y_test, preds, target_names=class_names, digits=4, zero_division=0
            )
        )


if __name__ == "__main__":
    main()