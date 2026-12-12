import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

ATTACK_MAP = {
    "normal": "normal",
    # DoS
    "neptune": "dos",
    "back": "dos",
    "land": "dos",
    "pod": "dos",
    "smurf": "dos",
    "teardrop": "dos",
    "mailbomb": "dos",
    "apache2": "dos",
    "processtable": "dos",
    "udpstorm": "dos",
    # Probe
    "satan": "probe",
    "ipsweep": "probe",
    "nmap": "probe",
    "portsweep": "probe",
    "mscan": "probe",
    "saint": "probe",
    # R2L
    "guess_passwd": "r2l",
    "ftp_write": "r2l",
    "imap": "r2l",
    "phf": "r2l",
    "multihop": "r2l",
    "warezmaster": "r2l",
    "warezclient": "r2l",
    "spy": "r2l",
    "xlock": "r2l",
    "xsnoop": "r2l",
    "snmpguess": "r2l",
    "snmpgetattack": "r2l",
    "httptunnel": "r2l",
    "sendmail": "r2l",
    "named": "r2l",
    # U2R
    "buffer_overflow": "u2r",
    "loadmodule": "u2r",
    "rootkit": "u2r",
    "perl": "u2r",
    "sqlattack": "u2r",
    "xterm": "u2r",
    "ps": "u2r",
}


def map_label(raw_label: str) -> str:
    cleaned = str(raw_label).strip().lower()
    return ATTACK_MAP.get(cleaned, "other_attack")


def main() -> None:
    assert len(COLUMNS) == len(set(COLUMNS)), "Duplicate column name found in COLUMNS"

    train_df = (
        pd.read_csv("KDDTrain+.txt", names=COLUMNS)
        .drop(columns=["difficulty"])
        .drop_duplicates()
    )
    test_df = pd.read_csv("KDDTest+.txt", names=COLUMNS).drop(columns=["difficulty"])

    train_df["class"] = train_df["label"].apply(map_label)
    test_df["class"] = test_df["label"].apply(map_label)

    unknown_test = test_df.loc[test_df["class"] == "other_attack", "label"].value_counts()
    if not unknown_test.empty:
        print("Unmapped test labels:", unknown_test.to_dict())

    feature_cols = [c for c in train_df.columns if c not in ("label", "class")]
    cat_cols = ["protocol_type", "service", "flag"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X_train, y_train = train_df[feature_cols], train_df["class"]
    X_test, y_test = test_df[feature_cols], test_df["class"]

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

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
    }

    labels_order = sorted(y_train.unique())

    for name, clf in models.items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        print(f"\n=== {name} | Macro F1: {macro_f1:.4f} ===")
        print("Confusion Matrix (rows=true, cols=pred):", labels_order)
        print(confusion_matrix(y_test, preds, labels=labels_order))
        print(
            classification_report(
                y_test, preds, labels=labels_order, digits=4, zero_division=0
            )
        )


if __name__ == "__main__":
    main()