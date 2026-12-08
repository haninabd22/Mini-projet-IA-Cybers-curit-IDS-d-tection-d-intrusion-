"""Fonctions communes au notebook et à l'interface Streamlit (projet IDS - NSL-KDD)."""
import numpy as np
import pandas as pd

# Noms des 41 caractéristiques NSL-KDD + label + niveau de difficulté
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]

# Regroupement des attaques en 4 grandes familles
ATTACK_FAMILIES = {
    "DoS": ["apache2", "back", "land", "neptune", "mailbomb", "pod", "processtable",
            "smurf", "teardrop", "udpstorm", "worm"],
    "Probe": ["ipsweep", "mscan", "nmap", "portsweep", "saint", "satan"],
    "R2L": ["ftp_write", "guess_passwd", "httptunnel", "imap", "multihop", "named", "phf",
            "sendmail", "snmpgetattack", "snmpguess", "spy", "warezclient", "warezmaster",
            "xlock", "xsnoop"],
    "U2R": ["buffer_overflow", "loadmodule", "perl", "ps", "rootkit", "sqlattack", "xterm"],
}
_LABEL_TO_FAMILY = {a: fam for fam, lst in ATTACK_FAMILIES.items() for a in lst}

MODEL_NAMES = ["Logistic Regression", "KNN", "SVM", "Random Forest"]


def load_data(path):
    """Charge un fichier NSL-KDD et ajoute la cible binaire + la famille d'attaque."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["family"] = df["label"].map(lambda l: "Normal" if l == "normal" else _LABEL_TO_FAMILY.get(l, "Autre"))
    df["target"] = (df["label"] != "normal").astype(int)  # 0 = normal, 1 = attaque
    return df


def add_features(df):
    """Création de nouvelles variables : log des volumes (réduit l'effet des outliers)."""
    df = df.copy()
    df["log_src_bytes"] = np.log1p(df["src_bytes"])
    df["log_dst_bytes"] = np.log1p(df["dst_bytes"])
    df["log_total_bytes"] = np.log1p(df["src_bytes"] + df["dst_bytes"])
    return df.drop(columns=["src_bytes", "dst_bytes"])


def prepare_X(df, drop_cols):
    """Applique la même préparation partout : nouvelles variables + suppression des colonnes retirées."""
    X = add_features(df.drop(columns=["label", "difficulty", "family", "target"], errors="ignore"))
    return X.drop(columns=[c for c in drop_cols if c in X.columns])
