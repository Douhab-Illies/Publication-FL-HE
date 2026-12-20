"""Generate the LaTeX tables of the paper from the CSVs in results/contributions/.

Run `flhe contrib` first, then `python paper/make_tables.py` (English, -> tables/)
or `python paper/make_tables.py fr` (French, -> tables-fr/). Every table is overwritten, so the
numbers in the paper can never drift from the code that produced them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "contributions"
HERE = Path(__file__).resolve().parent

SHORT = {"Fed. LR": "LR", "Fed. RF": "RF", "Fed. MLP": "MLP", "Lin. SVM": "SVM", "GNB": "GNB", "GB (central)": "GB*"}

_TEX_ESCAPE = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}

# Column headers per table id and language (kept raw: they contain intentional LaTeX).
HEADERS = {
    "en": {
        "c1": "Model & Recall (all) & Recall spoof. & Recall data-alt. & AUC spoof.",
        "c2": "Model & Feat. & ROC-AUC & AP & AUC spoof. & R@1\\%FPR spoof.",
        "c3_leaking": "Feature & Detects & AUC alone & Note",
        "c3_inflation": "Model & Random & Chrono. & Episode & $\\Delta$",
        "c3_generalize": "Attack & $n$ & Recall@0.5 & R@1\\%FPR & AUC vs normal",
        "c3_generalize_ciciomt": "Attack & $n$ & Recall@0.5 & R@1\\%FPR & AUC vs normal",
        "c4": "Features & Params & Chunks & Payload & Naive=plain & Grid=plain",
        "c5_window": "Window & LR & RF & MLP",
        "c5_groups": "Feature set & LR & RF & MLP",
        "c5_sig": "Model & Base AUC & Enr. AUC & $\\Delta$ & 95\\% CI & $p$ ($t$)",
        "c5_baselines": "Model & AUC spoof. & R@1\\%FPR & Params & Train (s)",
        "c6_threshold": "Model & Threshold & Precision & Recall & F1",
        "c7_nested": "Model & Window & AUC spoof. & R@1\\%FPR & F1",
        "c8_decentralized": "Preprocessing step & Federated result",
        "c9_repro": "$b$ & Grid step & CKKS noise & $\\delta<\\Delta/2$ & Bit-identical",
        "c10_multiseed": "Model & Enr. AUC & $\\Delta$ & 95\\% CI & $p$ (corr.\\ $t$) & $p$ (W)",
        "c11_opcost": "Metric & LR & MLP",
        "c12_synthetic": "Model & Base AUC & Enriched AUC",
    },
    "fr": {
        "c1": "Modèle & Rappel (tous) & Rappel usurp. & Rappel altér. & AUC usurp.",
        "c2": "Modèle & Attr. & ROC-AUC & AP & AUC usurp. & R@1\\%FPR usurp.",
        "c3_leaking": "Attribut & Détecte & AUC seul & Remarque",
        "c3_inflation": "Modèle & Aléatoire & Chrono. & Épisode & $\\Delta$",
        "c3_generalize": "Attaque & $n$ & Rappel@0.5 & R@1\\%FPR & AUC vs normal",
        "c3_generalize_ciciomt": "Attaque & $n$ & Rappel@0.5 & R@1\\%FPR & AUC vs normal",
        "c4": "Attributs & Params & Blocs & Charge & Naïf=clair & Grille=clair",
        "c5_window": "Fenêtre & LR & RF & MLP",
        "c5_groups": "Jeu d'attributs & LR & RF & MLP",
        "c5_sig": "Modèle & AUC base & AUC enr. & $\\Delta$ & IC 95\\% & $p$ ($t$)",
        "c5_baselines": "Modèle & AUC usurp. & R@1\\%FPR & Params & Entr. (s)",
        "c6_threshold": "Modèle & Seuil & Précision & Rappel & F1",
        "c7_nested": "Modèle & Fenêtre & AUC usurp. & R@1\\%FPR & F1",
        "c8_decentralized": "Étape de prétraitement & Résultat fédéré",
        "c9_repro": "$b$ & Pas grille & Bruit CKKS & $\\delta<\\Delta/2$ & Identique bit",
        "c10_multiseed": "Modèle & AUC enr. & $\\Delta$ & IC 95\\% & $p$ (corr.\\ $t$) & $p$ (W)",
        "c11_opcost": "Métrique & LR & MLP",
        "c12_synthetic": "Modèle & AUC base & AUC enrichi",
    },
}

# Free-text cells coming from the CSVs, translated for the French tables (unknown strings pass through).
# Accents are literal UTF-8 (XeTeX native; main-fr.tex loads inputenc for pdflatex).
TEXT_FR = {
    "base": "base",
    "enriched": "enrichi",
    "Data Alteration": "Altération de données",
    "time / burst position": "position temporelle / rafale",
    "fires on 100% of Data Alteration flows": "se déclenche sur 100% des flux d'altération",
    "counter memorized": "compteur mémorisé",
    "unseen counter range -> useless": "plage de compteur inédite (inutile)",
    "Packet_num (random)": "Packet_num (aléatoire)",
    "Packet_num (chronological)": "Packet_num (chronologique)",
    "network only": "réseau seul",
    "medical only": "médical seul",
    "network+medical (base)": "réseau+médical (base)",
    "+temporal (enriched)": "+temporel (enrichi)",
    "enriched - medical": "enrichi - médical",
    "enriched - network": "enrichi - réseau",
    "XGBoost (enriched)": "XGBoost (enrichi)",
    "Ours: enriched + LR": "Nous : enrichi + LR",
    "Ours: enriched + MLP": "Nous : enrichi + MLP",
    "default 0.5": "défaut 0.5",
    "val-tuned": "ajusté (valid.)",
    # C8 decentralized preprocessing
    "Feature scaler (mean/variance)": "Standardiseur (moyenne/variance)",
    "Class weights": "Poids de classes",
    "RF split thresholds (spoofing AUC)": "Seuils RF (AUC usurpation)",
    "matches pooled to": "identique au poolé à",
    "identical to pooled": "identique au poolé",
    "federated vs. pooled": "fédéré vs poolé",
    # C11 operational cost metrics
    "Params": "Params",
    "Model memory (KB)": "Mémoire modèle (Ko)",
    "Inference (us/flow)": "Inférence (us/flux)",
    "Ciphertext/round/client (KB)": "Chiffré/tour/client (Ko)",
    "Encrypt/round (ms)": "Chiffrement/tour (ms)",
    "Decrypt/round (ms)": "Déchiffrement/tour (ms)",
    "Total upload (MB)": "Envoi total (Mo)",
    # C3 second-dataset attack families
    "ARP spoofing": "usurpation ARP",
    "Recon": "Reconnaissance",
    "CAM overflow": "débordement CAM",
}

# Readable attack-family names for the C3 second-dataset control tables (raw dataset labels -> display).
ATTACK_PRETTY = {
    "apachekiller": "ApacheKiller", "arpspoofing": "ARP spoofing", "camoverflow": "CAM overflow",
    "mqttmalaria": "MQTT Malaria", "netscan": "Netscan", "rudeadyet": "RUDY", "slowloris": "Slowloris",
    "slowread": "Slow Read",
}

MODELS_ORDER = ["Fed. LR", "Fed. RF", "Fed. MLP"]
BASELINE_ORDER = ["GRU", "LSTM", "1D-CNN", "TCN", "XGBoost (enriched)", "Ours: enriched + LR", "Ours: enriched + MLP"]


class Builder:
    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.headers = HEADERS[lang]
        self.out = HERE / ("tables" if lang == "en" else "tables-fr")
        self.out.mkdir(exist_ok=True)

    def tr(self, value: object) -> str:
        """Translate a free-text cell (French only), then escape LaTeX specials."""
        text = str(value)
        if self.lang == "fr":
            text = TEXT_FR.get(text, text)
        return "".join(_TEX_ESCAPE.get(ch, ch) for ch in text)

    def write(self, name: str, body: str, columns: str, header: str) -> None:
        content = (
            "% generated by paper/make_tables.py - do not edit by hand\n"
            f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n"
            "\\bottomrule\n\\end{tabular}\n"
        )
        (self.out / f"{name}.tex").write_text(content)

    def diagnosis(self) -> None:
        frame = pd.read_csv(RESULTS / "c1_diagnosis.csv")
        frame = frame[frame["split"] == "episode"]
        rows = "\n".join(
            f"{SHORT.get(r.model, r.model)} & {r['Recall (all)']:.3f} & {r['Recall Spoofing']:.3f} & "
            f"{r['Recall Data Alt.']:.3f} & {r['AUC Spoofing']:.3f} \\\\"
            for _, r in frame.iterrows()
        )
        self.write("c1_diagnosis", rows, "lcccc", self.headers["c1"])

    def temporal(self) -> None:
        frame = pd.read_csv(RESULTS / "c2_temporal_folds.csv")
        metrics = ["ROC-AUC", "AP", "AUC Spoofing", "Recall Spoofing @1% FPR"]
        stats = frame.groupby(["model", "features"], sort=False)[metrics].agg(["mean", "std"])
        order = [(m, f) for m in ("Fed. LR", "Fed. RF", "Fed. MLP") for f in ("base", "enriched")]
        rows = "\n".join(
            f"{SHORT[model]} & {self.tr(feat)} & "
            + " & ".join(
                f"{stats.loc[(model, feat), (k, 'mean')]:.3f}\\,$\\pm$\\,{stats.loc[(model, feat), (k, 'std')]:.3f}"
                for k in metrics
            )
            + " \\\\"
            + ("\n\\midrule" if feat == "enriched" and model != "Fed. MLP" else "")
            for model, feat in order
        )
        self.write("c2_temporal", rows, "llcccc", self.headers["c2"])

    def leakage(self) -> None:
        features = pd.read_csv(RESULTS / "c3_leaking_features.csv")
        rows = "\n".join(
            f"\\texttt{{{self.tr(r.feature)}}} & {self.tr(r.detects)} & {r['ROC-AUC alone']:.3f} & {self.tr(r.note)} \\\\"
            for _, r in features.iterrows()
        )
        self.write("c3_leaking", rows, "llcl", self.headers["c3_leaking"])

        inflation = pd.read_csv(RESULTS / "c3_split_inflation.csv")
        auc = inflation.pivot(index="model", columns="split", values="ROC-AUC")[["random", "chronological", "episode"]]
        auc = auc.reindex(["Fed. LR", "Lin. SVM", "Fed. RF", "Fed. MLP", "GNB"])
        auc["$\\Delta$"] = auc["random"] - auc["episode"]
        rows = "\n".join(
            f"{SHORT.get(m, m)} & {r.random:.3f} & {r.chronological:.3f} & {r.episode:.3f} & {r['$\\Delta$']:.3f} \\\\"
            for m, r in auc.iterrows()
        )
        self.write("c3_inflation", rows, "lcccc", self.headers["c3_inflation"])

    def exact(self) -> None:
        frame = pd.read_csv(RESULTS / "c4_exact.csv")
        check = {True: "\\checkmark", False: "$\\times$"}
        rows = "\n".join(
            f"{self.tr(r.features)} & {int(r.Params)} & {int(r.Chunks)} & {r['Payload inflation (x)']:.1f}$\\times$ & "
            f"{check[bool(r['Naive CKKS = plaintext'])]} & {check[bool(r['Grid CKKS = grid plaintext'])]} \\\\"
            for _, r in frame.iterrows()
        )
        self.write("c4_exact", rows, "lccccc", self.headers["c4"])

    def _generalize_table(self, name: str) -> None:
        path = RESULTS / f"{name}.csv"
        if not path.exists():
            (self.out / f"{name}.tex").write_text(f"% {name} experiment not run\n")
            return
        frame = pd.read_csv(path)
        mlp = frame[frame["model"] == "Fed. MLP"].sort_values("Recall @0.5")
        rows = "\n".join(
            f"{self.tr(ATTACK_PRETTY.get(str(r.attack), r.attack))} & {int(r.n)} & {r['Recall @0.5']:.3f} & "
            f"{r['Recall @1% FPR']:.3f} & {r['AUC vs normal']:.3f} \\\\"
            for _, r in mlp.iterrows()
        )
        self.write(name, rows, "lcccc", self.headers[name])

    def generalize(self) -> None:
        self._generalize_table("c3_generalize")

    def generalize_ciciomt(self) -> None:
        self._generalize_table("c3_generalize_ciciomt")

    def window(self) -> None:
        path = RESULTS / "c5_window.csv"
        if not path.exists():
            (self.out / "c5_window.tex").write_text("% ablation experiment not run\n")
            return
        frame = pd.read_csv(path)
        auc = frame.groupby(["window", "model"])["AUC Spoofing"].mean().unstack("model")[MODELS_ORDER]
        rows = "\n".join(
            f"{'base' if w == 0 else int(w)} & " + " & ".join(f"{auc.loc[w, m]:.3f}" for m in MODELS_ORDER) + " \\\\"
            for w in auc.index
        )
        self.write("c5_window", rows, "lccc", self.headers["c5_window"])

    def feature_groups(self) -> None:
        path = RESULTS / "c5_feature_groups.csv"
        if not path.exists():
            (self.out / "c5_groups.tex").write_text("% ablation experiment not run\n")
            return
        frame = pd.read_csv(path)
        auc = frame.groupby(["features", "model"], sort=False)["AUC Spoofing"].mean().unstack("model")[MODELS_ORDER]
        rows = "\n".join(
            f"{self.tr(feat)} & " + " & ".join(f"{auc.loc[feat, m]:.3f}" for m in MODELS_ORDER) + " \\\\"
            for feat in auc.index
        )
        self.write("c5_groups", rows, "lccc", self.headers["c5_groups"])

    def significance(self) -> None:
        path = RESULTS / "c5_significance.csv"
        if not path.exists():
            (self.out / "c5_sig.tex").write_text("% ablation experiment not run\n")
            return
        frame = pd.read_csv(path)
        rows = "\n".join(
            f"{SHORT.get(r.model, r.model)} & {r['base AUC']:.3f} & {r['enriched AUC']:.3f} & "
            f"{r['improvement']:.3f} & [{r['95% CI low']:.3f}, {r['95% CI high']:.3f}] & {r['paired t p']:.4f} \\\\"
            for _, r in frame.iterrows()
        )
        self.write("c5_sig", rows, "lccccc", self.headers["c5_sig"])

    def baselines(self) -> None:
        path = RESULTS / "c5_baselines.csv"
        if not path.exists():
            (self.out / "c5_baselines.tex").write_text("% baselines experiment not run\n")
            return
        frame = pd.read_csv(path)
        agg = frame.groupby("model")[["AUC Spoofing", "Recall Spoofing @1% FPR", "params", "train_s"]].mean().reindex(BASELINE_ORDER)
        rows = "\n".join(
            f"{self.tr(m)} & {agg.loc[m, 'AUC Spoofing']:.3f} & {agg.loc[m, 'Recall Spoofing @1% FPR']:.3f} & "
            f"{agg.loc[m, 'params']:.0f} & {agg.loc[m, 'train_s']:.1f} \\\\"
            + ("\n\\midrule" if m == "TCN" else "")
            for m in agg.index
        )
        self.write("c5_baselines", rows, "lcccc", self.headers["c5_baselines"])

    def threshold(self) -> None:
        path = RESULTS / "c6_threshold.csv"
        if not path.exists():
            (self.out / "c6_threshold.tex").write_text("% operational experiment not run\n")
            return
        frame = pd.read_csv(path)
        agg = frame.groupby(["model", "scheme"], sort=False)[["threshold", "precision", "recall", "F1"]].mean()
        rows = "\n".join(
            f"{SHORT.get(model, model)} & {self.tr(scheme)} ({agg.loc[(model, scheme), 'threshold']:.2f}) & "
            f"{agg.loc[(model, scheme), 'precision']:.3f} & {agg.loc[(model, scheme), 'recall']:.3f} & "
            f"{agg.loc[(model, scheme), 'F1']:.3f} \\\\"
            + ("\n\\midrule" if scheme == "val-tuned" and model == "Fed. LR" else "")
            for model, scheme in agg.index
        )
        self.write("c6_threshold", rows, "llccc", self.headers["c6_threshold"])

    def nested(self) -> None:
        path = RESULTS / "c7_nested.csv"
        if not path.exists():
            (self.out / "c7_nested.tex").write_text("% nested CV experiment not run\n")
            return
        frame = pd.read_csv(path)
        agg = frame.groupby("model")[["selected_window", "AUC Spoofing", "Recall Spoofing @1% FPR", "F1"]].mean()
        agg = agg.reindex(MODELS_ORDER)
        rows = "\n".join(
            f"{SHORT[m]} & {int(round(agg.loc[m, 'selected_window']))} & {agg.loc[m, 'AUC Spoofing']:.3f} & "
            f"{agg.loc[m, 'Recall Spoofing @1% FPR']:.3f} & {agg.loc[m, 'F1']:.3f} \\\\"
            for m in agg.index
        )
        self.write("c7_nested", rows, "lcccc", self.headers["c7_nested"])

    def decentralized(self) -> None:
        path = RESULTS / "c8_decentralized.csv"
        if not path.exists():
            (self.out / "c8_decentralized.tex").write_text("% decentralized experiment not run\n")
            return
        frame = pd.read_csv(path)
        scaler = frame["scaler_max_abs_err"].max()
        weight = frame["classweight_abs_err"].max()
        rf_pool, rf_fed = frame["rf_auc_pooled_thresholds"].mean(), frame["rf_auc_federated_thresholds"].mean()
        weight_str = "$0$" if weight == 0 else self._sci(weight)
        rows = "\n".join([
            f"{self.tr('Feature scaler (mean/variance)')} & {self.tr('matches pooled to')} {self._sci(scaler)} \\\\",
            f"{self.tr('Class weights')} & {self.tr('identical to pooled')} ($\\Delta={weight_str.strip('$')}$) \\\\",
            f"{self.tr('RF split thresholds (spoofing AUC)')} & {rf_fed:.3f} {self.tr('federated vs. pooled')} {rf_pool:.3f} \\\\",
        ])
        self.write("c8_decentralized", rows, "ll", self.headers["c8_decentralized"])

    def reproducibility(self) -> None:
        path = RESULTS / "c9_reproducibility.csv"
        if not path.exists():
            (self.out / "c9_repro.tex").write_text("% reproducibility experiment not run\n")
            return
        frame = pd.read_csv(path)
        frame = frame[frame["b"].isin([8, 16, 20, 24, 26, 30])]
        check = {True: "\\checkmark", False: "$\\times$"}
        rows = "\n".join(
            f"{int(r.b)} & $2^{{-{int(r.b)}}}$ & {self._sci(r.ckks_noise_max)} & "
            f"{check[bool(r['noise<half_step'])]} & {check[bool(r.bit_identical)]} \\\\"
            for _, r in frame.iterrows()
        )
        self.write("c9_repro", rows, "lcccc", self.headers["c9_repro"])

    def multiseed(self) -> None:
        path = RESULTS / "c10_multiseed.csv"
        if not path.exists():
            (self.out / "c10_multiseed.tex").write_text("% multiseed experiment not run\n")
            return
        from scipy import stats
        import numpy as np
        frame = pd.read_csv(path)
        rows = []
        # The 25 (seed, fold) measurements are not independent (each fold reuses
        # overlapping training data), so a naive paired t-test understates the
        # variance. We report the Nadeau & Bengio (2003) corrected resampled
        # t-test, with the standard k-fold correction factor rho = 1/(k-1).
        rho = 1.0 / (5 - 1)
        for model in MODELS_ORDER:
            g = frame[frame["model"] == model]
            imp = (g["enriched"] - g["base"]).to_numpy()
            n = len(imp)
            var = imp.var(ddof=1)
            se_corr = np.sqrt((1.0 / n + rho) * var)
            t_corr = imp.mean() / se_corr
            p_corr = 2.0 * stats.t.sf(abs(t_corr), n - 1)
            half = stats.t.ppf(0.975, n - 1) * se_corr
            ci = (imp.mean() - half, imp.mean() + half)
            w_p = stats.wilcoxon(g["enriched"], g["base"]).pvalue
            rows.append(
                f"{SHORT[model]} & {g['enriched'].mean():.3f}\\,$\\pm$\\,{g['enriched'].std():.3f} & {imp.mean():.3f} & "
                f"[{ci[0]:.3f}, {ci[1]:.3f}] & {self._sci(p_corr)} & {self._sci(w_p)} \\\\"
            )
        self.write("c10_multiseed", "\n".join(rows), "lccccc", self.headers["c10_multiseed"])

    def opcost(self) -> None:
        path = RESULTS / "c11_opcost.csv"
        if not path.exists():
            (self.out / "c11_opcost.tex").write_text("% opcost experiment not run\n")
            return
        frame = pd.read_csv(path, index_col=0)
        cols = list(frame.columns)  # LR (enriched), MLP (enriched)
        show = [
            ("Params", "{:.0f}"), ("Model memory (KB)", "{:.1f}"), ("Inference (us/flow)", "{:.2f}"),
            ("Ciphertext/round/client (KB)", "{:.0f}"), ("Encrypt/round (ms)", "{:.1f}"), ("Decrypt/round (ms)", "{:.1f}"),
        ]
        rows = "\n".join(
            f"{self.tr(metric)} & " + " & ".join(spec.format(frame.loc[metric, c]) for c in cols) + " \\\\"
            for metric, spec in show
        )
        self.write("c11_opcost", rows, "lcc", self.headers["c11_opcost"])

    def synthetic(self) -> None:
        path = RESULTS / "c12_synthetic.csv"
        if not path.exists():
            (self.out / "c12_synthetic.tex").write_text("% synthetic experiment not run\n")
            return
        frame = pd.read_csv(path)
        auc = frame.groupby(["model", "features"], sort=False)["AUC Spoofing"].mean().unstack("features")
        auc = auc.reindex(MODELS_ORDER)
        rows = "\n".join(
            f"{SHORT[m]} & {auc.loc[m, 'base']:.3f} & {auc.loc[m, 'enriched']:.3f} \\\\" for m in auc.index
        )
        self.write("c12_synthetic", rows, "lcc", self.headers["c12_synthetic"])

    @staticmethod
    def _sci(p: float) -> str:
        if p <= 0:
            return "$<10^{-16}$"
        exponent = int(f"{p:.0e}".split("e")[1])
        mantissa = f"{p:.0e}".split("e")[0]
        return f"${mantissa}\\times10^{{{exponent}}}$"

    def build_all(self) -> None:
        for build in (self.diagnosis, self.temporal, self.leakage, self.exact, self.generalize, self.generalize_ciciomt,
                      self.window, self.feature_groups, self.significance, self.baselines, self.threshold,
                      self.nested, self.decentralized, self.reproducibility, self.multiseed, self.opcost, self.synthetic):
            build()
            print(f"wrote {self.out.name}/{build.__name__} table(s)")


if __name__ == "__main__":
    lang = sys.argv[1] if len(sys.argv) > 1 else "en"
    if lang not in HEADERS:
        raise SystemExit(f"unknown language {lang!r}; use 'en' or 'fr'")
    Builder(lang).build_all()
