"""Global, class-specific and local explanations on development records."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.common import CLASSES, ROOT, atomic_bytes, read_json, write_json
from src.feature_engineering import INCLUDED
from src.study.core import Tree, fit_tree
from src.study.phase6 import best_architecture
from src.visualization import COLORS, plt, save


def array3(values, n, columns):
    """Normalize supported SHAP multiclass output layouts."""
    if isinstance(values, list):
        return np.stack(values, axis=-1)
    values = np.asarray(values)
    if values.shape == (n, columns, 3):
        return values
    if values.shape == (3, n, columns):
        return np.moveaxis(values, 0, -1)
    raise ValueError(f"Unknown multiclass SHAP shape {values.shape}")


def global_plot(values, features, label, path):
    importance = pd.Series(np.abs(values).mean(0), index=features).nlargest(15).sort_values()
    ax = importance.plot.barh(figsize=(8, 5), color=COLORS[0])
    ax.set(title=label, xlabel="Mean absolute SHAP")
    save(ax.figure, path)


def run(study):
    import shap
    from catboost import Pool

    cfg = study.config(8)
    best = best_architecture(study)
    summary_path = study.path(8, "summary.json")
    if summary_path.exists():
        saved = read_json(summary_path)
        if saved.get("neural_base") == best["key"] and saved.get("split_signature") == study.signature and saved.get("settings") == cfg and not saved["failed_models"]:
            return saved
    sample = study.validation.x.sample(n=min(cfg["shap_rows"], len(study.validation.y)), random_state=42)
    y_by_id = pd.Series(study.validation.y, index=study.validation.x.index)
    case_scores, rankings, permutations, interactions, failures = [], [], [], [], {}
    names = ("xgboost", "lightgbm", "catboost", "neural")
    for name in names:
        try:
            if name == "neural":
                model = joblib.load(study.path(6, f'checkpoints/{best["key"]}.joblib'))
            elif name == "xgboost" and not study.run.smoke:
                bundle = joblib.load(ROOT / "models/xgboost__class_weighted.joblib")
                model = Tree(name, bundle["preprocessor"], bundle["model"])
            else:
                alpha = {k: len(study.train.y) / (3*np.sum(study.train.y == k)) for k in range(3)}
                model = fit_tree(study, study.train, name, 42, alpha,
                                 8 if study.run.smoke else cfg["tree_budget"])
            validation_probs = model.probabilities(study.validation.x)
            predicted = pd.Series(validation_probs.argmax(1), index=study.validation.x.index)
            cases = {
                "fatal_correct": predicted[(y_by_id == 2) & (predicted == 2)].index[:1],
                "fatal_missed": predicted[(y_by_id == 2) & (predicted != 2)].index[:1],
                "fatal_false_positive": predicted[(y_by_id != 2) & (predicted == 2)].index[:1],
            }
            for case, ids in cases.items():
                case_scores.extend({"model": name, "case": case, "row_id": int(idx), "actual": int(y_by_id[idx]),
                                    "predicted": int(predicted[idx])} for idx in ids)
            local = [idx for ids in cases.values() for idx in ids]
            selection = study.validation.x.loc[list(dict.fromkeys([*sample.index, *local]))]
            if name == "neural":
                import torch

                n, c = model.encoder.transform(selection)
                z = np.column_stack((n.numpy(), c.numpy()))
                tn, tc = model.encoder.transform(study.train.x.sample(n=cfg["background_rows"], random_state=42))
                background = np.column_stack((tn.numpy(), tc.numpy()))
                n_width = n.shape[1]

                def predict_encoded(inputs):
                    with torch.no_grad():
                        a = torch.as_tensor(inputs[:, :n_width], dtype=torch.float32)
                        b = torch.as_tensor(inputs[:, n_width:], dtype=torch.long)
                        return model.network(a, b)[0].softmax(1).numpy()

                features = [*model.encoder.numerical, *model.encoder.categories]
                explainer = shap.PermutationExplainer(predict_encoded, background, seed=42)
                values = explainer(z, max_evals=2*z.shape[1]+1, silent=True).values
            else:
                encoded = model.processor.transform(selection)
                features = list(model.processor["encode"].get_feature_names_out())
                z = np.asarray(encoded)
                supplied = Pool(encoded, cat_features=list(encoded.select_dtypes(include="object").columns)) if name == "catboost" else z
                explainer = shap.TreeExplainer(model.model)
                values = explainer.shap_values(supplied, check_additivity=False)
            values = array3(values, len(selection), len(features))
            for k, label in enumerate(CLASSES):
                mean = np.abs(values[:len(sample), :, k]).mean(0)
                rankings.extend({"model": name, "severity": label, "feature": feature, "mean_abs_shap": value}
                                for feature, value in zip(features, mean))
                global_plot(values[:len(sample), :, k], features, f"{name}: {label}", study.path(8, f"shap_{name}_{k}"))
            importance = np.abs(values[:len(sample), :, 2]).mean(0)
            feature_indices = importance.argsort()[-10:]
            z_plot = pd.DataFrame(z, columns=features).apply(lambda col: pd.factorize(col)[0]
                     if col.dtype == "object" else col)
            fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
            rng = np.random.default_rng(42)
            for i, index in enumerate(feature_indices):
                raw_feature = z_plot.iloc[:, index].to_numpy(dtype=float)
                ax.scatter(values[:, index, 2], i + rng.uniform(-.18, .18, len(z)), c=raw_feature,
                           cmap="coolwarm", s=10, alpha=.65)
            ax.set(yticks=range(len(feature_indices)), yticklabels=[features[i] for i in feature_indices],
                   xlabel="Fatal-class SHAP value", title=f"{name}: fatal-class beeswarm")
            save(fig, study.path(8, f"beeswarm_{name}"))
            main = int(importance.argmax())
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(z_plot.iloc[:, main], values[:, main, 2], color=COLORS[2])
            ax.set(xlabel=features[main], ylabel="Fatal SHAP", title=f"{name}: dependence")
            save(fig, study.path(8, f"dependence_{name}"))
            for case, ids in cases.items():
                if len(ids):
                    local_values = values[list(selection.index).index(ids[0]), :, 2]
                    ix = np.abs(local_values).argsort()[-9:]
                    starts = np.r_[0., np.cumsum(local_values[ix][::-1])[:-1]]
                    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
                    ax.barh(range(len(ix)), local_values[ix][::-1], left=starts,
                            color=[COLORS[0] if v >= 0 else COLORS[2] for v in local_values[ix][::-1]])
                    ax.set(yticks=range(len(ix)), yticklabels=[features[i] for i in ix[::-1]],
                           title=f"{name}: {case}", xlabel="Cumulative contribution of displayed features")
                    save(fig, study.path(8, f"waterfall_{name}_{case}"))
            if name == "xgboost":
                pair = np.asarray(explainer.shap_interaction_values(z[:min(len(z), 24)]))
                if pair.ndim == 4 and pair.shape[-1] == 3:
                    magnitudes = np.mean(np.abs(pair[..., 2]), axis=0)
                    for i, j in zip(*np.triu_indices(len(features), 1)):
                        interactions.append({"left": features[i], "right": features[j], "fatal_mean_abs_interaction": magnitudes[i, j]})
            bounded = study.validation.x.sample(n=min(cfg["permutation_rows"], len(study.validation.y)), random_state=42)
            labels = y_by_id.loc[bounded.index]
            original = f1_score(labels, model.probabilities(bounded).argmax(1), labels=[0,1,2], average="macro")
            for feature in INCLUDED:
                altered = bounded.copy()
                altered[feature] = np.random.default_rng(42).permutation(bounded[feature].array)
                permuted = f1_score(labels, model.probabilities(altered).argmax(1), labels=[0,1,2], average="macro")
                permutations.append({"model": name, "feature": feature, "macro_f1_drop": original-permuted})
            ice = np.stack([model.probabilities(sample.assign(Number_of_vehicles_involved=k))[:, 2] for k in cfg["pdp_values"]])
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(cfg["pdp_values"], ice, color=COLORS[0], alpha=.12)
            ax.plot(cfg["pdp_values"], ice.mean(1), color=COLORS[2], label="PDP")
            ax.set(xlabel="Vehicles involved", ylabel="Predicted fatal probability", title=f"{name}: PDP and ICE")
            ax.legend()
            save(fig, study.path(8, f"pdp_ice_{name}"))
            if name == "xgboost" and local:
                from lime.lime_tabular import LimeTabularExplainer
                training = model.processor.transform(study.train.x.iloc[:min(500, len(study.train.y))])
                lime = LimeTabularExplainer(training, feature_names=features, class_names=list(CLASSES), random_state=42)
                instance = model.processor.transform(study.validation.x.loc[[local[0]]])[0]
                report = lime.explain_instance(instance, lambda x: model.model.predict_proba(x),
                                               labels=(2,), num_samples=300)
                pd.DataFrame(report.as_list(label=2), columns=["feature", "local_weight"]).to_csv(
                    study.path(8, "lime_fatal.csv"), index=False)
        except Exception as error:
            failures[name] = repr(error)
            write_json(study.path(8, f"failures/{name}.json"), {"error": repr(error)})
    for name, records in [("class_shap", rankings), ("permutation", permutations), ("fatal_cases", case_scores),
                          ("interactions", interactions)]:
        pd.DataFrame(records).to_csv(study.path(8, f"{name}.csv"), index=False)
    write_json(study.path(8, "summary.json"), {"explained_models": sorted({row["model"] for row in rankings}),
                                              "failed_models": failures, "neural_base": best["key"],
                                              "split_signature": study.signature, "settings": cfg})
    text = "# Phase 8 explainability\n\nExplanations use original validation records and train-only background. " \
           "Tree SHAP explains raw tree outputs; neural permutation SHAP explains probabilities, so absolute magnitudes " \
           "are model-specific. Waterfalls show cumulative contributions of displayed features relative to zero. " \
           "PDP/ICE use controlled feature substitution. Local LIME perturbs encoded fields and can create implausible pairs. " \
           "These are predictive associations. Correlation and intervention validity limit causal interpretation.\n\n"
    text += str(pd.DataFrame(case_scores).to_markdown(index=False)) if case_scores else "No local cases were available."
    text += f"\n\nRecorded failures: {failures}.\n"
    atomic_bytes(study.path(8, "report.md"), text.encode())
    if not rankings:
        raise RuntimeError("No explainers completed")

