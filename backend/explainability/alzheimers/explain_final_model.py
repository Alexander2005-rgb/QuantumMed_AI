"""Phase 6.1: original-feature SHAP, validation only, for both frozen models."""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.explainability.alzheimers.frozen_model import (
    FrozenAlzheimersModel, CONFIGS, DISCLAIMER, sha256, read_json)

OUT = Path('research/results/alzheimers/explainability')
SEED = 42
BACKGROUND_SAMPLES = 16
EXPLAINED_SAMPLES = 32
PERMUTATIONS = 3
TOLERANCE = 1e-4


def save_json(data, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def file_info(root, path):
    return dict(path=path.relative_to(root).as_posix(), sha256=sha256(path))


def sample_positions(y, count):
    if len(y) < count:
        raise ValueError('Insufficient samples for fixed explanation design')
    if len(y) == count:
        return np.arange(count)
    positions, _ = train_test_split(np.arange(len(y)), train_size=count,
                                    stratify=y, random_state=SEED)
    return np.sort(positions)


def build_explainer(inference, background):
    if background.columns.tolist() != inference.raw_features:
        raise ValueError('Background feature order mismatch')
    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.PermutationExplainer(inference.predict_proba, masker,
                                     feature_names=inference.raw_features, seed=SEED)


def explain_records(inference, background, records, max_evals):
    explainer = build_explainer(inference, background)
    explanation = explainer(records, max_evals=max_evals, silent=True)
    values = np.asarray(explanation.values, dtype=float)
    bases = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    probability = inference.predict_proba(records)
    expected = float(inference.predict_proba(background).mean())
    if values.shape != (len(records), len(inference.raw_features)) or bases.shape != probability.shape:
        raise RuntimeError('Unexpected SHAP output dimensions')
    if not np.isfinite(values).all() or not np.isfinite(bases).all():
        raise RuntimeError('Nonfinite SHAP outputs')
    np.testing.assert_allclose(bases, expected, atol=TOLERANCE, rtol=0)
    errors = np.abs(bases + values.sum(axis=1) - probability)
    if np.max(errors) > TOLERANCE:
        raise RuntimeError(f'SHAP additivity failure: {np.max(errors)}')
    return explanation, values, bases, probability, errors, expected


def display_name(feature):
    import re
    labels = {'MMSE': 'MMSE score', 'ADL': 'Activities of daily living', 'BMI': 'BMI',
              'SystolicBP': 'Systolic BP', 'DiastolicBP': 'Diastolic BP',
              'CholesterolLDL': 'LDL cholesterol', 'CholesterolHDL': 'HDL cholesterol',
              'FamilyHistoryAlzheimers': 'Family history of Alzheimer’s'}
    return labels.get(feature, re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', feature))


def direction(value):
    return 'positive' if value > 0 else 'negative' if value < 0 else 'neutral'


def local_payload(features, record, values, base, probability, threshold):
    contributions = [dict(feature=f, display_name=display_name(f),
                          feature_value=None if pd.isna(record[f]) else float(record[f]),
                          shap_value=float(v), contribution_percentage_points=float(v*100),
                          direction=direction(v)) for f, v in zip(features, values)]
    contributions.sort(key=lambda item: -abs(item['shap_value']))
    start = float(base); waterfall = []
    for item in contributions:
        end = start + item['shap_value']
        waterfall.append(dict(feature=item['feature'], display_name=item['display_name'],
                              start=start, end=end, contribution=item['shap_value'], direction=item['direction']))
        start = end
    return dict(predicted_class=int(probability >= threshold), positive_probability=float(probability),
                negative_probability=float(1-probability), classification_threshold=threshold,
                base_value=float(base), total_shap_contribution=float(np.sum(values)),
                reconstructed_probability=start, additivity_error=abs(start-float(probability)),
                feature_contributions=contributions,
                top_positive_features=[i for i in contributions if i['shap_value']>0][:5],
                top_negative_features=[i for i in contributions if i['shap_value']<0][:5], waterfall=waterfall)


def save_figure(out, name):
    fig = plt.gcf()
    fig.savefig(out / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(out / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def run_configuration(inference, train, validation, bg_positions, exp_positions, out):
    X_train, y_train, train_ids = train
    X_val, y_val, val_ids = validation
    out.mkdir(parents=True, exist_ok=True)
    figures = out / 'figures'; figures.mkdir(exist_ok=True)
    background = X_train.iloc[bg_positions].reset_index(drop=True)
    records = X_val.iloc[exp_positions].reset_index(drop=True)
    n_features = len(inference.raw_features)
    max_evals = PERMUTATIONS * (2*n_features+1)
    start = time.perf_counter()
    exp, values, bases, p, errors, expected = explain_records(inference, background, records, max_evals)
    elapsed = time.perf_counter()-start
    mean_abs = np.abs(values).mean(axis=0)
    total = mean_abs.sum()
    importance = [dict(feature=f, display_name=display_name(f), mean_abs_shap=float(a),
                       mean_signed_shap=float(s), importance_percentage=float(a/total*100) if total else 0.)
                  for f,a,s in zip(inference.raw_features,mean_abs,values.mean(axis=0))]
    importance.sort(key=lambda item: -item['mean_abs_shap'])
    for rank,item in enumerate(importance,1): item['rank']=rank
    pd.DataFrame(importance).to_csv(out/'global_feature_importance.csv',index=False)
    background.to_csv(out/'shap_background.csv',index=False)
    records.to_csv(out/'explained_original_features.csv',index=False)
    frame = pd.DataFrame(values,columns=inference.raw_features)
    frame.insert(0,'partition_row_index',exp_positions)
    frame.insert(1,'source_row_index',val_ids[exp_positions])
    frame['base_value']=bases; frame['positive_probability']=p; frame['additivity_error']=errors
    frame.to_csv(out/'shap_values.csv',index=False)
    local = []
    for i in range(len(records)):
        payload=local_payload(inference.raw_features, records.iloc[i],values[i],bases[i],p[i],inference.threshold)
        payload.update(sample_index=i, partition_row_index=int(exp_positions[i]),
                       source_row_index=int(val_ids[exp_positions[i]]), actual_class=int(y_val[exp_positions[i]]))
        local.append(payload)
    common = dict(disease='alzheimers', configuration=inference.configuration, model=inference.model_name,
                  model_seed=inference.manifest['seed'], model_version=inference.checkpoint_sha256[:12],
                  checkpoint_sha256=inference.checkpoint_sha256, manifest_sha256=inference.manifest_sha256,
                  explanation_method='SHAP Permutation', feature_space='original_features',
                  output_space='positive_probability', background_samples=len(background), explained_samples=len(records),
                  background_partition='train', explanation_partition='validation', research_only=True,
                  disclaimer=DISCLAIMER)
    save_json(dict(**common, base_value=expected, global_importance=importance, local_explanations=local),out/'shap_explanations.json')
    # Native SHAP plots; original coded categorical values are not ordinal medical severity.
    shap.plots.bar(exp, max_display=15, show=False); save_figure(figures,'global_feature_importance')
    shap.plots.beeswarm(exp, max_display=15, show=False); save_figure(figures,'shap_beeswarm')
    # Pick representative negative/positive and near-threshold examples, without test data.
    chosen=[]
    for idx in [int(np.argmin(p)),int(np.argmax(p)),int(np.argmin(np.abs(p-inference.threshold)))]+list(range(len(p))):
        if idx not in chosen: chosen.append(idx)
        if len(chosen)==3: break
    for j,idx in enumerate(chosen):
        shap.plots.waterfall(exp[idx],max_display=12,show=False); save_figure(figures,f'waterfall_{j}')
    metadata = dict(**common, preprocessor_sha256=inference.manifest['preprocessor_sha256'],
                    selection_bundle_sha256=inference.bundle_sha256,
                    train_sha256=inference.manifest['train_sha256'], validation_sha256=inference.manifest['validation_sha256'],
                    original_train_sha256=inference.config['datasets']['train']['original']['sha256'],
                    original_validation_sha256=inference.config['datasets']['validation']['original']['sha256'],
                    feature_columns=inference.raw_features, seed=SEED, max_evals=max_evals,
                    permutation_budget=PERMUTATIONS, masker='Independent',
                    background_positions=bg_positions.tolist(), explanation_positions=exp_positions.tolist(),
                    background_source_indices=train_ids[bg_positions].tolist(), explanation_source_indices=val_ids[exp_positions].tolist(),
                    waterfall_sample_indices=chosen, baseline_probability=expected, max_additivity_error=float(errors.max()),
                    additivity_tolerance=TOLERANCE, explanation_time_seconds=elapsed, shap_version=version('shap'),
                    torch_version=version('torch'), test_partition_used_for_explanations=False,
                    created_at=datetime.now(timezone.utc).isoformat())
    metadata['files']=[file_info(inference.root,path) for path in sorted(out.rglob('*')) if path.is_file()]
    save_json(metadata,out/'explanation_metadata.json')
    print(f'{inference.configuration}: {n_features} features; max additivity error={errors.max():.3g}',flush=True)
    return metadata


def main(root=ROOT):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite',action='store_true',help='Regenerate explanation outputs only')
    args=parser.parse_args()
    root=Path(root).resolve(); out=root/OUT
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise RuntimeError('Explanation directory not empty. Use --overwrite only to regenerate this phase.')
    torch.set_num_threads(2)
    models={name:FrozenAlzheimersModel(name,root) for name in CONFIGS}
    data={name:{p:models[name].load_original_partition(p) for p in ('train','validation')} for name in CONFIGS}
    for part in ('train','validation'):
        a,b=(data[name][part] for name in CONFIGS)
        np.testing.assert_array_equal(a[1],b[1]); np.testing.assert_array_equal(a[2],b[2])
        pd.testing.assert_frame_equal(a[0][b[0].columns],b[0],check_dtype=False)
    first=CONFIGS[0]
    bg=sample_positions(data[first]['train'][1],BACKGROUND_SAMPLES)
    ex=sample_positions(data[first]['validation'][1],EXPLAINED_SAMPLES)
    # Only remove known outputs after verifying both models and source partitions.
    if args.overwrite and out.exists():
        import shutil
        for name in CONFIGS:
            if (out/name).exists(): shutil.rmtree(out/name)
        (out/'explanations_completed.json').unlink(missing_ok=True)
    metadata={}
    for name in CONFIGS:
        metadata[name]=run_configuration(models[name],data[name]['train'],data[name]['validation'],bg,ex,out/name)
    save_json(dict(status='completed',configurations={name:file_info(root,out/name/'explanation_metadata.json') for name in CONFIGS},
                   test_partition_used_for_explanations=False,research_only=True),out/'explanations_completed.json')
    print('Both SHAP configurations complete. Test datasets not opened.')

if __name__=='__main__': main()
