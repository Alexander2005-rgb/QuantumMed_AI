"""Verify explanation hashes, source rows and SHAP additivity without test data."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.explainability.alzheimers.frozen_model import FrozenAlzheimersModel,CONFIGS,checked,read_json
from backend.explainability.alzheimers.explain_final_model import OUT,BACKGROUND_SAMPLES,EXPLAINED_SAMPLES,PERMUTATIONS,TOLERANCE,sample_positions

def require(condition,message):
    if not condition: raise RuntimeError(message)

def verify_configuration(inference,directory,m):
    features=inference.raw_features
    require(m['configuration']==inference.configuration and m['model']==inference.model_name
            and m['checkpoint_sha256']==inference.checkpoint_sha256 and m['manifest_sha256']==inference.manifest_sha256
            and m['selection_bundle_sha256']==inference.bundle_sha256 and m['preprocessor_sha256']==inference.manifest['preprocessor_sha256']
            and m['feature_columns']==features and m['background_partition']=='train' and m['explanation_partition']=='validation'
            and m['test_partition_used_for_explanations'] is False and m['max_evals']==PERMUTATIONS*(2*len(features)+1),'Provenance mismatch')
    paths={checked(inference.root,item) for item in m['files']}
    expected={'shap_background.csv','explained_original_features.csv','shap_values.csv','global_feature_importance.csv','shap_explanations.json'}
    expected|={f'figures/{name}.{ext}' for name in ['global_feature_importance','shap_beeswarm','waterfall_0','waterfall_1','waterfall_2'] for ext in ['png','svg']}
    require(paths=={directory/name for name in expected},'Missing or unexpected output files')
    train,yt,ti=inference.load_original_partition('train'); val,yv,vi=inference.load_original_partition('validation')
    bg=sample_positions(yt,BACKGROUND_SAMPLES); ex=sample_positions(yv,EXPLAINED_SAMPLES)
    np.testing.assert_array_equal(bg,m['background_positions']); np.testing.assert_array_equal(ex,m['explanation_positions'])
    np.testing.assert_array_equal(ti[bg],m['background_source_indices']); np.testing.assert_array_equal(vi[ex],m['explanation_source_indices'])
    background=pd.read_csv(directory/'shap_background.csv',float_precision='round_trip')
    records=pd.read_csv(directory/'explained_original_features.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(background,train.iloc[bg].reset_index(drop=True),check_dtype=False)
    pd.testing.assert_frame_equal(records,val.iloc[ex].reset_index(drop=True),check_dtype=False)
    frame=pd.read_csv(directory/'shap_values.csv')
    require(frame.columns.tolist()==['partition_row_index','source_row_index']+features+['base_value','positive_probability','additivity_error'],'SHAP CSV schema mismatch')
    np.testing.assert_array_equal(frame.partition_row_index,ex); np.testing.assert_array_equal(frame.source_row_index,vi[ex])
    values=frame[features].to_numpy(); p=inference.predict_proba(records); base=float(inference.predict_proba(background).mean())
    require(np.isfinite(values).all(),'Nonfinite attribution')
    np.testing.assert_allclose(frame.positive_probability,p,atol=TOLERANCE,rtol=0)
    np.testing.assert_allclose(frame.base_value,base,atol=TOLERANCE,rtol=0)
    error=np.abs(frame.base_value.to_numpy()+values.sum(axis=1)-p)
    require(error.max()<=TOLERANCE,'Additivity failure')
    np.testing.assert_allclose(frame.additivity_error,error,atol=TOLERANCE,rtol=0)
    np.testing.assert_allclose(m['baseline_probability'],base,atol=TOLERANCE,rtol=0)
    np.testing.assert_allclose(m['max_additivity_error'],error.max(),atol=TOLERANCE,rtol=0)
    payload=read_json(directory/'shap_explanations.json')
    require(payload['checkpoint_sha256']==inference.checkpoint_sha256 and payload['configuration']==inference.configuration and payload['manifest_sha256']==inference.manifest_sha256 and payload['output_space']=='positive_probability' and payload['feature_space']=='original_features' and len(payload['local_explanations'])==len(records),'JSON provenance/count mismatch')
    imp=pd.read_csv(directory/'global_feature_importance.csv'); gj={r['feature']:r for r in payload['global_importance']}
    require(len(imp)==len(features) and imp.feature.is_unique and set(imp.feature)==set(features)==set(gj),'Global feature mismatch')
    np.testing.assert_array_equal(imp['rank'],np.arange(1,len(features)+1))
    require(np.all(np.diff(imp.mean_abs_shap)<=1e-12),'Importance rank mismatch')
    mean_abs=np.abs(values).mean(axis=0); total=mean_abs.sum()
    for j,f in enumerate(features):
        row=imp.set_index('feature').loc[f]
        for key,actual in [('mean_abs_shap',mean_abs[j]),('mean_signed_shap',values[:,j].mean()),('importance_percentage',mean_abs[j]/total*100 if total else 0.)]:
            np.testing.assert_allclose([row[key],gj[f][key]],actual,atol=1e-8,rtol=1e-7)
    for i,row in enumerate(payload['local_explanations']):
        require(row['sample_index']==i and row['partition_row_index']==int(ex[i]) and row['source_row_index']==int(vi[ex[i]]) and row['actual_class']==int(yv[ex[i]]) and row['predicted_class']==int(p[i]>=inference.threshold) and row['classification_threshold']==inference.threshold,'Local record alignment mismatch')
        c={item['feature']:item for item in row['feature_contributions']}
        require(set(c)==set(features) and len(row['feature_contributions'])==len(features),'Local feature mismatch')
        np.testing.assert_allclose([c[f]['shap_value'] for f in features],values[i],atol=1e-9,rtol=1e-7)
        for f in features:
            raw=records.iloc[i][f]; item=c[f]
            if pd.isna(raw): require(item['feature_value'] is None,'Missing value mismatch')
            else: np.testing.assert_allclose(item['feature_value'],raw,atol=1e-9,rtol=1e-7)
            np.testing.assert_allclose(item['contribution_percentage_points'],100*item['shap_value'],atol=1e-9,rtol=1e-7)
        np.testing.assert_allclose([row['positive_probability'],row['reconstructed_probability']],p[i],atol=TOLERANCE,rtol=0)
        np.testing.assert_allclose(row['base_value'],base,atol=TOLERANCE,rtol=0)
        require(len(row['waterfall'])==len(features),'Waterfall length mismatch')
        current=row['base_value']; seen=[]
        for item in row['waterfall']:
            seen.append(item['feature']); np.testing.assert_allclose(item['start'],current,atol=1e-9,rtol=0)
            np.testing.assert_allclose(item['contribution'],c[item['feature']]['shap_value'],atol=1e-9,rtol=0)
            current+=item['contribution']; np.testing.assert_allclose(item['end'],current,atol=1e-9,rtol=0)
        require(len(set(seen))==len(features),'Duplicate waterfall features')
        np.testing.assert_allclose(current,p[i],atol=TOLERANCE,rtol=0)
    print(f'{inference.configuration}: {len(features)} features, {len(records)} explanations, max error={error.max():.3g} — PASS')
    return m

def main(root=ROOT):
    root=Path(root).resolve(); out=root/OUT; marker=read_json(out/'explanations_completed.json')
    require(marker['status']=='completed' and marker['test_partition_used_for_explanations'] is False and set(marker['configurations'])==set(CONFIGS),'Incomplete explanation run')
    torch.set_num_threads(2); verified=[]
    for name in CONFIGS:
        path=checked(root,marker['configurations'][name]); require(path==out/name/'explanation_metadata.json','Metadata path mismatch')
        verified.append(verify_configuration(FrozenAlzheimersModel(name,root),path.parent,read_json(path)))
    for key in ['background_positions','explanation_positions','background_source_indices','explanation_source_indices']:
        require(verified[0][key]==verified[1][key],'Configurations not matched')
    print('Both explanation configurations verified. No test datasets opened.')

if __name__=='__main__': main()
