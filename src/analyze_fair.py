"""Validate complete matched campaigns and save subject-level paired summaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import warnings
import numpy as np
from scipy.stats import t, ttest_rel
from .data_loader import load_dataset
from .fair_experiment import dataset_digest, write_json
from .random_purged_experiment import overlap_edges


def campaign_digest(folder):
    """Hash named campaign files; ignore uncommitted hidden work directories."""
    digest = hashlib.sha256()
    for path in sorted(folder.rglob('*')):
        relative = path.relative_to(folder)
        if path.is_file() and not any(part.startswith('.') for part in relative.parts):
            digest.update(str(relative).encode('utf-8') + b'\0')
            digest.update(path.read_bytes())
    return digest.hexdigest()


def summarize_subjects(values):
    return {'mean': float(np.mean(values)), 'std': float(np.std(values, ddof=1)), 'n_subjects': len(values)}


def compare(a, b, family_size):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b; mean = float(np.mean(d)); std = float(np.std(d, ddof=1))
    margin = float(t.ppf(.975, len(d) - 1) * std / np.sqrt(len(d)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        p = float(ttest_rel(a, b, alternative='two-sided').pvalue)
    return {'mean_difference': mean, 'std_difference': std, 'confidence_95_unadjusted': [mean-margin, mean+margin],
            'p_two_sided': p if math.isfinite(p) else None, 'p_bonferroni': min(1, p*family_size) if math.isfinite(p) else None,
            'n_subjects': len(d), 'subject_differences': d.tolist()}


def validate_metrics(metrics, expected_windows):
    matrix = np.asarray(metrics['confusion_matrix'], dtype=np.int64)
    if matrix.shape != (6, 6) or np.any(matrix < 0) or int(matrix.sum()) != expected_windows:
        raise ValueError('Invalid confusion matrix or test-window count')
    denominator = matrix.sum(axis=1) + matrix.sum(axis=0)
    f1 = np.divide(2 * np.diag(matrix), denominator, out=np.zeros(6), where=denominator != 0).mean()
    if not math.isclose(float(f1), metrics['f1_macro'], abs_tol=1e-12):
        raise ValueError('Stored macro-F1 does not match confusion matrix')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('../UCI HAR Dataset'))
    p.add_argument('--loso',type=Path,required=True);p.add_argument('--random',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    lc=json.loads((args.loso/'config.json').read_text());rc=json.loads((args.random/'config.json').read_text())
    seeds=[11,22,33];subjects=list(range(1,31));models=('logistic','forest','cnn')
    if lc['subjects']!=subjects or lc['seeds']!=seeds or rc['seeds']!=seeds or rc['protocol']!='random_window_purged': raise ValueError('Unexpected subjects, seeds or random protocol')
    if any(lc[k]!=rc[k] for k in ('dataset_sha256','epochs','batch_size')): raise ValueError('Different datasets or CNN training settings')
    for key in ('models.py','preprocessing.py','run_experiment.py','data_loader.py','evaluation.py','fair_experiment.py'):
        if lc['source_sha256'].get(key)!=rc['source_sha256'].get(key): raise ValueError(f'Different source provenance: {key}')
        if hashlib.sha256(Path(__file__).with_name(key).read_bytes()).hexdigest()!=lc['source_sha256'][key]: raise ValueError(f'Current source differs from campaign: {key}')
    if hashlib.sha256(Path(__file__).with_name('random_purged_experiment.py').read_bytes()).hexdigest()!=rc['source_sha256']['random_purged_experiment.py']:raise ValueError('Random split source differs')
    data=load_dataset(args.data)
    if dataset_digest(data)!=lc['dataset_sha256']: raise ValueError('Dataset checksum differs')
    expected={f'subject_{s:02d}_seed_{seed}' for s in subjects for seed in seeds}
    present={q.name for q in args.loso.glob('subject_*') if q.is_dir()}
    if present!=expected: raise ValueError(f'Incomplete LOSO: missing={len(expected-present)} extra={len(present-expected)}')
    loso={};random={}
    for subject in subjects:
        for seed in seeds:
            folder=args.loso/f'subject_{subject:02d}_seed_{seed}'
            row=json.loads((folder/'result.json').read_text());ix=np.load(folder/'indices.npz');calibration=np.load(folder/'calibration_indices.npy')
            if row['subject']!=subject or row['seed']!=seed or row['protocol']!='loso':raise ValueError(f'Fold mismatch: {folder}')
            index_groups=[set(ix[k].tolist()) for k in ('train','validation','test')]
            if any(len(index_groups[i])!=len(ix[k]) for i,k in enumerate(('train','validation','test'))) or any(index_groups[i]&index_groups[j] for i in range(3) for j in range(i+1,3)) or len(set.union(*index_groups))!=len(data.y):raise ValueError(f'Invalid indices: {folder}')
            groups=[set(data.subjects[ix[k]].tolist()) for k in ('train','validation','test')]
            if groups[2]!={subject} or groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2]:raise ValueError(f'Subject overlap: {folder}')
            if not set(calibration).issubset(set(ix['train'])):raise ValueError(f'Calibration leakage: {folder}')
            for metric in row['models'].values():validate_metrics(metric, len(ix['test']))
            for metric in row['quantization'].values():validate_metrics(metric, len(ix['test']))
            for name in ('float32','int8'):
                if (folder/f'{name}.tflite').stat().st_size!=row['quantization'][name]['bytes']:raise ValueError(f'Wrong file size: {folder}')
            loso[subject,seed]=row
    edges=overlap_edges(data.x,data.subjects)
    if len(edges)!=rc['overlap_edges']:raise ValueError('Random overlap graph differs')
    for seed in seeds:
        folder=args.random/f'random_seed_{seed}';row=json.loads((folder/'result.json').read_text());ix=np.load(folder/'indices.npz')
        if row['seed']!=seed or row['protocol']!='random_window_purged':raise ValueError(f'Fold mismatch: {folder}')
        if len(set(ix['train'])&set(ix['test'])) or len(set(ix['train'])&set(ix['validation'])) or len(set(ix['test'])&set(ix['validation'])):raise ValueError('Random indices overlap')
        partitions=np.full(len(data.y),-1,dtype=np.int8)
        for label,name in enumerate(('train','validation','test')):partitions[ix[name]]=label
        a,b=edges[:,0],edges[:,1]
        if np.any((partitions[a]>=0)&(partitions[b]>=0)&(partitions[a]!=partitions[b])):raise ValueError('Overlapping windows cross random partitions')
        if set(data.subjects[ix['test']])!=set(subjects):raise ValueError('Random test misses a subject')
        for metric in row['models'].values():
            validate_metrics(metric, len(ix['test']))
            for subject in subjects:validate_metrics(metric['per_subject'][str(subject)], int(np.sum(data.subjects[ix['test']]==subject)))
        for s in subjects:
            if len(np.unique(data.y[ix['test']][data.subjects[ix['test']]==s]))!=6:raise ValueError(f'Random test missing class for subject {s}, seed {seed}')
        random[seed]=row
    def ls(model):return np.array([statistics.mean(loso[s,seed]['models'][model]['f1_macro'] for seed in seeds) for s in subjects])
    def rs(model):return np.array([statistics.mean(random[seed]['models'][model]['per_subject'][str(s)]['f1_macro'] for seed in seeds) for s in subjects])
    def qs(name):return np.array([statistics.mean(loso[s,seed]['quantization'][name]['f1_macro'] for seed in seeds) for s in subjects])
    result={'scope': '30 LOSO subjects, 3 seeds; random window test is within-subject and purged; comparisons exploratory',
            'seeds':seeds,'n_subjects':30,'dataset_sha256':lc['dataset_sha256'],
            'inputs': {'loso': str(args.loso), 'random': str(args.random)},
            'campaign_sha256': {'loso': campaign_digest(args.loso), 'random': campaign_digest(args.random)},
            'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'training_settings': {'epochs': lc['epochs'], 'batch_size': lc['batch_size'], 'versions': lc['versions']},
            'loso':{m:summarize_subjects(ls(m)) for m in models},
            'random_subject_mean':{m:summarize_subjects(rs(m)) for m in models},
            'random_pooled_seed_mean':{m:{'mean':statistics.mean(random[s]['models'][m]['f1_macro'] for s in seeds),'std':statistics.stdev(random[s]['models'][m]['f1_macro'] for s in seeds),'n_seeds':3} for m in models},
            'random_vs_loso':{m:compare(rs(m),ls(m),3) for m in models},
            'model_comparisons':{f'{a}_minus_{b}':compare(ls(a),ls(b),3) for a,b in (('cnn','logistic'),('cnn','forest'),('forest','logistic'))},
            'quantization':{name:summarize_subjects(qs(name)) for name in ('float32','int8')},
            'int8_minus_float32':compare(qs('int8'),qs('float32'),1),
            'quantization_sizes_bytes':{name:sorted({loso[s,k]['quantization'][name]['bytes'] for s in subjects for k in seeds}) for name in ('float32','int8')},
            'quantization_agreement_mean':{name:statistics.mean(loso[s,k]['quantization'][name]['agreement_with_keras'] for s in subjects for k in seeds) for name in ('float32','int8')},
            'random_counts':{str(seed):random[seed]['counts'] for seed in seeds},
            'limitations':['ICs are unadjusted; Bonferroni p values corrected within each three-model family.', 'LOSO training sets overlap; p values and intervals are exploratory.', 'Random and LOSO use different test windows and training sizes; same subjects in random train and test.', 'Purging prevents detected exact half-window and adjacent same-subject overlaps; unknown recording boundaries and shared preprocessing may still correlate partitions.']}
    args.output.mkdir(parents=True,exist_ok=False);write_json(args.output/'analysis.json',result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
