"""Attribute geometry experiments for the current paper's SigLIP checkpoints."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unicodedata

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASES = {
    'text': 'feature-distance-dataset_gemini-2.5-flash_1000000_nolek_rephrased-in-context',
    'image': 'deepfashion-inshop-image-triplets_hf_20000_disjoint_rephrased-in-context',
}
ROLES = ['baseline', 'mined', 'reweighted']
TITLES = {'baseline': 'SigLIP · random negatives', 'mined': 'SigLIP · GOLD mining',
          'reweighted': 'SigLIP · GOLD mining + reweighting'}
COLORS = ['#c05640', '#267ba5']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def canonical(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def checkpoint(modality, role, seed):
    prefix = {'text': 'text__all-mpnet-base-v2', 'image': 'multimodal__clip-ViT-B-32'}[modality]
    style = 'siglip-v3' if role == 'reweighted' else 'siglip-mined'
    dataset = BASES[modality] + ('_random-rephrased' if role == 'baseline' else '')
    suffix = '__V-80' if role == 'reweighted' else ''
    suffix += f'__seed-{seed}' if seed != 42 else ''
    run = ROOT / 'models' / f'{prefix}__{style}__{dataset}__rephrased{suffix}__note-paper'
    assert (run / 'final').is_dir(), run
    meta = json.loads((run / 'preds/meta.json').read_text())
    assert meta['args']['dataset'].endswith(dataset), meta['args']['dataset']
    assert meta['split'] == 'test'
    return run / 'final'


def prepare(modality, out, n_attributes=8, max_points=1800):
    from datasets import load_from_disk
    from utils.image_split import garment_id, verify_image_splits

    path = ROOT / 'dataset/processed' / BASES[modality]
    ds = load_from_disk(str(path))
    if modality == 'image':
        verify_image_splits(ds)
    fields = ['split', 'positive_example', 'negative_example', 'nl_query', 'rephrased_query']
    allowed = {'validation': set(), 'test': set()}
    train_docs = set()
    queries = {}
    for r in ds.select_columns(fields):
        if r['split'] == 'train':
            train_docs.update((r['positive_example'], r['negative_example']))
        else:
            split = r['split']
            allowed[split].update((r['positive_example'], r['negative_example']))
            key = (r['nl_query'], r['positive_example'])
            value = (split, r['rephrased_query'])
            assert key not in queries or queries[key] == value
            queries[key] = value
    overlap = allowed['validation'] & allowed['test']
    excluded = train_docs | overlap
    for split in allowed:
        allowed[split] -= excluded

    evidence = {entity: {split: defaultdict(lambda: defaultdict(set))
                        for split in allowed} for entity in ['documents', 'queries']}
    metadata = {entity: {} for entity in evidence}

    def add(entity, split, item, group, category, attributes, label):
        key = digest(item)
        metadata[entity][key] = {'id': key, 'input': item, 'group': group, 'category': category}
        for attribute in attributes:
            name = canonical(attribute)
            if name:
                evidence[entity][split][name][key].add(label)

    def ingest(r, positive, negative, pos_group, neg_group, category):
        key = (r['nl_query'], positive)
        if key not in queries:
            return
        split, query = queries[key]
        required = r['selected_pos_features'] + r['selected_common_features']
        forbidden = r['selected_neg_features'] + r['selected_neither_features']
        add('queries', split, query, pos_group, category, required, 1)
        add('queries', split, query, pos_group, category, forbidden, 0)
        for bucket, pos_label, neg_label in [
            ('full_unique_pos_features', 1, 0), ('full_unique_neg_features', 0, 1),
            ('full_common_features', 1, 1), ('full_neither_features', 0, 0),
        ]:
            for item, group, label in [(positive, pos_group, pos_label), (negative, neg_group, neg_label)]:
                if item in allowed[split]:
                    add('documents', split, item, group, category, r[bucket], label)

    if modality == 'text':
        from utils.query_render import parse_query
        for r in ds:
            if r['split'] == 'train' or r['negative_example_source'] == 'random':
                continue
            required, forbidden = parse_query(r['nl_query'])
            for entity, item in [('queries', r['rephrased_query']), ('documents', r['positive_example'])]:
                if entity == 'documents' and item not in allowed[r['split']]:
                    continue
                add(entity, r['split'], item, r['positive_id'], r['item'], required, 1)
                add(entity, r['split'], item, r['positive_id'], r['item'], forbidden, 0)
    else:
        for r in ds:
            if r['split'] != 'train' and r['negative_example_source'] != 'random':
                ingest(r, r['positive_example'], r['negative_example'],
                       garment_id(r['positive_product_id']), garment_id(r['negative_product_id']), r['item'])

    payload = {'modality': modality, 'dataset': str(path.relative_to(ROOT)),
               'dataset_fingerprint': ds._fingerprint, 'entities': {},
               'excluded_cross_split_document_strings': len(overlap), 'selection': 'validation label support only'}
    audit = []
    all_resolved, supports, conflict_counts = {}, {}, {}
    for entity in evidence:
        resolved = {}
        contradictions = 0
        for split, attributes in evidence[entity].items():
            resolved[split] = {}
            for name, items in attributes.items():
                contradictions += sum(len(v) != 1 for v in items.values())
                resolved[split][name] = {k: next(iter(v)) for k, v in items.items() if len(v) == 1}
        support = {}
        for name, items in resolved['validation'].items():
            counts = Counter(items.values())
            if counts[0] >= 15 and counts[1] >= 15:
                support[name] = min(counts[0], counts[1])
        all_resolved[entity], supports[entity], conflict_counts[entity] = resolved, support, contradictions
    common = set(supports['documents']) & set(supports['queries'])
    attributes = sorted(common, key=lambda a: (-min(supports[e][a] for e in supports), a))[:n_attributes]
    assert attributes, (modality, 'no jointly supported attributes')
    for entity in evidence:
        resolved = all_resolved[entity]
        contradictions = conflict_counts[entity]
        payload['entities'][entity] = {'attributes': attributes, 'contradictory_labels_dropped': contradictions}
        for split in allowed:
            keys = sorted({k for a in attributes if a in resolved[split] for k in resolved[split][a]})
            if len(keys) > max_points:
                rng = np.random.default_rng(42)
                keys = sorted(rng.choice(keys, max_points, replace=False))
            labels = [[resolved[split][a][k] if a in resolved[split] and k in resolved[split][a] else -1
                       for a in attributes] for k in keys]
            payload['entities'][entity][split] = {'items': [metadata[entity][k] for k in keys], 'labels': labels}
            y = np.asarray(labels)
            for j, a in enumerate(attributes):
                audit.append({'modality': modality, 'entity': entity, 'split': split, 'attribute': a,
                              'negative': int((y[:, j] == 0).sum()), 'positive': int((y[:, j] == 1).sum()),
                              'unknown': int((y[:, j] < 0).sum())})
        val = payload['entities'][entity]['validation']['items']
        test = payload['entities'][entity]['test']['items']
        assert not ({r['id'] for r in val} & {r['id'] for r in test})
        assert not ({r['group'] for r in val} & {r['group'] for r in test})
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{modality}_data.json').write_text(json.dumps(payload))
    pd.DataFrame(audit).to_csv(output / f'{modality}_label_counts.csv', index=False)
    return payload, pd.DataFrame(audit)


def embedding_file(out, modality, role, seed):
    return Path(out) / 'embeddings' / f'{modality}_{role}_{seed}.npz'


def encode(out, modality, role, seed, device):
    import torch
    from sentence_transformers import SentenceTransformer
    from train import encode_documents

    torch.set_num_threads(4)
    out = Path(out)
    payload = json.loads((out / f'{modality}_data.json').read_text())
    model_path = checkpoint(modality, role, seed)
    stamps = [(str(p.relative_to(model_path)), p.stat().st_size, p.stat().st_mtime_ns)
              for p in sorted(model_path.rglob('*')) if p.is_file()]
    signature = digest({'data': payload, 'model': str(model_path), 'files': stamps, 'version': 1})
    target = embedding_file(out, modality, role, seed)
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        cached = np.load(target)
        if str(cached['signature']) == signature:
            print('cached', target, flush=True)
            return
        old = target.parent / 'old'
        old.mkdir(exist_ok=True)
        target.rename(old / f'{target.stem}_{str(cached["signature"])}.npz')
    model = SentenceTransformer(str(model_path), device=device, trust_remote_code=modality == 'image')
    arrays = {'signature': np.array(signature), 'checkpoint': np.array(str(model_path))}
    for entity, data in payload['entities'].items():
        for split in ['validation', 'test']:
            inputs = [r['input'] for r in data[split]['items']]
            if modality == 'image' and entity == 'documents':
                vectors = encode_documents(model, [str(ROOT / p) for p in inputs], 'multimodal', 64, True)
                vectors = vectors.cpu().numpy()
            else:
                vectors = model.encode(inputs, batch_size=128, convert_to_numpy=True, show_progress_bar=True)
            vectors = vectors.astype(np.float32)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            assert np.isfinite(vectors).all()
            arrays[f'{entity}_{split}'] = vectors
    np.savez_compressed(target, **arrays)
    print('saved', target, flush=True)


def encode_all(out, modalities, seeds, devices):
    out = Path(out).resolve()
    (out / 'logs').mkdir(exist_ok=True)
    jobs = [(m, role) for m in modalities for role in ROLES]
    assert len(devices) >= len(jobs), 'Assign a separate GPU to each model family, or run encode sequentially.'
    def run(job):
        index, (modality, role) = job
        for seed in seeds:
            log = out / 'logs' / f'{modality}_{role}_{seed}.log'
            env = dict(os.environ)
            env.update({'CUDA_VISIBLE_DEVICES': str(devices[index]), 'OMP_NUM_THREADS': '4',
                        'OPENBLAS_NUM_THREADS': '4', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
            with log.open('w') as handle:
                subprocess.run([sys.executable, '-m', 'analysis.cluster_embeddings', 'encode', '--out', str(out),
                                '--modality', modality, '--role', role, '--seed', str(seed), '--device', 'cuda:0'],
                               cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
            print(f'Encoded {modality} / {role} / seed {seed}', flush=True)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(run, enumerate(jobs)))


def neighbor_auc(x, y, groups, k=15):
    from sklearn.metrics import roc_auc_score
    scores = x @ x.T
    same = np.asarray(groups)[:, None] == np.asarray(groups)[None, :]
    scores[same] = -np.inf
    count = min(k, int((~same).sum(axis=1).min()))
    assert count > 0
    nearest = np.argpartition(scores, -count, axis=1)[:, -count:]
    return roc_auc_score(y, y[nearest].mean(axis=1))


def measure(out, modality, seeds):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, silhouette_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    out = Path(out)
    payload = json.loads((out / f'{modality}_data.json').read_text())
    rows, probe_coords = [], {}
    with threadpool_limits(limits=4):
        for role in ROLES:
            for seed in seeds:
                emb = np.load(embedding_file(out, modality, role, seed))
                for entity, data in payload['entities'].items():
                    xv, xt = emb[f'{entity}_validation'], emb[f'{entity}_test']
                    yv, yt = np.array(data['validation']['labels']), np.array(data['test']['labels'])
                    groups = np.array([r['group'] for r in data['test']['items']])
                    categories = np.array([r['category'] for r in data['test']['items']])
                    for j, attribute in enumerate(data['attributes']):
                        mv, mt = yv[:, j] >= 0, yt[:, j] >= 0
                        if min(Counter(yt[mt, j])[0], Counter(yt[mt, j])[1]) < 5:
                            continue
                        probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))
                        probe.fit(xv[mv], yv[mv, j])
                        predictions = probe.decision_function(xt[mt])
                        x, y = xt[mt], yt[mt, j]
                        row = {'modality': modality, 'entity': entity, 'role': role, 'seed': seed,
                               'attribute': attribute, 'n_test': len(y), 'probe_auc': roc_auc_score(y, predictions),
                               'neighbor_auc': neighbor_auc(x, y, groups[mt]),
                               'silhouette_cosine': silhouette_score(x, y, metric='cosine')}
                        category_scores = []
                        for category in sorted(set(categories[mt])):
                            mask = categories[mt] == category
                            counts = Counter(y[mask])
                            if min(counts[0], counts[1]) >= 5:
                                category_scores.append(roc_auc_score(y[mask], predictions[mask]))
                        row['within_category_auc'] = float(np.mean(category_scores)) if category_scores else np.nan
                        row['n_supported_categories'] = len(category_scores)
                        rows.append(row)
                        if seed == 42:
                            direction = probe[-1].coef_[0] / probe[0].scale_
                            direction /= np.linalg.norm(direction)
                            center = xv[mv].mean(axis=0)
                            residual_val = xv[mv] - center
                            residual_val -= (residual_val @ direction)[:, None] * direction
                            residual_test = xt[mt] - center
                            residual_test -= (residual_test @ direction)[:, None] * direction
                            pca = PCA(n_components=1, random_state=42).fit(residual_val)
                            probe_coords[f'{entity}_{role}_{j}'] = np.column_stack([predictions, pca.transform(residual_test)[:, 0]])
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f'{modality}_metrics.csv', index=False)
    np.savez_compressed(out / f'{modality}_probe_coordinates.npz', **probe_coords)
    return frame


def project(out, modality):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE, SpectralEmbedding, trustworthiness
    from threadpoolctl import threadpool_limits

    out = Path(out)
    payload = json.loads((out / f'{modality}_data.json').read_text())
    coords, rows = {}, []
    with threadpool_limits(limits=4):
        for entity, data in payload['entities'].items():
            for role in ROLES:
                x = np.load(embedding_file(out, modality, role, 42))[f'{entity}_test']
                methods = {'PCA': PCA(n_components=2, random_state=42),
                           'tSNE_p15': TSNE(n_components=2, perplexity=15, metric='cosine', init='random', random_state=42, max_iter=1000),
                           'tSNE_p40': TSNE(n_components=2, perplexity=40, metric='cosine', init='random', random_state=42, max_iter=1000),
                           'tSNE_p40_seed7': TSNE(n_components=2, perplexity=40, metric='cosine', init='random', random_state=7, max_iter=1000),
                           'Spectral_k30': SpectralEmbedding(n_components=2, n_neighbors=30, random_state=42)}
                for method, reducer in methods.items():
                    z = reducer.fit_transform(x)
                    coords[f'{entity}_{role}_{method}'] = z
                    row = {'modality': modality, 'entity': entity, 'role': role, 'method': method,
                           'trustworthiness_k15': trustworthiness(x, z, n_neighbors=15, metric='cosine')}
                    if method == 'PCA':
                        row['variance_explained'] = reducer.explained_variance_ratio_.sum()
                    rows.append(row)
                    print('Projected', modality, entity, role, method, flush=True)
    np.savez_compressed(out / f'{modality}_coordinates.npz', **coords)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f'{modality}_projection_quality.csv', index=False)
    return frame


def scatter_panels(out, modality, entity, method, n_show=4):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out = Path(out)
    data = json.loads((out / f'{modality}_data.json').read_text())['entities'][entity]
    y = np.array(data['test']['labels'])
    metrics = pd.read_csv(out / f'{modality}_metrics.csv')
    supervised = method == 'Attribute_probe'
    filename = f'{modality}_probe_coordinates.npz' if supervised else f'{modality}_coordinates.npz'
    coords = np.load(out / filename)
    attributes = data['attributes'][:n_show]
    fig, axes = plt.subplots(len(attributes), 3, figsize=(13, 3.25 * len(attributes)), squeeze=False)
    for j, attribute in enumerate(attributes):
        mask = y[:, j] >= 0
        labels = y[mask, j]
        for col, role in enumerate(ROLES):
            ax = axes[j, col]
            key = f'{entity}_{role}_{j}' if supervised else f'{entity}_{role}_{method}'
            if key not in coords:
                ax.text(.5, .5, 'Insufficient labeled test support', ha='center', transform=ax.transAxes)
                continue
            z = coords[key] if supervised else coords[key][mask]
            for label in [0, 1]:
                m = labels == label
                ax.scatter(z[m, 0], z[m, 1], s=12, alpha=.6, color=COLORS[label], linewidths=0, rasterized=True)
            metric = metrics[(metrics.entity == entity) & (metrics.attribute == attribute) &
                             (metrics.role == role) & (metrics.seed == 42)]
            score = float(metric.iloc[0].probe_auc) if len(metric) else np.nan
            ax.set_title(f'{TITLES[role]}\nProbe test AUC {score:.3f}', fontsize=10)
            ax.set_xlabel('Validation-trained attribute logit' if supervised else 'Dimension 1')
            ax.set_ylabel((attribute + '\n' if col == 0 else '') + ('Residual PC1' if supervised else 'Dimension 2'))
            if supervised:
                ax.axvline(0, color='0.6', linestyle=':', linewidth=.8)
            ax.spines[['top', 'right']].set_visible(False)
    meanings = ['Absent', 'Present'] if entity == 'documents' else ['Forbidden', 'Required']
    handles = [Line2D([], [], marker='o', linestyle='', color=c, label=l) for c, l in zip(COLORS, meanings)]
    fig.legend(handles=handles, loc='upper right', ncol=2)
    fig.suptitle(f'{modality.title()} {entity} · {method} · same held-out points, training seed 42', y=1.005)
    fig.tight_layout()
    stem = out / 'figs' / f'{modality}_{entity}_{method}'
    stem.parent.mkdir(exist_ok=True)
    fig.savefig(stem.with_suffix('.png'), dpi=145, bbox_inches='tight')
    fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
    return fig


def summary_plot(out, modality):
    import matplotlib.pyplot as plt
    out = Path(out)
    df = pd.read_csv(out / f'{modality}_metrics.csv')
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for i, entity in enumerate(['documents', 'queries']):
        for j, metric in enumerate(['probe_auc', 'neighbor_auc', 'silhouette_cosine']):
            ax = axes[i, j]
            subset = df[df.entity == entity]
            for k, role in enumerate(ROLES):
                values = subset[subset.role == role].groupby('seed')[metric].mean()
                ax.scatter(np.full(len(values), k), values, color='#267ba5', s=35, zorder=3)
                ax.bar(k, values.mean(), color='#a7c9dc', alpha=.5)
            ax.set_xticks(range(3), ['Random', 'Mined', 'Reweighted'])
            ax.set_title(f'{entity.title()} · {metric.replace("_", " ")}')
            ax.axhline(0 if metric == 'silhouette_cosine' else .5, color='0.5', linestyle=':')
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'{modality.title()} · original embedding space\nDots: checkpoint seeds; bars: mean across validation-selected attributes')
    fig.tight_layout()
    (out / 'figs').mkdir(exist_ok=True)
    for extension in ['pdf', 'png']:
        fig.savefig(out / 'figs' / f'{modality}_metric_summary.{extension}', dpi=145, bbox_inches='tight')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['encode'])
    parser.add_argument('--out', required=True)
    parser.add_argument('--modality', choices=['text', 'image'], required=True)
    parser.add_argument('--role', choices=ROLES, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', required=True)
    args = parser.parse_args()
    encode(args.out, args.modality, args.role, args.seed, args.device)


if __name__ == '__main__':
    main()
