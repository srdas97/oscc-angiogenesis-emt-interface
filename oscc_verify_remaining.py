#!/usr/bin/env python3
"""Read-only OSCC Methods audit; Python 3.9+, standard library only.

Does not import project code, execute analyses, edit inputs, or infer tissue
types from identifier suffixes. Run on the project filesystem, not an archive.
Exit 0 = collection completed (NOT scientific verification); 2 = partial/errors.
"""
import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import zipfile

csv.field_size_limit(20_000_000)
CORE = {'OSMR', 'MICAL2', 'LHFPL2'}
TOPICS = {
    'candidate_308': r'multiomics_TME_robust|High_multiomics_support|TME_adjusted_FDR|Residual_Interface_rho|\b308\b',
    'cohort_selection': r'oral.cavity|oral.tongue|buccal|alveolar|floor.of.mouth|sample.type|primary.tumor|HPV|histolog',
    'preprocessing': r'log2|log1p|normalize|normalise|quantile|ComBat|RMA|TPM|FPKM|duplicate|groupby|probe|promoter|TSS1500|TSS200',
    'references_versions': r'miRTarBase|miRBase|GSE\d+|GPL\d+|MSigDB|KEGG|release|sessionInfo|pip freeze|conda env|download|sha256',
    'ranking_scoring': r'def rank_score|ddof|Interface|Integrated_rank|percentile|rank\(|bootstrap|SeedSequence|random_state',
    'panel_provenance': r'FINAL_V7|VISUAL_POLISH|manifest|source_path|read_csv|read_table|to_csv|git.commit',
}
PATTERNS = {k: re.compile(v, re.I) for k, v in TOPICS.items()}
EXCLUDE = {'env', 'envs', 'venv', 'venvs', 'site-packages', '__pycache__', 'node_modules', 'miniconda3', 'anaconda3'}
TEXT_EXT = {'.py', '.r', '.sh', '.json', '.yaml', '.yml', '.toml', '.md', '.txt', '.log', '.out', '.sbatch'}
SECRET = re.compile(r'password|secret|access.token|api.key|authorization|private.key', re.I)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + '\n')


def write_csv(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def open_text(path):
    return gzip.open(path, 'rt', encoding='utf-8-sig', errors='replace', newline='') if path.suffix == '.gz' else path.open(encoding='utf-8-sig', errors='replace', newline='')


def reader(path, f):
    return csv.reader(f, delimiter='\t' if '.tsv' in path.name or '.tab' in path.name else ',')


def finite(s):
    try:
        return math.isfinite(float(s))
    except (ValueError, TypeError):
        return False


def matrix_qc(path):
    """Stream gene-by-sample inputs; never load a full matrix into memory."""
    with open_text(path) as f:
        r = reader(path, f)
        header = next(r)
        samples = header[1:]
        if not samples:
            raise ValueError('No sample columns')
        genes = collections.Counter()
        core = {}
        missing = [0] * len(samples)
        nrows = bad = nonfinite = zeros = 0
        lo, hi = math.inf, -math.inf
        for row in r:
            if not row:
                continue
            nrows += 1
            if len(row) != len(header):
                bad += 1
                continue
            gene = row[0].strip().upper()
            genes[gene] += 1
            values = row[1:]
            if gene in CORE:
                core.setdefault(gene, []).append([i for i, v in enumerate(values) if finite(v)])
            for i, v in enumerate(values):
                if finite(v):
                    x = float(v)
                    lo, hi = min(lo, x), max(hi, x)
                    zeros += x == 0
                else:
                    nonfinite += 1
                    missing[i] += 1
    return {'path': str(path), 'assumed_orientation': 'gene_by_sample',
            'orientation_check': 'Check signature/core gene matches and header; no automatic transposition',
            'rows': nrows, 'sample_columns': len(samples), 'unique_sample_labels': len(set(samples)),
            'duplicate_sample_labels': [s for s, n in collections.Counter(samples).items() if n > 1],
            'duplicate_gene_labels': sum(n > 1 for n in genes.values()),
            'malformed_rows': bad, 'nonfinite_or_nonnumeric_cells': nonfinite, 'zero_cells': zeros,
            'numeric_min': lo if math.isfinite(lo) else None, 'numeric_max': hi if math.isfinite(hi) else None,
            'units': 'UNRESOLVED: values/ranges cannot establish units or historical normalization',
            'samples': samples, 'missing_per_sample': missing, 'core_finite_positions': core}


def metadata(path):
    """Retain only identifiers and cohort-relevant fields, preserving duplicate headers."""
    with open_text(path) as f:
        r = reader(path, f)
        h = next(r)
        keep = [i for i, name in enumerate(h) if re.search(
            r'(^|[ _])(patient|sample|case|participant|submitter|specimen)([ _]?id|[ _]?barcode|$)|^bcr_patient_barcode$|'
            r'tumor.site|anatomic|primary.site|tissue|sample.type|type.of.analyzed.samples|histolog|hpv', name, re.I)]
        names = {i: f'{h[i]} [column {i+1}]' for i in keep}
        rows = [{names[i]: row[i].strip() if i < len(row) else '' for i in keep} for row in r if row]
    return {'source': str(path), 'original_columns': h,
            'selected_columns': list(names.values()), 'rows': rows}


def cptac_matches(qc, meta):
    """Exact labels only: patient-level matches do NOT establish specimen type."""
    fields = meta['selected_columns']
    idfields = [k for k in fields if re.search(r'patient|sample|case|participant|submitter|specimen|barcode', k, re.I)
                and not re.search(r'type.of.analyzed|sample.type', k, re.I)]
    out = []
    for sample in qc['samples']:
        matches = [(i, k) for i, row in enumerate(meta['rows']) for k in idfields if row[k] == sample]
        idx = sorted({i for i, k in matches})
        out.append({'expression_sample': sample, 'matched_metadata_rows': len(idx),
                    'matched_fields': '; '.join(sorted({k for i, k in matches})),
                    'status': 'UNMATCHED' if not idx else ('AMBIGUOUS' if len(idx) > 1 else 'EXACT_ID_MATCH_ONLY'),
                    'metadata': json.dumps([meta['rows'][i] for i in idx]),
                    'interpretation': 'Exact patient match is not proof of tissue type; no suffix stripping performed'})
    return out


def gene_set(path):
    with open_text(path) as f:
        r = csv.DictReader(f)
        fields = r.fieldnames or []
        col = next((c for c in fields if c.lower() in {'gene', 'gene_symbol', 'symbol'}), None)
        if col is None:
            raise ValueError('No explicit gene-symbol column; requires manual review')
        vals = [row[col].strip().upper() for row in r if row.get(col)]
    return {'rows': len(vals), 'unique_genes': len(set(vals)), 'duplicates': len(vals)-len(set(vals)), 'genes': sorted(set(vals))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=Path('config/oscc_upgrade_config.json'))
    ap.add_argument('--max-source-mb', type=float, default=4)
    ap.add_argument('--max-evidence-mb', type=float, default=30)
    ap.add_argument('--max-hash-mb', type=float, default=64,
                    help='Files above this size are inventoried but not hashed; increase to hash large raw files')
    args = ap.parse_args()
    root = args.project.resolve()
    if not root.is_dir():
        ap.error('Project directory does not exist')
    config_path = args.config if args.config.is_absolute() else root / args.config
    if not config_path.is_file():
        ap.error('Config not found: ' + str(config_path))
    cfg = json.loads(config_path.read_text())
    oldroot = Path(cfg.get('project_root', str(root)))
    out = root / ('METHODS_TARGETED_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir()
    issues, inventory, checks = [], [], []

    def resolve(value):
        p = Path(value)
        if p.is_absolute():
            try:
                p = root / p.relative_to(oldroot)
            except ValueError:
                pass
        else:
            p = root / p
        p = p.resolve()
        if not p.is_relative_to(root):
            raise ValueError('Configured path outside project: ' + str(p))
        return p

    def record(p):
        st = p.stat()
        info = {'path': str(p.relative_to(root)), 'bytes': st.st_size,
                'modified_utc': dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat(),
                'sha256': '', 'hash_status': 'SKIPPED_SIZE'}
        if st.st_size <= args.max_hash_mb * 1024**2:
            h = hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1024**2), b''):
                    h.update(chunk)
            info.update(sha256=h.hexdigest(), hash_status='HASHED_CURRENT_FILE')
        inventory.append(info)

    matrices, metas = {}, {}
    for key in ['cptac_expression', 'cptac_proteomics', 'tcga_expression', 'cptac_clinical', 'tcga_clinical']:
        print('Checking', key, flush=True)
        try:
            if not cfg.get(key):
                raise ValueError('Not configured')
            p = resolve(cfg[key])
            record(p)
            if key.endswith('clinical'):
                metas[key] = metadata(p)
                dump(out / (key + '_selected_metadata.json'), metas[key])
            else:
                matrices[key] = matrix_qc(p)
                dump(out / (key + '_qc.json'), matrices[key])
                checks.append({'check': key, 'status': 'INSPECTED', 'detail': f"{matrices[key]['sample_columns']} profile columns; orientation requires review"})
                if matrices[key]['malformed_rows']:
                    issues.append({'stage': key, 'error': 'Malformed rows excluded from numeric QC'})
        except Exception as e:
            issues.append({'stage': key, 'error': str(e)})

    if 'cptac_expression' in matrices and 'cptac_clinical' in metas:
        rows = cptac_matches(matrices['cptac_expression'], metas['cptac_clinical'])
        write_csv(out/'CPTAC_EXACT_ID_MATCHES.csv', rows,
                  ['expression_sample', 'matched_metadata_rows', 'matched_fields', 'status', 'metadata', 'interpretation'])
        dump(out/'CPTAC_MATCH_COUNTS.json', dict(collections.Counter(r['status'] for r in rows)))

    if {'cptac_expression', 'cptac_proteomics'} <= matrices.keys():
        rna, protein = matrices['cptac_expression'], matrices['cptac_proteomics']
        pairs = []
        for gene in sorted(CORE):
            rr, pp = rna['core_finite_positions'].get(gene, []), protein['core_finite_positions'].get(gene, [])
            valid = len(rr) == len(pp) == 1 and not rna['duplicate_sample_labels'] and not protein['duplicate_sample_labels']
            rs = {rna['samples'][i] for i in rr[0]} if valid else set()
            ps = {protein['samples'][i] for i in pp[0]} if valid else set()
            pairs.append({'gene': gene, 'status': 'EXACT_LABEL_FINITE_PAIR_COUNT' if valid else 'UNRESOLVED_MISSING_OR_DUPLICATE_LABELS',
                          'rna_protein_pairs': len(rs & ps) if valid else None,
                          'note': 'No score recomputation; not a verified protein-Interface count or historical panel reproduction'})
        dump(out/'CPTAC_CORE_COMPLETE_CASE_COUNTS.json', pairs)

    sets = {}
    for label, rel in [('bridge', 'tables/paper1_nature/bridge_genes_strict.csv'),
                       ('pre_external', 'tables/paper1_nature/multiomics_TME_robust_candidates.csv'),
                       ('final', cfg.get('frozen_146', ''))]:
        try:
            if not rel:
                raise ValueError('Not configured')
            p = resolve(rel)
            record(p)
            sets[label] = gene_set(p)
        except Exception as e:
            issues.append({'stage': label, 'error': str(e)})
    dump(out/'CANDIDATE_SETS.json', sets)
    for a, b in [('pre_external', 'bridge'), ('final', 'pre_external')]:
        if a in sets and b in sets:
            diff = sorted(set(sets[a]['genes']) - set(sets[b]['genes']))
            checks.append({'check': a + '_subset_of_' + b, 'status': 'PASS' if not diff else 'MISMATCH',
                          'detail': json.dumps({'outside_parent': diff, 'note': 'Membership only; does not establish historical filtering rule'})})

    try:
        p = root/'tables/paper1_nature/program_scores.csv'
        record(p)
        with p.open(newline='') as f:
            r = csv.reader(f)
            next(r)
            ids = [row[0].strip() for row in r if row]
        valid = [s for s in ids if re.match(r'^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-|$)', s)]
        patients = collections.Counter(s[:12] for s in valid)
        dump(out/'TCGA_SCORE_PATIENT_QC.json', {
            'score_rows': len(ids), 'valid_tcga_labels': len(valid), 'unique_patients': len(patients),
            'repeated_patient_prefixes': {s:n for s,n in patients.items() if n > 1},
            'specimen_type_codes_when_present': dict(collections.Counter(s[13:15] for s in valid if len(s)>=15)),
            'note': 'Patient uniqueness and barcode codes do not establish oral-site eligibility'})
    except Exception as e:
        issues.append({'stage': 'tcga_score_patients', 'error': str(e)})

    if cfg.get('estimate_scores'):
        try:
            p = resolve(cfg['estimate_scores'])
            record(p)
            with p.open(newline='') as f:
                r = csv.DictReader(f)
                vals = [float(row['ESTIMATEScore']) for row in r if finite(row.get('ESTIMATEScore'))]
            derived = [math.cos(0.6049872018 + 0.0001467884*x) for x in vals]
            dump(out/'ESTIMATE_PURITY_CLIPPING_QC.json', {
                'finite_input_rows': len(vals), 'derived_values_below_zero': sum(x<0 for x in derived),
                'derived_values_above_one': sum(x>1 for x in derived),
                'note': 'Current table and documented cosine formula only; does not establish historical package or execution'})
        except Exception as e:
            issues.append({'stage': 'estimate_purity', 'error': str(e)})

    # Search bounded text evidence across scripts/configs/logs/manifests, not data matrices.
    print('Collecting source and provenance excerpts', flush=True)
    evidence_bytes = 0
    hits = collections.Counter()
    skips = []
    with (out/'SOURCE_EVIDENCE.jsonl').open('w') as evidence:
        for base, dirs, files in os.walk(root, followlinks=False):
            priority = {'src': 0, 'scripts': 1, 'config': 2, 'logs': 3, 'github_release': 4, 'results': 5}
            dirs[:] = sorted((d for d in dirs if not d.startswith('.') and d not in EXCLUDE
                             and not d.startswith(('METHODS_', 'OSCC_METHODS_')) and not (Path(base)/d).is_symlink()),
                             key=lambda d: (priority.get(d, 6), d))
            for name in sorted(files):
                p = Path(base)/name
                if p.is_symlink() or p.resolve() == Path(__file__).resolve() or p.suffix.lower() not in TEXT_EXT:
                    continue
                rel = str(p.relative_to(root))
                if SECRET.search(name):
                    skips.append({'path': rel, 'reason': 'credential-like filename'})
                    continue
                try:
                    if p.stat().st_size > args.max_source_mb * 1024**2:
                        skips.append({'path': rel, 'reason': 'source size cap'})
                        continue
                    lines = p.read_text(errors='replace').splitlines()
                    local_hits = 0
                    for i, line in enumerate(lines):
                        topics = [k for k, pat in PATTERNS.items() if pat.search(line)]
                        if not topics:
                            continue
                        if local_hits >= 80:
                            skips.append({'path': rel, 'reason': '80 excerpt cap; further hits not collected'})
                            break
                        context = [{'line': j+1, 'text': '[REDACTED credential-like line]' if SECRET.search(lines[j]) else lines[j][:1600]}
                                   for j in range(max(0, i-3), min(len(lines), i+5))]
                        item = {'source': rel, 'match_line': i+1, 'topics': topics, 'context': context,
                                'evidence_level': 'static file content; historical execution not established'}
                        encoded = json.dumps(item) + '\n'
                        if evidence_bytes + len(encoded.encode()) > args.max_evidence_mb * 1024**2:
                            skips.append({'path': rel, 'reason': 'total evidence cap'})
                            break
                        evidence.write(encoded)
                        evidence_bytes += len(encoded.encode())
                        hits.update(topics)
                        local_hits += 1
                    if local_hits:
                        record(p)
                except Exception as e:
                    issues.append({'stage': rel, 'error': str(e)})

    # List raw/reference inputs without copying large matrices or patient records.
    for sub in ['data_raw', 'references', 'reference', 'annotations']:
        start = root/sub
        if not start.exists():
            continue
        for base, dirs, files in os.walk(start, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith('.') and not (Path(base)/d).is_symlink()]
            for name in files:
                p = Path(base)/name
                if p.is_symlink() or SECRET.search(name):
                    continue
                try:
                    record(p)
                except Exception as e:
                    issues.append({'stage': str(p), 'error': str(e)})

    write_csv(out/'INPUT_AND_SOURCE_MANIFEST.csv', inventory, ['path', 'bytes', 'modified_utc', 'sha256', 'hash_status'])
    write_csv(out/'CHECKS.csv', checks, ['check', 'status', 'detail'])
    dump(out/'ISSUES.json', issues)
    dump(out/'SKIPPED_EVIDENCE.json', skips)
    dump(out/'RUN_METADATA.json', {'command': sys.argv, 'python': sys.version, 'config': str(config_path),
                                  'time_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'source_topic_hits': hits,
                                  'environment_note': 'Collector runtime only, not historical analysis environment'})
    report = '''# Targeted Methods verification

Collection completion does not mean the Methods are fully verified.

## Read these outputs first
- CHECKS.csv: matrix inspection and candidate-set membership checks.
- CPTAC_EXACT_ID_MATCHES.csv: exact ID matches; unmatched/ambiguous profiles need a specimen manifest.
- CPTAC_CORE_COMPLETE_CASE_COUNTS.json: finite RNA/protein pairs by exact labels only.
- SOURCE_EVIDENCE.jsonl: source lines for selection, preprocessing, equations, releases, and figure provenance.
- INPUT_AND_SOURCE_MANIFEST.csv: current input hashes, sizes, dates; skipped hashes are explicit.
- ISSUES.json and SKIPPED_EVIDENCE.json: failures and limits that affect completeness.

## Questions still requiring evidence review
1. CPTAC: establish tumor/normal status, anatomical site, unique patient count, and repeated specimens using a specimen-level manifest. Patient metadata and identifier suffixes alone are insufficient. Reproduce tumor-only correlations separately if needed.
2. Candidate flow: locate the executed producer and exact filter for 2,396 -> 308 -> 146. A count match or subset relation does not verify the selection formula.
3. TCGA inclusion: reconcile oral-site codes, histology, sample type and patient deduplication with the original eligibility script and clinical metadata.
4. Preprocessing: establish units, normalization, missing-data rules, probe/gene aggregation, genome/annotation versions and input releases for each assay.
5. Scores: reproduce raw rank scores and establish averaging-before-standardization, ddof and the unsigned EMT definition. This collector does not rerun scoring or import project functions.
6. Statistics: connect each panel to its script, historical parameters, FDR family, bootstrap/permutation implementation and seed.
7. Enrichment/reference databases: confirm exact GMT/annotation/miRNA-target files, tested universes, releases and downloaded versions.
8. Provenance: identify the final run manifest, historical environment and commit. Current timestamps/hashes and current code do not prove past execution.
9. Ethics/access: institutional determinations and access permissions require author records, not automated inference.

Only selected clinical columns are collected; review them before sharing. Source excerpts may contain local paths. No whole clinical tables or expression matrices are copied into the ZIP. Input files are never modified.
'''
    (out/'VERIFICATION_REPORT.md').write_text(report + '\nCollection issues: ' + str(len(issues)) + '\nSkipped/truncated sources: ' + str(len(skips)) + '\n')
    archive = out/'METHODS_TARGETED_SHARE.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p != archive and p.is_file():
                z.write(p, p.name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise RuntimeError('ZIP integrity failure')
    print('COLLECTION COMPLETE' if not issues else 'COLLECTION PARTIAL: see ISSUES.json')
    print('Evidence skips/truncations:', len(skips))
    print('Review and upload:', archive)
    return 2 if issues else 0


if __name__ == '__main__':
    raise SystemExit(main())
