#!/usr/bin/env python3
"""Collect OSCC Methods evidence without running analyses. Python 3.9+, stdlib.
Run from the project: python3 -I oscc_collect_verifications.py --project .
The archive contains selected project text, logs and derived tables, which may
include sample IDs. Raw matrices, environments and binary files are excluded.
Static presence is NOT proof of execution. No network access or imports of project code.
"""
import argparse, csv, hashlib, io, json, os, re, sys, zipfile
from pathlib import Path
from datetime import datetime, timezone

SKIP = {'__pycache__','node_modules','site-packages','data_raw','raw','data_processed',
        'venv','env','envs','dock_env','conda','miniconda3','anaconda3'}
EXT = {'.py','.r','.sh','.sbatch','.slurm','.json','.yaml','.yml','.toml',
       '.csv','.tsv','.txt','.md','.log','.out','.gmt'}
SOURCE_EXT = {'.py','.r','.sh','.sbatch','.slurm'}
PAT = re.compile(r'paper1|oscc|final_v[67]|signature|angio|emt|interface|bridge|'
 r'candidate|coupling|puram|cptac|gse30784|permutation|bootstrap|estimate|'
 r'methylation|mirna|multiomic|cnv|clinical|cox|survival|stage|nodal|'
 r'provenance|manifest|reproducib|config|environment|requirements|'
 r'gene_universe|sample_universe|audit|fraction|deconvol|enrich|kegg|hallmark', re.I)
GROUPS = {
 'Final run provenance': r'config|provenance|reproducib|manifest|\.sbatch$|\.slurm$',
 'Sample counts and eligibility': r'sample|clinical|cohort|patient|group_counts',
 'Signatures and Interface formula': r'signature|program_scores|score_tme|rank_score',
 'Bridge thresholds and multiple testing': r'bridge|selector|statistical_audit',
 'Permutation null and seed': r'permutation|step6|null_survivor',
 'Bootstrap criteria and stability': r'bootstrap|stability|paper1_master',
 'Composition adjustment': r'purity|estimate|fraction|tme|deconvol|partial',
 'Single cell and epithelial restriction': r'puram|compartment|epithelial|pemt',
 'Copy number': r'cnv|copy_number',
 'Methylation annotation and tests': r'methyl|promoter',
 'miRNA and target support': r'mirna|mirtar|targetscan',
 'External cohort and disease groups': r'gse30784|geo_|disease_state',
 'CPTAC protein support': r'cptac|protein|proteom',
 'Integrated ranking and frozen selection': r'multiomic|freeze|consensus|ranking',
 'Robustness and enrichment': r'hallmark|leave_one|random_signature|enrich|kegg',
 'Clinical analyses if retained': r'clinical|survival|cox|stage|nodal',
 'Historical software versions': r'environment|requirements|sessioninfo|pip.freeze|conda',
}
# Skip likely credential material rather than attempting to sanitize arbitrary files.
SECRET = re.compile(r'(?im)^\s*[\"\']?(?:api_key|access_token|refresh_token|password|'
 r'client_secret|secret_access_key)[\"\']?\s*[:=]\s*[\"\']?[^\s\"\']+')

def write_csv(path, rows, fields):
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader();w.writerows(rows)

def profile_table(text, rel):
 """Describe derived tables, not infer cohort eligibility from arbitrary row counts."""
 if Path(rel).suffix.lower() not in {'.csv','.tsv'}: return None
 rows=csv.reader(io.StringIO(text),delimiter='\t' if rel.lower().endswith('.tsv') else ',')
 header=next(rows,[]); n=0; missing=[0]*len(header); ids=set(); tcga=set()
 idcols=[i for i,h in enumerate(header) if h.strip().lower() in
         {'patient','patient_id','sample','sample_id','barcode','submitter_id'}]
 if header and not header[0].strip():idcols.append(0)
 for row in rows:
  n+=1
  for i in range(len(header)):
   if i>=len(row) or row[i].strip().lower() in {'','na','nan','null','none'}: missing[i]+=1
  for i in idcols:
   if i<len(row) and row[i].strip():
    v=row[i].strip();ids.add(v)
    if re.match(r'^TCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4}(?:-|$)',v):tcga.add(v[:12])
 return {'file':rel,'data_rows':n,'columns':header,'missing_by_column':dict(zip(header,missing)),
         'unique_labels_in_recognized_id_columns':len(ids),'unique_tcga_patient_prefixes':len(tcga),
         'note':'Table-local counts only; not validated cohort counts. No IDs printed in this summary.'}

def main():
 ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 ap.add_argument('--project',required=True)
 ap.add_argument('--run-root',action='append',default=[],help='Optional specific final output directory; repeatable. Config/source discovery is retained.')
 ap.add_argument('--max-file-mb',type=float,default=8)
 ap.add_argument('--max-total-mb',type=float,default=150)
 a=ap.parse_args();root=Path(a.project).resolve()
 if not root.is_dir():ap.error('Project directory does not exist')
 stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
 out=root/('METHODS_VERIFICATION_'+stamp);out.mkdir()
 limit=int(a.max_file_mb*1024**2);total_limit=int(a.max_total_mb*1024**2)
 candidates=[];inventory=[];errors=[];profiles=[];configs=[];included=[];total=0
 scopes=[]
 for s in a.run_root:
  q=Path(s);q=q.resolve() if q.is_absolute() else (root/q).resolve()
  if not q.is_relative_to(root) or not q.is_dir():ap.error('--run-root must be an existing directory inside project')
  scopes.append(q)
 print('Collecting Methods evidence; project analyses will not be executed.',flush=True)
 for base,dirs,files in os.walk(root,followlinks=False):
  dirs[:]=sorted(d for d in dirs if d not in SKIP and not d.startswith('.')
   and not d.startswith(('METHODS_AUDIT_','METHODS_VERIFICATION_'))
   and not d.endswith(('_env','_venv')) and not (Path(base)/d).is_symlink())
  for name in sorted(files):
   p=Path(base)/name; rel=p.relative_to(root).as_posix()
   if p.is_symlink() or name.startswith('.') or p.suffix.lower() not in EXT:continue
   if name.startswith(('oscc_methods_','oscc_collect_verifications')):continue
   if not PAT.search(rel):continue
   if scopes and p.suffix.lower() not in SOURCE_EXT|{'.json','.yaml','.yml','.toml'} and not any(p.is_relative_to(q) for q in scopes):continue
   # Keep configs, signatures and summaries ahead of potentially bulky gene tables.
   priority=0 if re.search(r'config|provenance|reproducib|signature|summary|program_scores',rel,re.I) else 1
   if re.search(r'backup|before_|_v1\b',rel,re.I):priority+=2
   candidates.append((priority,rel,p))
 archive=out/'METHODS_VERIFICATION_SHARE.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for _,rel,p in sorted(candidates):
   item={'file':rel,'bytes':'','sha256':'','status':''}
   try:
    size=p.stat().st_size;item['bytes']=size
    if size>limit:item['status']='SKIPPED_FILE_SIZE'
    elif total+size>total_limit:item['status']='SKIPPED_TOTAL_LIMIT'
    else:
     data=p.read_bytes();txt=data.decode('utf-8')
     if '\x00' in txt:item['status']='SKIPPED_BINARY'
     elif SECRET.search(txt):item['status']='SKIPPED_POSSIBLE_CREDENTIAL'
     else:
      item['sha256']=hashlib.sha256(data).hexdigest();item['status']='INCLUDED'
      z.writestr('evidence/'+rel,data);total+=len(data);included.append(rel)
      if p.suffix.lower() in {'.csv','.tsv'}:
       try:profiles.append(profile_table(txt,rel))
       except Exception as e:errors.append({'file':rel,'issue':'Table profile: '+str(e)})
      if p.suffix.lower()=='.json' and re.search('config',rel,re.I):
       try:
        obj=json.loads(txt)
        if isinstance(obj,dict):
         keys=['scorer_module','scorer_function','interface_standardize_components',
               'angio_signature','emt_signature','puram_min_pct_expressing',
               'puram_dominant_compartment_metric','full_selector_module','full_selector_function']
         configs.append({'file':rel,'settings':{k:obj[k] for k in keys if k in obj}})
       except Exception as e:errors.append({'file':rel,'issue':'Config parse: '+str(e)})
   except Exception as e:item['status']='READ_ERROR';errors.append({'file':rel,'issue':str(e)})
   inventory.append(item)
  write_csv(out/'FILE_INVENTORY.csv',inventory,['file','bytes','sha256','status'])
  (out/'TABLE_COUNTS.json').write_text(json.dumps(profiles,indent=2))
  (out/'CONFIG_SETTINGS.json').write_text(json.dumps(configs,indent=2))
  (out/'COLLECTION_ISSUES.json').write_text(json.dumps(errors,indent=2))
  report=['# OSCC Methods verification evidence','',
   'This bundle collects evidence; it does not certify final methods or rerun analyses.',
   'Alternative versions are retained. Modification time and filename do not establish final-run provenance.',
   'Review evidence before sharing; derived tables and logs may contain sample identifiers.',
   '',f'Included files: {len(included)}; bytes: {total}; skipped files: {len(inventory)-len(included)}.',
   '','## Verification coverage','']
  for label,pattern in GROUPS.items():
   hits=[r for r in included if re.search(pattern,r,re.I)]
   report.extend(['### '+label, 'Evidence located; requires review.' if hits else 'MISSING from collected evidence.'])
   report.extend('- '+h for h in hits[:12])
   if len(hits)>12:report.append(f'- Plus {len(hits)-12} more; see inventory.')
   report.append('')
  report.extend(['## Questions that require final run linkage',
   '- Which config, command and script hashes generated FINAL_V7?',
   '- Was Interface the standardized raw-score mean or the mean of standardized components?',
   '- Was the unsigned EMT list actually used, and were directional sensitivity checks performed?',
   '- Which permutation selector and random-number stream generated the frozen null?',
   '- Do single-cell percentages use within-compartment denominators?',
   '- Was bootstrap selection based on raw P values or BH FDR?',
   '- Which layers entered the inherited ranking versus the final evidence count?',
   '- Are cohort counts unique patients, samples, or table rows?',
   '- Are recorded software versions historical or from the audit environment?',
   '', '## Information that code cannot supply by itself',
   'Institutional ethics determination, undocumented dataset access dates, unpublished exclusions, and author rationale require author confirmation.',
   'Raw expression/protein matrices were excluded. Numeric recomputation may require specific input subsets later.',
   'No absence of a matching filename should be interpreted as proof that an analysis was not performed.'])
  (out/'VERIFICATION_REPORT.md').write_text('\n'.join(report)+'\n')
  for name in ['FILE_INVENTORY.csv','TABLE_COUNTS.json','CONFIG_SETTINGS.json','COLLECTION_ISSUES.json','VERIFICATION_REPORT.md']:
   z.write(out/name,name)
 with zipfile.ZipFile(archive) as z:
  bad=z.testzip()
  if bad:raise RuntimeError('Archive integrity failure: '+bad)
 print(f'COMPLETE: {len(included)} evidence files; {len(inventory)-len(included)} skipped.',flush=True)
 print('Review FILE_INVENTORY.csv for skipped files and VERIFICATION_REPORT.md for gaps.')
 print('Upload this archive:\n'+str(archive))
 if not included:print('WARNING: no evidence files found; check --project.')

if __name__=='__main__':
 csv.field_size_limit(20_000_000)
 main()
