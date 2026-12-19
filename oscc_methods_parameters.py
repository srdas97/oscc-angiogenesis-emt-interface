#!/usr/bin/env python3
"""Read-only static Methods audit. Python 3.9+, standard library only.
Never imports or executes project scripts. Output is evidence, NOT confirmed methods.
"""
import argparse, ast, csv, datetime, hashlib, importlib.metadata, json, os
from pathlib import Path
import platform, re, sys, zipfile

CATEGORIES = {
 'cohorts_samples': r'TCGA|GSE\d+|CPTAC|OSCC|HNSCC|patient|barcode|sample_type|cohort|inclusion|exclusion|duplicate',
 'preprocessing': r'normaliz|log[12p0]*\s*\(|TPM|FPKM|CPM|DESeq|voom|quantile|ComBat|batch|dropna|fillna|imput|missing|filter|collapse|probe',
 'signatures_scoring': r'signature|ssGSEA|GSVA|singscore|rankdata|rank\(|zscore|scale\(|interface|hallmark|non.?overlap|setdiff',
 'association_adjustment': r'spearman|pearson|cor\(|corr\(|partial|resid|OLS|lm\(|covariate|purity|ESTIMATE|CAF|stromal|immune|deconvol|epithelial|p.?EMT',
 'selection_statistics': r'FDR|p.adjust|multipletest|benjamini|fdr_bh|threshold|cutoff|alpha|rho|bridge|rank.?biserial|mannwhitney|wilcox|fisher|hypergeom|t.test',
 'resampling': r'permut|bootstrap|resampl|random_state|random.seed|set.seed|default_rng|n_iter|n_boot|n_perm|expression.match|leave.one',
 'multiomics': r'copy.number|CNV|GISTIC|methyl|CpG|promoter|TSS1500|TSS200|miRNA|microRNA|miR-|TargetScan|miRTarBase|proteom|TMT',
 'enrichment': r'enrich|GSEA|GO_|KEGG|Reactome|MSigDB|background|universe|gene.set|gseapy',
 'clinical': r'Cox|coxph|hazard|Kaplan|logrank|survfit|Surv\(|concordance|proportional|stage|nodal|censor|event|follow.up',
 'software_execution': r'^\s*(import |from |library\(|require\(|#SBATCH|module |source |conda |python|Rscript)|version|sessionInfo|pip freeze',
 'input_output': r'read_csv|read_table|readRDS|read.delim|read.table|read_excel|load\(|to_csv|write.csv|saveRDS|savefig|ggsave|\.gmt|\.tsv|\.csv',
}
PATTERNS = {k: re.compile(v, re.I) for k,v in CATEGORIES.items()}
EXTS = {'.py','.r','.rmd','.qmd','.ipynb','.sh','.sbatch','.slurm','.yaml','.yml','.json','.toml','.ini','.cfg','.gmt'}
SKIP = {'.git','.venv','venv','env','node_modules','__pycache__','.ipynb_checkpoints'}
SECRET = re.compile(r'password|passwd|api[_-]?key|access[_-]?token|secret|authorization', re.I)
ASSIGN = re.compile(r'^\s*(?:export\s+)?([A-Za-z_][\w.]*)\s*(?:<-|=(?!=)|:)\s*(.+)')
FORMULA = re.compile(r'~|(?:spearmanr|pearsonr|rankdata|zscore|log2|log1p|sqrt|std|mean|median|quantile|p.adjust|multipletests)\s*\(|\*\*|\s[*/+]\s', re.I)

def cleaned(s):
    return '[REDACTED: credential-like line]' if SECRET.search(s) else s

def write_csv(p, rows, fields):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',required=True,type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--focus',default='',help='Case-insensitive path tag; prioritizes but does NOT exclude other scripts')
    ap.add_argument('--max-mb',type=float,default=8,help='Maximum text file size; larger files logged as skipped')
    ap.add_argument('--include-logs',action='store_true',help='Scan .log/.out/.txt; may include identifiers, inspect before sharing')
    ap.add_argument('--capture-environment',action='store_true',help='Record CURRENT Python packages, not historical run environment')
    a=ap.parse_args();root=a.project.expanduser().resolve()
    if not root.is_dir(): ap.error('Project directory does not exist')
    if a.max_mb<=0: ap.error('--max-mb must be positive')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=(a.out or root/('METHODS_AUDIT_'+stamp)).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=False)
    evidence=[];params=[];formulas=[];inventory=[];issues=[];deps=[];gmt=[]
    counts={k:0 for k in CATEGORIES}
    def issue(path,reason): issues.append({'file':str(path),'reason':reason})
    def add(table, path, unit, line, kind, value, name=''):
        table.append({'file':path,'unit':unit,'line':line,'kind':kind,'name':name,
                      'evidence':cleaned(value),'focus_match':bool(a.focus and a.focus.lower() in path.lower()),
                      'status':'STATIC_EVIDENCE_NOT_RUN_VERIFIED'})
    def scan(text,path,unit,python=False):
        lines=text.splitlines()
        for i,line in enumerate(lines,1):
            if SECRET.search(line): continue
            cats=[k for k,p in PATTERNS.items() if p.search(line)]
            for k in cats:
                add(evidence,path,unit,i,k,'\n'.join(cleaned(x) for x in lines[max(0,i-2):min(len(lines),i+1)]));counts[k]+=1
            m=ASSIGN.match(line)
            if m: add(params,path,unit,i,'assignment_candidate',m[2],m[1])
            if FORMULA.search(line): add(formulas,path,unit,i,'expression_candidate',line)
        if not python: return
        try: tree=ast.parse(text)
        except SyntaxError as e:
            issue(path+':'+unit,'Python AST unavailable; text scan retained: '+str(e));return
        for node in ast.walk(tree):
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                add(deps,path,unit,node.lineno,'python_import',ast.get_source_segment(text,node) or '')
            if isinstance(node,ast.Call):
                func=ast.unparse(node.func)
                for kw in node.keywords:
                    add(params,path,unit,node.lineno,'call_keyword',ast.unparse(kw.value),func+'.'+(kw.arg or '**kwargs'))
                if any(p.search(func) for p in PATTERNS.values()):
                    add(formulas,path,unit,node.lineno,'method_call_not_expanded_equation',ast.get_source_segment(text,node) or func)
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                pairs=list(zip(node.args.posonlyargs+node.args.args, [None]*(len(node.args.posonlyargs+node.args.args)-len(node.args.defaults))+node.args.defaults))
                pairs+=list(zip(node.args.kwonlyargs,node.args.kw_defaults))
                for arg,value in pairs:
                    if value is not None: add(params,path,unit,node.lineno,'function_default',ast.unparse(value),node.name+'.'+arg.arg)
            if isinstance(node,(ast.Assign,ast.AnnAssign)):
                targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                if node.value is not None:
                    for t in targets: add(params,path,unit,node.lineno,'python_assignment',ast.unparse(node.value),ast.unparse(t))
    for base,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=sorted(d for d in dirs if d not in SKIP and not d.startswith('METHODS_AUDIT_') and not (Path(base)/d).is_symlink() and (Path(base)/d).resolve()!=out)
        for name in sorted(files):
            p=Path(base)/name;rel=str(p.relative_to(root));ext=p.suffix.lower()
            if p.is_symlink() or p.resolve()==Path(__file__).resolve(): continue
            allowed=ext in EXTS or name.lower() in {'requirements.txt','environment.yml','renv.lock','pipfile','dockerfile'}
            if a.include_logs and ext in {'.log','.out','.txt'}: allowed=True
            if not allowed: continue
            try:
                if p.stat().st_size>a.max_mb*1024**2: issue(rel,'Skipped: exceeds --max-mb');continue
                raw=p.read_bytes();txt=raw.decode('utf-8-sig')
                inventory.append({'file':rel,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
                if ext=='.ipynb':
                    nb=json.loads(txt)
                    for j,c in enumerate(nb.get('cells',[]),1):
                        if c.get('cell_type')=='code':
                            src=c.get('source',[]);src=''.join(src) if isinstance(src,list) else src
                            scan(src,rel,'cell_'+str(j),python=True)
                    # Outputs deliberately not scanned: execution provenance cannot be inferred from them.
                elif ext=='.gmt':
                    for j,line in enumerate(txt.splitlines(),1):
                        parts=line.split('\t')
                        if len(parts)>=3:
                            genes=[g for g in parts[2:] if g]
                            gmt.append({'file':rel,'line':j,'set_name':parts[0],'description':parts[1],'entries':len(genes),'unique_genes':len(set(genes))})
                else: scan(txt,rel,'file',python=ext=='.py')
            except (OSError,UnicodeError,ValueError) as e: issue(rel,type(e).__name__+': '+str(e))
    fields=['file','unit','line','kind','name','evidence','focus_match','status']
    for name,rows in [('evidence',evidence),('parameters',params),('equation_candidates',formulas),('imports',deps)]:
        rows.sort(key=lambda x:(not x['focus_match'],x['file'],x['unit'],x['line']))
        write_csv(out/(name+'.csv'),rows,fields)
    write_csv(out/'source_manifest.csv',inventory,['file','bytes','sha256'])
    write_csv(out/'scan_issues.csv',issues,['file','reason'])
    write_csv(out/'gene_sets.csv',gmt,['file','line','set_name','description','entries','unique_genes'])
    # Only flag same-name assignment values; never resolve them by taking the newest file.
    grouped={}
    for r in params:
        if r['kind'] in {'assignment_candidate','python_assignment'}:
            grouped.setdefault(r['name'],{}).setdefault(r['evidence'],[]).append(r)
    conflicts=[]
    for name,values in grouped.items():
        if len(values)>1:
            for val,rows in values.items():
                conflicts.append({'name':name,'value':val,'locations':'; '.join(sorted(set(f"{r['file']}:{r['unit']}:{r['line']}" for r in rows))),'note':'Possible conflict OR legitimate local scope; inspect final execution path'})
    write_csv(out/'possible_conflicts.csv',conflicts,['name','value','locations','note'])
    questions={
      'cohorts_samples':'Accession, release date, inclusion/exclusion, tumor/normal counts, unique patients versus specimens, oral subsites, paired/repeated samples?',
      'preprocessing':'Input units, transformations, low-expression filters, missingness, probe mapping, duplicates, batch handling?',
      'signatures_scoring':'Exact gene lists and sources, non-overlap procedure, rank/tie handling, orientation, scaling, Interface formula?',
      'association_adjustment':'Correlation type, sample size per test, covariates, residualization sequence, epithelial score definition, cell reference?',
      'selection_statistics':'Effect thresholds, FDR method and correction family, eligible genes at every selection step, ranking formula?',
      'resampling':'Seed, repetitions, sampling unit, strata, replacement, null generation, expression matching, empirical p-value correction?',
      'multiomics':'Matched specimen counts, CNV coding, CpG/probe mapping and aggregation, promoter definition, miRNA database/version, protein normalization?',
      'enrichment':'Database release, organism, identifiers, background universe, test, gene-set size limits, FDR family?',
      'clinical':'Outcome/time origin, units, event coding, censoring, complete-case n/events, score units, covariates, confidence intervals, PH checks?',
      'software_execution':'Historical versions, environment lock, exact command, job ID, commit, input hashes and final figure-producing scripts?',
      'input_output':'Exact input and output paths; distinguish analysis scripts from figure-only plotting scripts?'}
    md=['# OSCC Methods evidence audit','',
        'This report inventories static evidence. It does not execute the project, establish final settings, derive hidden library equations, count unique patients, or verify reported results.',
        'Focus matching only prioritizes filenames. Code, comments, defaults and logged text may disagree; no evidence is automatically promoted to a verified method.',
        'R/shell/config extraction is lexical; Python AST adds keyword/default extraction. Dynamic values, imported definitions and multiline non-Python expressions require manual review.',
        'Raw patient matrices and notebook outputs are not copied. Review reports before sharing: paths, code and optional logs may contain identifiers. Credential filtering is best-effort.',
        '',f'Sources scanned: {len(inventory)}; scan issues: {len(issues)}; focus tag: {a.focus or "none"}.','',
        '## Methods worksheet','', '| Section | Matching evidence records | Details to verify |','|---|---:|---|']
    for cat in CATEGORIES: md.append(f'| {cat} | {counts[cat]} | {questions[cat]} |')
    md+=['','## Verification workflow','',
         '1. Identify the scripts and execution commands that generated the final analyses; a figure builder may only read precomputed tables.',
         '2. Filter parameters.csv and evidence.csv by file, category and focus_match. Trace each parameter to its caller/config/command-line override.',
         '3. Resolve possible_conflicts.csv by scope and run provenance. Keep unavailable details marked NOT VERIFIED.',
         '4. For every equation candidate, identify variables, dimensions, ties/missing-data rules and the exact library implementation/version. A function call is not a complete equation.',
         '5. Verify sample counts from the actual sample manifest, including unique patient IDs and assay-specific availability; do not infer counts from thresholds in code.',
         '6. Write Methods only after linking each choice to final-run evidence. Keep source_manifest.csv for reproducibility.',
         '', '## Equation review priorities','',
         '- Signature score, rank normalization and Interface combination.',
         '- Spearman correlation (including tied ranks), covariate adjustment and residual correlation.',
         '- Bridge selection, mean/minimum correlation ranking and multiple-testing correction.',
         '- Empirical permutation p-value (including any plus-one correction) and bootstrap frequency.',
         '- Tumor–normal effect size; CNV/methylation/miRNA associations; enrichment statistic.',
         '- Cox score scaling, hazard ratio and confidence interval if included in the manuscript.',
         '', 'No textbook formulas are inserted automatically: the implemented calculation must be established first.']
    (out/'METHODS_WORKSHEET.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    meta={'audit_utc':stamp,'project':str(root),'focus':a.focus,'python':sys.version,'platform':platform.platform(),'arguments':{k:str(v) for k,v in vars(a).items()},'historical_run_verified':False}
    if a.capture_environment:
        meta['current_python_packages'] = sorted([{'name':d.metadata.get('Name','unknown'),'version':d.version} for d in importlib.metadata.distributions()],key=lambda x:x['name'].lower())
    (out/'audit_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    with zipfile.ZipFile(out/'METHODS_AUDIT_SHARE.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
    print('Audit complete:',out)
    print('Start with METHODS_WORKSHEET.md. Review before sharing METHODS_AUDIT_SHARE.zip.')

if __name__=='__main__': main()
