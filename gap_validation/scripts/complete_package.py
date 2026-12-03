from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import sys
import os
import stat
import uuid
sys.dont_write_bytecode = True
import reproduce_statistics as stats

FILES = ['anonymous_scores.csv', 'summary.csv', 'timing.csv', 'primary_contrasts.csv', 'secondary_descriptive_contrasts.csv']
COUNTS = {'q7_judges':384,'gpt_judges':384,'q7_readers':576,'gpt_readers':576}
EXPECTED = {'validation_protocol_manifest':'3f5492369b25fb81389a3a50b1518acf4402524563594bd95a196d6020d55373','statistical_protocol':'81b5d4eac2a91bc5553c71091bbf7f5b04689552ee4ff8bacb51695326b69f66','execution_protocol':'359aedac0ec080a04b3853dee8ed5196620661e32617c0252ad83e6bf6ce1d90','cases':'a2625e220c41f6fa6cd135e57c1ef29a49ffa44c220b5d66d06ebcdd1d87ad74','summarizer':'1bd66f7d439f3321eddd70696bc5982cc04c8672c4d4cac4bdf90daaaeff727e'}
require = stats.require


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def execution(notes):
    require(notes['status']=='COMPLETE_VERIFIED' and notes['judge_jobs']==768 and notes['reader_jobs']==1152 and notes['cases']==96,'Analysis incomplete')
    require(set(notes['execution'])==set(COUNTS),'Execution inventory changed')
    numeric={'unique_completed_jobs','recorded_starts','saved_responses','transport_errors','orphaned_requests','reported_prompt_tokens','responses_reporting_prompt_tokens','reported_completion_tokens','responses_reporting_completion_tokens','maximum_reported_completion_tokens'}
    output={}
    for key,expected in COUNTS.items():
        source=notes['execution'][key]
        require(set(source)==numeric|{'finish_reason_counts'},'Unexpected execution fields')
        value={k:source[k] for k in numeric}
        require(all(type(v) is int and v>=0 or k=='maximum_reported_completion_tokens' and v is None for k,v in value.items()),'Non-numeric execution measure')
        require(value['unique_completed_jobs']==value['saved_responses']==expected,'Incomplete saved-job count')
        require(value['recorded_starts']==expected+value['transport_errors']+value['orphaned_requests'],'Attempt accounting differs')
        reasons=source['finish_reason_counts']
        require(set(reasons)=={'stop','length','content_filter','missing','other'} and all(type(v) is int and v>=0 for v in reasons.values()) and sum(reasons.values())==expected,'Invalid finish-reason counts')
        output[key]={**value,'finish_reason_counts':reasons}
    return {'status':'COMPLETE_VERIFIED','execution':output,'scope':'Recorded starts do not prove provider execution. Token values are reported metadata, not charges or proof of enforced requested caps.'}


def diagnostic(directory):
    source=load(directory/'summary.json')
    require(source['status']=='COMPLETE' and source['completed']==source['expected']==640,'Diagnostic incomplete')
    require(source['counts_by_model']=={'qwen2.5:7b-instruct':320,'gpt-6.2-astra':320},'Diagnostic model inventory changed')
    require(set(source['journal_sha256'])=={'local','remote'},'Diagnostic receipt inventory changed')
    for label,expected in source['journal_sha256'].items():
        require(sha(directory.parent/label/'journal.jsonl')==expected,'Diagnostic journal differs from completed summary')
    text_domains={'kind':{'reader','judge'},'model':stats.MODELS,'view_or_condition':{'archival-neighbor','different-attribute','full-timestamp','new-original','new-template-old-value','old-original','old-template-new-value','oracle-latest-plain','oracle-latest-timestamp','oracle-slot-timestamp'},'query_form':{'archival-completion','direct'},'instruction':{'original','truth-irrelevant','explicit-scenario'}}
    cells=[]
    for row in source['cells']:
        measures={'n','normal_stop'}|({'strict_correct','punctuation_correct','legacy_correct','strict_stale'} if row['kind']=='reader' else {'correct','same','invalid'})
        require(set(row)==set(text_domains)|measures,'Unexpected diagnostic aggregate fields')
        require(all(row[k] in v for k,v in text_domains.items()),'Unexpected diagnostic category')
        require(row['n']==8 and all(type(row[k]) is int and 0<=row[k]<=8 for k in measures),'Invalid diagnostic count')
        cells.append(dict(row))
    require(len(cells)==80 and len({tuple(r[k] for k in text_domains) for r in cells})==80 and sum(r['n'] for r in cells)==640,'Diagnostic aggregate coverage differs')
    pairs=[]
    count_keys={'n'}|{'old_'+a+'_new_'+b for a in ['SAME','DIFFERENT','INVALID'] for b in ['SAME','DIFFERENT','INVALID']}
    for row in source['paired_value_swaps']:
        require(set(row)=={'model','query_form','instruction','template','counts'},'Unexpected diagnostic paired fields')
        require(row['model'] in stats.MODELS and row['query_form'] in text_domains['query_form'] and row['instruction'] in {'original','truth-irrelevant'} and row['template'] in {'old-template','new-template'},'Unexpected diagnostic paired category')
        counts=row['counts']
        require(set(counts)<=count_keys and counts['n']==8 and all(type(v) is int and 0<=v<=8 for v in counts.values()) and sum(v for k,v in counts.items() if k!='n')==8,'Invalid diagnostic paired counts')
        pairs.append({k:row[k] for k in ['model','query_form','instruction','template']}|{'counts':{k:counts.get(k,0) for k in sorted(count_keys)}})
    require(len(pairs)==16 and len({tuple(r[k] for k in ['model','query_form','instruction','template']) for r in pairs})==16,'Diagnostic pair inventory changed')
    return {'status':'COMPLETE_VERIFIED','completed':640,'previously_inspected_bases':8,'cells':cells,'paired_value_swaps':pairs,'scope':'Aggregate-only diagnosis of previously inspected P36 cases; no human-validated gold or held-out population inference. All cells including zero counts are retained.'}


def safe_inventory(package):
    root_info=package.lstat()
    require(package.is_dir() and not package.is_symlink() and not (getattr(root_info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024)),'Invalid package root')
    base=package.resolve()
    files=set()
    directories=set()
    def visit(directory):
        for path in directory.iterdir():
            info=path.lstat()
            require(not stat.S_ISLNK(info.st_mode) and not (getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024)),'Links and reparse points are forbidden')
            require(path.resolve().is_relative_to(base),'File escapes package')
            if path.is_dir():
                directories.add(path.relative_to(package).as_posix())
                visit(path)
            else:
                require(stat.S_ISREG(info.st_mode),'Special files are forbidden')
                files.add(path.relative_to(package).as_posix())
    visit(package)
    expected_dirs={parent.as_posix() for name in files for parent in Path(name).parents if parent!=Path('.')}
    require(directories==expected_dirs,'Unexpected empty directory')
    return files


def check_stage(package,expected_sha):
    require(isinstance(expected_sha,str) and len(expected_sha)==64,'Externally approved stage SHA256 required')
    manifest_path=package/'STAGE_MANIFEST.json'
    require(sha(manifest_path)==expected_sha,'Staged package manifest changed')
    manifest=load(manifest_path)
    require(manifest['status']=='FROZEN_CODE_AND_PROTOCOL_STAGE','Unfrozen package stage')
    listed=manifest['files_sha256']
    allowed={'README.txt','LICENSING.txt','LICENSE-MIT.txt','RELEASE.json','protocol/construction_protocol.json','protocol/diagnostic_protocol.json','protocol/validation_execution_protocol.json','protocol/validation_statistical_protocol.json','scripts/reconstruct_validation.py','scripts/reproduce_statistics.py','scripts/complete_package.py','scripts/test_offline.py'}
    require(set(listed)==allowed,'Unexpected declared staged file inventory')
    require(safe_inventory(package)==allowed|{'STAGE_MANIFEST.json'},'Extra or missing staged files')
    for name,expected in listed.items():
        require(sha(package/name)==expected,'Staged code or protocol changed')
    return manifest


def check_source_audit(analysis,diagnostic_analysis,runs,path,expected_sha):
    require(isinstance(expected_sha,str) and len(expected_sha)==64 and sha(path)==expected_sha,'Externally approved independent source-audit SHA256 required')
    audit=load(path)
    require(audit['status']=='PASS_INDEPENDENT_SOURCE_REDERIVATION' and audit['scope']=='frozen_validation_and_diagnostic','Missing independent complete source rederivation')
    expected_files=set(FILES)|{'analysis_notes.json','analysis_manifest.json'}
    require(set(audit['analysis_files_sha256'])==expected_files,'Independent analysis inventory differs')
    for name,expected in audit['analysis_files_sha256'].items():
        require(sha(analysis/name)==expected,'Analysis differs from independently audited source reconstruction')
    require(sha(diagnostic_analysis/'summary.json')==audit['diagnostic_summary_sha256'],'Diagnostic differs from independently reconstructed aggregates')
    require(set(audit['validation_journal_sha256'])==set(COUNTS),'Independent validation journal inventory differs')
    for key,expected in audit['validation_journal_sha256'].items():
        require(sha(runs/key/'journal.jsonl')==expected,'Validation journal changed after independent review')
    require(set(audit['diagnostic_journal_sha256'])=={'local','remote'},'Independent diagnostic inventory differs')
    for key,expected in audit['diagnostic_journal_sha256'].items():
        require(sha(diagnostic_analysis.parent/key/'journal.jsonl')==expected,'Diagnostic journal changed after independent review')
    require(audit['validation_protocol_manifest_sha256']==EXPECTED['validation_protocol_manifest'],'Independent review used another frozen protocol')


def complete(analysis,diagnostic_analysis,package,runs,source_audit,source_audit_sha,stage_sha):
    check_stage(package,stage_sha)
    check_source_audit(analysis,diagnostic_analysis,runs,source_audit,source_audit_sha)
    release=load(package/'RELEASE.json')
    require(release['status']=='STAGED_CODE_AND_PROTOCOL_ONLY','Package is not an uncompleted stage')
    manifest=load(analysis/'analysis_manifest.json')
    require(manifest['status']=='COMPLETE_VERIFIED' and manifest['table_rows']=={'anonymous_scores':1152,'summary':48,'timing':144,'primary_contrasts':8,'secondary_descriptive_contrasts':216},'Analysis manifest incomplete')
    require(all(manifest['source_sha256'].get(k)==v for k,v in EXPECTED.items()),'Frozen analysis source differs')
    require(set(manifest['files_sha256'])==set(FILES)|{'analysis_notes.json'},'Unexpected analysis manifest files')
    for name,expected in manifest['files_sha256'].items():
        require(sha(analysis/name)==expected,'Analysis file hash mismatch')
    counts=execution(load(analysis/'analysis_notes.json'))
    diagnostic_data=diagnostic(diagnostic_analysis)
    parent=package.resolve().parent
    staging=Path(tempfile.mkdtemp(prefix='.public-gap-stage-',dir=parent))
    backup=parent/('.public-gap-backup-'+uuid.uuid4().hex)
    prepared=staging/'package'
    moved=False
    installed=False
    try:
        shutil.copytree(package,prepared)
        verification=stats.reproduce(analysis,prepared/'protocol/validation_statistical_protocol.json',staging/'recomputed')
        data=prepared/'data'
        data.mkdir()
        for name in FILES:
            shutil.copy2(analysis/name,data/name)
            require(sha(data/name)==manifest['files_sha256'][name],'Copied data differ from independently approved analysis')
        write(data/'execution_counts.json',counts)
        write(data/'diagnostic_aggregates.json',diagnostic_data)
        write(data/'arithmetic_verification.json',verification)
        release.update(status='COMPLETE_VERIFIED',derived_results_complete=True)
        write(prepared/'RELEASE.json',release)
        files={name:sha(prepared/name) for name in sorted(safe_inventory(prepared))}
        expected_data=set(FILES)|{'execution_counts.json','diagnostic_aggregates.json','arithmetic_verification.json'}
        require(set(files)==safe_inventory(package)|{'data/'+name for name in expected_data},'Completed package inventory differs')
        write(prepared/'SHA256SUMS.json',{'schema_version':1,'status':'COMPLETE_VERIFIED','files_sha256':files})
        require(safe_inventory(prepared)==set(files)|{'SHA256SUMS.json'},'Final package contains unmanifested files')
        require(all(sha(prepared/name)==expected for name,expected in files.items()),'Final package hash verification failed')
        check_stage(package,stage_sha)
        check_source_audit(analysis,diagnostic_analysis,runs,source_audit,source_audit_sha)
        package.rename(backup)
        moved=True
        prepared.rename(package)
        installed=True
        require(safe_inventory(package)==set(files)|{'SHA256SUMS.json'} and all(sha(package/name)==expected for name,expected in files.items()),'Installed package verification failed')
    except BaseException:
        if installed:
            package.rename(staging/'failed-package')
        if moved:
            backup.rename(package)
        raise
    finally:
        require(staging.resolve().parent==parent and staging.name.startswith('.public-gap-stage-'),'Unexpected cleanup path')
        shutil.rmtree(staging)
        if installed and backup.exists():
            require(backup.resolve().parent==parent and backup.name.startswith('.public-gap-backup-'),'Unexpected backup cleanup path')
            shutil.rmtree(backup)
    return {'status':'COMPLETE_VERIFIED','files':len(files)+1,'data_files':8}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--analysis',required=True,type=Path)
    p.add_argument('--diagnostic-analysis',required=True,type=Path)
    p.add_argument('--package',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--validation-runs',required=True,type=Path)
    p.add_argument('--source-audit',required=True,type=Path)
    p.add_argument('--source-audit-sha256',required=True)
    p.add_argument('--stage-sha256',required=True)
    a=p.parse_args()
    print(json.dumps(complete(a.analysis,a.diagnostic_analysis,a.package,a.validation_runs,a.source_audit,a.source_audit_sha256,a.stage_sha256),sort_keys=True))


if __name__=='__main__':
    main()
