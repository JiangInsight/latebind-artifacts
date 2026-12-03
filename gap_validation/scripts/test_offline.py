from pathlib import Path
import copy
import csv
import json
import tempfile
import sys
sys.dont_write_bytecode = True
import reproduce_statistics as r


def reject(function):
    try:
        function()
    except (ValueError,KeyError):
        return
    raise AssertionError('Expected validation failure')


def synthetic():
    rows=[]
    for index in range(48):
        for model in sorted(r.MODELS):
            for length in [7,112]:
                candidate=int(index%3!=0)
                accepted=candidate*int(index%4!=0)
                invalid=int(index%11==0)
                empty=int(not invalid and not accepted)
                fallback=int(bool(invalid or empty))
                for ai,arm in enumerate(r.ARMS):
                    selected=1 if arm in {'timestamp-full-context','oracle-latest'} else candidate if arm=='timestamp-rag-k4' else accepted if arm=='latebind-k4' and not fallback else candidate*int(index%2==0)
                    valid=int(index%13!=0)
                    correct=valid*int((index+ai)%3!=0)
                    rows.append({'component':'B'+str(index+1).zfill(4),'relation':'P159' if index<24 else 'P108','model':model,'history_length':length,'timing':['early','middle','late'][index%3],'arm':arm,'valid_reader':valid,'strict':correct,'punctuation':valid,'legacy':correct,'candidate_latest_recall':candidate,'accepted_latest':accepted,'accepted_count':accepted,'invalid_judge_count':invalid,'binding_invalid':invalid,'binding_fallback':fallback,'fallback_invalid_judge':invalid,'fallback_empty_accepted_set':empty,'arm_fallback':int(arm=='latebind-k4' and fallback),'projection_eligible':int(not fallback and accepted),'projection_correct':int(not fallback and accepted),'selected_latest':selected,'read_correct_given_selected_latest_numerator':selected*correct})
    return rows


def main():
    root=Path(__file__).resolve().parents[1]
    protocol=root/'protocol/validation_statistical_protocol.json'
    stats=json.loads(protocol.read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(prefix='offline-validation-tests-') as td:
        local=Path(td)
        data=local/'data'
        data.mkdir()
        rows=synthetic()
        primary,secondary=r.contrasts(rows,stats)
        tables={'anonymous_scores.csv':rows,'summary.csv':r.aggregate(rows),'timing.csv':r.aggregate(rows,True),'primary_contrasts.csv':primary,'secondary_descriptive_contrasts.csv':secondary}
        for name,table in tables.items():
            r.write_csv(data/name,table)
        result=r.reproduce(data,protocol,local/'verified')
        assert result['status']=='PASS_DERIVED_ARITHMETIC_REPRODUCED'
        bad=copy.deepcopy(rows)
        bad[0]['note']='PRIVATE_RAW_CANARY'
        with (data/'anonymous_scores.csv').open('w',encoding='utf-8',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=list(bad[0]))
            writer.writeheader()
            writer.writerows(bad)
        reject(lambda:r.load_scores(data/'anonymous_scores.csv'))
        r.write_csv(data/'anonymous_scores.csv',rows[:-1])
        reject(lambda:r.load_scores(data/'anonymous_scores.csv'))
        r.write_csv(data/'anonymous_scores.csv',rows)
        tampered=copy.deepcopy(tables['primary_contrasts.csv'])
        tampered[0]['mcnemar_p']=.123456789
        r.write_csv(data/'primary_contrasts.csv',tampered)
        reject(lambda:r.reproduce(data,protocol,local/'changed'))
        assert not (local/'changed').exists()
    indices=r.bootstrap_indices()
    positive=r.paired([1]*24,[0]*24,indices)
    negative=r.paired([0]*24,[1]*24,indices)
    assert positive['difference']==positive['ci95_low']==positive['ci95_high']==1
    assert negative['difference']==negative['ci95_low']==negative['ci95_high']==-1
    assert positive['mcnemar_p']==negative['mcnemar_p']==2/2**24
    tied=r.paired([1]*24,[1]*24,indices)
    assert tied['difference']==tied['ci95_low']==tied['ci95_high']==0 and tied['mcnemar_p']==1
    print(json.dumps({'status':'PASS_SYNTHETIC_OFFLINE_TESTS','real_data_used':False,'network_calls':0,'model_calls':0,'checks':['1152pairedrows','48cells','144timingcells','8primary','216secondary','unknownfieldrejected','missingrowrejected','numericresults_tamper_rejected','paired_extremes_and_ties']}))


if __name__=='__main__':
    main()
