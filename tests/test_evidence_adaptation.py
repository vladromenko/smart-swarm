"""Unknown labels stay masked and evaluation material is not a runtime input."""
from pathlib import Path
import torch
import pytest
from smart_swarm.evidence_adaptation_data import eligible, audit_pairs
from smart_swarm.temporal_evidence import EvidenceHead, loss_for
from smart_swarm.memory import CUBE_SUPPORT, PERMUTATIONS


def row(name, split, group):
    return {'world_episode_id':name,'split':split,'scene_group_id':group,'terminal':None,
            'settled_placement':None,'relocation_assignment':None,'path':'never_opened'}


def test_preparation_excludes_final_test_and_preserves_unknown_labels():
    records = [row('train','train','g1'),row('validation','validation','g2'),row('test','test','g3')]
    selected = eligible({'records':records},True)
    assert [r['story_id'] for r in selected]==['train','validation']
    assert all(set(r['labels'].values())=={None} for r in selected)
    records[-1]['scene_group_id']='g1'
    with pytest.raises(ValueError,match='crosses splits'):
        eligible({'records':records},True)


def test_completely_unknown_events_have_no_optimizer_gradient():
    model = EvidenceHead()
    outputs = model(torch.zeros(8,1024),torch.zeros(8,512))
    priors = [[1/len(CUBE_SUPPORT)]*len(CUBE_SUPPORT),[1/len(PERMUTATIONS)]*len(PERMUTATIONS)]
    labels = dict.fromkeys(('settled_placement','relocation_assignment','terminal'))
    loss = loss_for(outputs,labels,priors,reveal_weight=0.)
    assert not loss.requires_grad and loss.item()==0


def test_identical_complete_permitted_input_is_independent_of_hidden_truth():
    records = [{'story_id':'a','scene_group_id':'g','variant':'F6-contained','terminal':'left'},
               {'story_id':'b','scene_group_id':'g','variant':'F6-surface','terminal':'surface'}]
    features = {key:{'arm':None,'tank':torch.zeros(8,512),'permitted_input_sha256':'same'} for key in ('a','b')}
    assert audit_pairs(records,features)['matched_pairs']==1
    model = EvidenceHead().eval()
    torch.manual_seed(3)
    first = model(features['a']['arm'],features['a']['tank'])
    records[0]['terminal']='outside'
    torch.manual_seed(3)
    second = model(features['b']['arm'],features['b']['tank'])
    assert first[0] is None and second[0] is None and torch.equal(first[1],second[1])
    features['b']['permitted_input_sha256']='state-or-message-changed'
    with pytest.raises(ValueError,match='Complete private'):
        audit_pairs(records,features)
