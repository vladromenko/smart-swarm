"""Validation-only probabilistic metrics with explicit resolvability and label masks."""
from collections import defaultdict
import math
import torch
from .temporal_evidence import joint_logbelief, marginalized, LOCATIONS


def forecast(model, rows, features, priors, temperature=1., threshold=.75):
    predictions = []
    model.eval()
    with torch.no_grad():
        for row in rows:
            value = features[row['story_id']]
            probabilities = marginalized(joint_logbelief(*model(value['arm'],value['tank']),priors,temperature)).exp()
            scores = dict(zip(LOCATIONS,probabilities.tolist(),strict=True))
            best = max(scores,key=scores.get)
            truth = row['labels']['terminal']
            control = row.get('resolvable',row.get('variant')!='F6-contained' and row.get('variant')!='F6-surface' and row.get('family')!='F6')
            predictions.append({'story_id':row['story_id'],'scene_group_id':row['scene_group_id'],
                'resolvable':control,'truth':truth,'probabilities':scores,'decision':best if scores[best]>=threshold else 'request_inspection',
                'nll':-math.log(max(scores[truth],1e-12)) if truth else None,
                'brier':sum((score-(label==truth))**2 for label,score in scores.items()) if truth else None})
    return predictions


def metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['nll'] is not None:
            groups[row['scene_group_id']].append(row)
    average = lambda key:sum(sum(r[key] for r in items)/len(items) for items in groups.values())/len(groups) if groups else None
    controls = {}
    for name,flag in (('resolvable',True),('unresolved',False)):
        cohort = [r for r in rows if r['resolvable'] is flag]
        answers = [r for r in cohort if r['decision']!='request_inspection']
        controls[name] = {'histories':len(cohort),'independent_groups':len({r['scene_group_id'] for r in cohort}),
            'inspections':len(cohort)-len(answers),'answers':len(answers),
            'correct_answers':sum(r['truth'] is not None and r['decision']==r['truth'] for r in answers)}
    return {'histories':len(rows),'labelled_groups':len(groups),'group_mean_nll':average('nll'),
            'group_mean_brier':average('brier'),'controls':controls,
            'uncertainty':'Small-cohort descriptive validation only; no physical or final-test success estimate'}


def calibrate(model, rows, features, priors):
    candidates = []
    for temperature in (.7,1.,1.4,2.):
        for threshold in (.6,.75,.9):
            predictions = forecast(model,rows,features,priors,temperature,threshold)
            score = metrics(predictions)
            labelled = [r for r in predictions if r['truth'] is not None]
            cost = sum(.2 if r['decision']=='request_inspection' else float(r['decision']!=r['truth']) for r in labelled)
            candidates.append({'temperature':temperature,'threshold':threshold,'validation':score,
                               'group_nll':score['group_mean_nll'],'decision_cost':cost/len(labelled) if labelled else None})
    eligible = [r for r in candidates if r['group_nll'] is not None]
    if not eligible:
        raise ValueError('Validation has no known terminal labels for model selection')
    best = min(eligible,key=lambda r:(r['group_nll'],r['decision_cost']))
    return best,candidates
