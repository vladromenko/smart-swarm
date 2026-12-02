"""Full declared-cohort offline validation. No physical execution or task success inference."""
from collections import defaultdict
import torch
from torch.utils.data import default_collate


@torch.no_grad()
def evaluate(policy, pre, post, reader):
    if not len(reader):
        raise ValueError('Validation requires a nonempty declared cohort')
    groups = defaultdict(list)
    values = []
    training = policy.training
    policy.eval()
    with torch.random.fork_rng():
        torch.manual_seed(101)
        for index in range(len(reader)):
            row = reader[index]
            policy.reset()
            action = post(policy.select_action(pre(default_collate([row]))))[0]
            if action.shape!=(6,) or not torch.isfinite(action).all():
                raise ValueError('Validation emitted invalid decoded native commands')
            error = float((action-row['action'][0]).abs().mean())
            identity = reader.identity(index)
            groups[identity['scene_group_id']].append(error)
            values.append({'sample_id':identity,'native_action_mae':error,'decoded_action':action.tolist()})
    policy.reset()
    policy.train(training)
    means = {group:sum(items)/len(items) for group,items in groups.items()}
    return {'scope':'full declared cohort, offline independent first action per sample',
            'samples':len(values),'independent_groups':len(groups),'group_mae':means,
            'selection_metric':sum(means.values())/len(means),'metric':'mean of group native action MAE',
            'group_mae_range':[min(means.values()),max(means.values())],
            'uncertainty':'Descriptive group range; insufficient groups do not establish population accuracy',
            'mean_absolute_native_action_error':sum(v['native_action_mae'] for v in values)/len(values),
            'rows':values,'task_outcome':'unmeasured','controller_execution':'not_requested'}
