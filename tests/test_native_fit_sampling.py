"""Sampling spans the cohort; restart preserves the exact draw offset."""
from smart_swarm.training_sampling import CorpusOrder


def test_shuffled_epoch_covers_later_groups_and_episodes():
    identities = [{'scene_group_id':f'group-{group}','episode_prefix':f'{group}-{episode}'}
                  for group in range(5) for episode in range(2) for _ in range(7)]
    order = CorpusOrder(identities)
    first = order.batch(0,len(identities))
    assert sorted(first)==list(range(len(identities))) and first!=list(range(len(identities)))
    assert len({identities[i]['scene_group_id'] for i in first[:10]})==5
    restored = CorpusOrder(identities)
    assert order.batch(0,24)==restored.batch(0,12)+restored.batch(12,12)
    assert order.epoch(1)!=first and len(order.coverage(first)['groups'])==5
