"""Reproducible group/episode interleaving with complete finite-epoch coverage."""
from collections import Counter, defaultdict
import random


class CorpusOrder:
    def __init__(self, identities, seed=3):
        if not identities:
            raise ValueError('Cannot sample an empty training cohort')
        self.identities, self.seed = identities, seed
        self.cached_epoch, self.cached_order = None,None

    def epoch(self, number):
        if self.cached_epoch==number:
            return self.cached_order
        rng = random.Random(self.seed + number)
        groups = defaultdict(lambda:defaultdict(list))
        for index, row in enumerate(self.identities):
            groups[row['scene_group_id']][row['episode_prefix']].append(index)
        pools = {}
        for group, episodes in groups.items():
            for items in episodes.values():
                rng.shuffle(items)
            keys = list(episodes)
            rng.shuffle(keys)
            pools[group] = [items[offset] for offset in range(max(map(len,episodes.values())))
                            for key in keys if offset<len(items:=episodes[key])]
        keys = list(pools)
        rng.shuffle(keys)
        self.cached_order = [items[offset] for offset in range(max(map(len,pools.values())))
                             for key in keys if offset<len(items:=pools[key])]
        self.cached_epoch = number
        return self.cached_order

    def batch(self, offset, size):
        result = []
        for cursor in range(offset,offset+size):
            epoch, place = divmod(cursor,len(self.identities))
            result.append(self.epoch(epoch)[place])
        return result

    def coverage(self, indices):
        return {'eligible_samples':len(self.identities),'unique_samples':len(set(indices)),
                'draws':len(indices),'complete_epochs':len(indices)//len(self.identities),
                'groups':dict(Counter(self.identities[i]['scene_group_id'] for i in indices)),
                'episodes':dict(Counter(str(self.identities[i]['episode_prefix']) for i in indices))}
