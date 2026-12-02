"""Train official motor policies from verified native readers and explicitly recorded native statistics."""
from bisect import bisect_right
from pathlib import Path
import time
from .episode import atomic, load, sha
from .physical_motor_dataset import PhysicalMotorDataset, CAMERA_KEYS


class NativeTrainingData(PhysicalMotorDataset):
    def __init__(self, record, split, chunk_size, *, technical=False, profile=None):
        self.profile = profile
        super().__init__(record,split,chunk_size,technical=technical)
        self._source_groups = [row['scene_group_id'] for row in record['prefixes'] if row['split']==split]

    def __getitem__(self, index):
        row = super().__getitem__(index)
        import torch.nn.functional as functional
        if self.profile:
            return {key:value for key,value in row.items()
                    if key not in CAMERA_KEYS or key in self.profile['cameras']}
        for camera in CAMERA_KEYS:
            row[camera] = functional.interpolate(row[camera][None], size=(128,128), mode='bilinear', align_corners=False)[0]
        return row

    def identity(self, index):
        place = bisect_right(self._stops, index)
        previous = self._stops[place-1] if place else 0
        segment = self._episodes[place]
        return {'export': str(segment._native.root), 'native_dataset_row': segment.start + index - previous,
                'episode_prefix': place, 'prefix_local_row': index-previous,
                'scene_group_id': self._source_groups[place]}


def training_statistics(reader):
    import torch
    from torch.utils.data import DataLoader
    sums, squares, counts = {}, {}, {}
    for batch in DataLoader(reader, batch_size=8):
        values = {'observation.state': batch['observation.state'], 'action': batch['action'][:,0]}
        values.update({key: batch[key].permute(0,2,3,1).reshape(-1,3) for key in CAMERA_KEYS})
        for key, value in values.items():
            data = value.double()
            sums[key] = sums.get(key, 0) + data.sum(0)
            squares[key] = squares.get(key, 0) + data.square().sum(0)
            counts[key] = counts.get(key, 0) + len(data)
    stats = {}
    for key in sums:
        mean = sums[key]/counts[key]
        std = (squares[key]/counts[key]-mean.square()).clamp_min(1e-8).sqrt()
        shape = (3,1,1) if key in CAMERA_KEYS else (6,)
        stats[key] = {'mean': mean.float().reshape(shape), 'std': std.float().reshape(shape)}
    return stats


def policy_for(model, stats, *, technical=False, weights=None, backbone=None):
    if model=='act' and weights is not None and not technical:
        from .native_act_profile import load_policy
        return load_policy(weights)
    from lerobot.configs.types import PolicyFeature, FeatureType
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    inputs = {'observation.state': PolicyFeature(FeatureType.STATE, (6,)),
              **{key: PolicyFeature(FeatureType.VISUAL, (3,128,128)) for key in CAMERA_KEYS}}
    outputs = {'action': PolicyFeature(FeatureType.ACTION, (6,))}
    config = ACTConfig(input_features=inputs, output_features=outputs, device='cpu', chunk_size=3 if technical else 24,
                       n_action_steps=1 if technical else 6, dim_model=32 if technical else 128,
                       n_heads=4, dim_feedforward=64 if technical else 512, n_encoder_layers=1 if technical else 2,
                       n_decoder_layers=1, n_vae_encoder_layers=1, pretrained_backbone_weights=None)
    if model == 'smolvla':
        config = smolvla_configuration(inputs,outputs,technical,weights,backbone)
    elif model != 'act':
        raise ValueError('Unsupported native motor model')
    policy_type = get_policy_class(model)
    policy = policy_type.from_pretrained(str(weights), config=config) if weights else policy_type(config)
    pre, post = make_pre_post_processors(config, dataset_stats=stats)
    return policy.float(), pre, post


def smolvla_configuration(inputs, outputs, technical, weights, backbone):
    from lerobot.configs import PreTrainedConfig
    if weights is None or backbone is None or not (Path(backbone)/'tokenizer.json').is_file():
        raise ValueError('SmolVLA requires the verified local initialization and tokenizer')
    config = PreTrainedConfig.from_pretrained(str(weights))
    config.input_features, config.output_features, config.device = inputs, outputs, 'cpu'
    config.vlm_model_name = str(backbone)
    if technical:
        config.chunk_size, config.n_action_steps = 3, 1
        config.num_steps, config.resize_imgs_with_padding = 2, (256,256)
    return config


def native_train(corpus, output, *, model='act', technical=False, updates=1, wall_seconds=90,
                 weights=None, backbone=None, resume=False, batch_size=2, stop_after=None, validation_every=250):
    from .native_fit import initialize, run
    if not 1<=updates<=(2000 if model=='smolvla' else 5000) or not 1<=wall_seconds<=7200:
        raise ValueError('Native fit exceeds the original model update or wall cap')
    if not 1<=batch_size<=8 or validation_every<1 or (stop_after is not None and stop_after<1):
        raise ValueError('Invalid native batch, validation or stop boundary')
    options = dict(model=model,technical=technical,updates=updates,wall_seconds=wall_seconds,weights=weights,
                   backbone=backbone,resume=resume,batch_size=batch_size,stop_after=stop_after,validation_every=validation_every)
    cancel = output/'cancel.request'
    options['cancel_at_start'] = cancel.read_bytes() if cancel.exists() else None
    started = time.monotonic()
    ctx = initialize(corpus,output,options)
    ctx.elapsed += time.monotonic()-started
    return run(ctx,options)


def reload_evaluate(checkpoint, reader):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from .native_validation import evaluate
    if reader.profile:
        from so101_lab.policies import components
        components('act')
    config = PreTrainedConfig.from_pretrained(str(checkpoint))
    policy = get_policy_class(config.type).from_pretrained(str(checkpoint),config=config).eval()
    pre, post = make_pre_post_processors(config,pretrained_path=str(checkpoint))
    return evaluate(policy,pre,post,reader)
