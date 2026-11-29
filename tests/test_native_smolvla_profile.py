"""Load only configuration fixtures; no model allocation, fitting, or network access."""
from types import SimpleNamespace
import pytest
from smart_swarm import physical_training


@pytest.mark.parametrize('technical',[True,False])
def test_native_smolvla_technical_actions_match_the_reader_chunk(tmp_path,monkeypatch,technical):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies import factory
    config = SimpleNamespace(chunk_size=50,n_action_steps=50,num_steps=10,
                             resize_imgs_with_padding=(512,512))
    monkeypatch.setattr(PreTrainedConfig,'from_pretrained',lambda *_:config)
    weights,backbone = tmp_path/'weights',tmp_path/'backbone'
    weights.mkdir();backbone.mkdir();(backbone/'tokenizer.json').write_text('{}')
    captured = {}
    class Policy:
        @classmethod
        def from_pretrained(cls,path,*,config):
            captured.update(path=path,config=config)
            return cls()
        def float(self):
            return self
    monkeypatch.setattr(factory,'get_policy_class',lambda name:Policy)
    def processors(value,**kwargs):
        captured.update(processors=value,stats=kwargs['dataset_stats'])
        return 'pre','post'
    monkeypatch.setattr(factory,'make_pre_post_processors',processors)
    policy,pre,post = physical_training.policy_for('smolvla',{},technical=technical,weights=weights,backbone=backbone)
    assert captured['config'] is config and captured['processors'] is config
    assert config.chunk_size == (3 if technical else 50)
    assert config.n_action_steps == (1 if technical else 50)
    assert config.num_steps == (2 if technical else 10)
    assert tuple(config.resize_imgs_with_padding) == ((256,256) if technical else (512,512))
    assert config.device == 'cpu' and config.vlm_model_name == str(backbone)
    assert tuple(config.input_features['observation.state'].shape) == (6,)
    assert (pre,post) == ('pre','post')


def test_native_smolvla_requires_existing_local_tokenizer(tmp_path):
    with pytest.raises(ValueError,match='verified local initialization and tokenizer'):
        physical_training.smolvla_configuration({}, {}, True, tmp_path/'weights', tmp_path/'missing')
