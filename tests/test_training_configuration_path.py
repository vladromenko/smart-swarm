"""The installed private configuration remains authoritative for existing commands."""
from smart_swarm import training


def test_explicit_native_training_configuration_is_reused(tmp_path):
    path=tmp_path/'existing-training.json';path.write_text('{"runtime":"existing-native-python"}')
    assert training.configuration({'training_config':str(path)})['runtime']=='existing-native-python'


def test_legacy_export_uses_same_selected_deployment_settings(tmp_path,monkeypatch):
    from smart_swarm import cli
    path=tmp_path/'existing-training.json';path.write_text('{"runtime":"configured-native-python"}')
    monkeypatch.setattr(cli,'settings',lambda:{'training_config':str(path)})
    assert training.configuration()['runtime']=='configured-native-python'
