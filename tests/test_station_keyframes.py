"""Operator references use native exports and never acquire cameras or policy inputs."""
from hashlib import sha256
import pytest
from smart_swarm import lab_station_views


def test_keyframes_keep_native_provenance_and_missing_robot_is_independent(tmp_path,monkeypatch):
    folder=tmp_path/'so101-pilot/framing-previews/version-one';folder.mkdir(parents=True)
    def frame(config,robot):
        if robot=='tank':raise OSError('Offline observer')
        return b'\xff\xd8native\xff\xd9',{'robot_id':robot,'role':'front','source_age_ms':123,'source':'native observer'}
    monkeypatch.setattr(lab_station_views,'frame',frame)
    result=lab_station_views.capture({'data_root':tmp_path},folder)
    assert result['policy_input'] is False and 'tank/front' in result['missing_views']
    record,=result['views']
    assert record['robot_id']=='rosmaster' and record['source_age_ms']==123
    assert record['sha256']==sha256((folder/'rosmaster-front.jpg').read_bytes()).hexdigest()
    assert record['policy_input'] is False and record['purpose']=='operator_setup_only'


def test_setup_export_cannot_escape_approved_native_framing_root(tmp_path):
    with pytest.raises(ValueError,match='native operator framing'):
        lab_station_views.capture({'data_root':tmp_path},tmp_path/'unrelated')
