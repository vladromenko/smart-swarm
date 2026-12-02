"""Saved calibration continuity never substitutes for the original live qualification."""
from copy import deepcopy
import socket

import pytest

from smart_swarm import attended_so101 as attended, studio
from smart_swarm.episode import atomic, load, sha
from test_lab_setup_native_current import qualification


@pytest.fixture
def leader_after_manual(tmp_path, monkeypatch):
    config = {'data_root':tmp_path}
    native,receipt = qualification(config,'leader')
    native['native_saved_calibration'] = {'valid':True,'sha256':{'leader':'a'*64,'follower':'b'*64},
        'source':'validated_saved_calibration_files','live_readback':False,'checked_monotonic_ns':300}
    native['native_following_readback'].update(input_mode='manual',explicit_input_mode='manual',phase='manual')
    native['native_following_readback']['calibration_sha256']['leader'] = None
    native['native_calibration_readback']['leader'] = None
    native['native_calibration_readback_monotonic_ns']['leader'] = None
    def denied(*_args, **_kwargs):
        raise AssertionError('No hardware, network, service or process is permitted in this fixture')
    monkeypatch.setattr(socket.socket,'connect',denied)
    return config,native,receipt


def test_original_leader_receipt_survives_other_mode_omission_with_current_identical_saved_files(leader_after_manual):
    config,native,receipt = leader_after_manual
    original = sha(receipt)
    result = attended.attended_status(config,native,'leader')
    assert result['current'] and result['input_mode']=='leader'
    assert sha(receipt)==original
    assert native['native_calibration_readback']['leader'] is None
    assert native['native_following_readback']['calibration_sha256']['leader'] is None
    assert not attended.attended_status(config,native,'manual')['current']


@pytest.mark.parametrize('change',['invalid_files','changed_saved','missing_saved_hash','live_leader_changed',
    'live_follower_changed','same_mode','unknown_mode','implicit_other_mode','missing_files_report',
    'wrong_source','pretends_live','invalid_stamp','malformed_files_report'])
def test_missing_or_changed_calibration_cannot_be_hidden_by_an_other_mode_report(leader_after_manual, change):
    config,native,receipt = leader_after_manual
    saved = native['native_saved_calibration'];report = native['native_following_readback']
    if change=='invalid_files':saved['valid']=False
    if change=='changed_saved':saved['sha256']['leader']='c'*64
    if change=='missing_saved_hash':saved['sha256'].pop('leader')
    if change=='live_leader_changed':report['calibration_sha256']['leader']='c'*64
    if change=='live_follower_changed':report['calibration_sha256']['follower']='c'*64
    if change=='same_mode':report.update(input_mode='leader',explicit_input_mode='leader')
    if change=='unknown_mode':report.update(input_mode=None,explicit_input_mode=None)
    if change=='implicit_other_mode':report['explicit_input_mode']=None
    if change=='missing_files_report':native.pop('native_saved_calibration')
    if change=='wrong_source':saved['source']='unverified_cached_receipt'
    if change=='pretends_live':saved['live_readback']=True
    if change=='invalid_stamp':saved['checked_monotonic_ns']=False
    if change=='malformed_files_report':native['native_saved_calibration']=['not an object']
    original = sha(receipt)
    assert not attended.attended_status(config,native,'leader')['current']
    assert sha(receipt)==original


@pytest.mark.parametrize('change',['devices','boot','stop_generation','stop_unconfirmed','receipt_unconfirmed','receipt_window'])
def test_valid_saved_files_do_not_bypass_original_receipt_or_current_device_boot_stop_checks(leader_after_manual, monkeypatch, change):
    config,native,receipt = leader_after_manual
    if change=='devices':native['native_device_identities']['leader']='/dev/another-leader'
    if change=='boot':monkeypatch.setattr('smart_swarm.physical_story_source.homebrain_boot',lambda:'another-boot')
    if change=='stop_generation':native['native_stop_generation']=0
    if change=='stop_unconfirmed':native['native_stop_check_required']=True
    if change.startswith('receipt_'):
        record = load(receipt)
        if change=='receipt_unconfirmed':record['operator_confirmed_framing_tracking_and_stop']=False
        if change=='receipt_window':record['after']['native_following_readback']['last_sample_ns']=90
        atomic(receipt,record)
    original = sha(receipt)
    assert not attended.attended_status(config,native,'leader')['current']
    assert sha(receipt)==original


def test_legacy_live_matching_fixture_needs_no_saved_file_fallback(tmp_path):
    config = {'data_root':tmp_path}
    native,receipt = qualification(config,'leader')
    assert 'native_saved_calibration' not in native
    assert attended.attended_status(config,native,'leader')['current']


def test_native_status_reads_only_calibration_endpoint_without_promoting_it_to_live(monkeypatch):
    calls = []
    saved = {'valid':True,'sha256':{'leader':'a'*64,'follower':'b'*64},
             'source':'validated_saved_calibration_files','live_readback':False,'checked_monotonic_ns':300}
    raw = {'resources':{'device_inventory':{}},'jobs':[],'teleoperation':{'input_mode':'manual'},
           'recording':{},'preview':{},'hardware_stop_generation':1}
    def request(_config, path, body=None):
        assert body is None
        calls.append(path)
        return deepcopy(raw if path=='/api/status' else saved)
    monkeypatch.setattr(studio,'native_request',request)
    native = studio.native_status({'studio_origin':'fixture-native-only'})
    assert calls==['/api/status','/api/lab/calibration']
    assert native['native_saved_calibration']==saved
    assert native['native_calibration_readback']=={'leader':None,'follower':None}
    assert native['native_following_readback']['explicit_input_mode']=='manual'


def test_unavailable_saved_file_endpoint_is_explicitly_invalid(monkeypatch):
    def unavailable(_config, path):
        assert path=='/api/lab/calibration'
        raise OSError('Inert unavailable endpoint')
    monkeypatch.setattr(studio,'native_request',unavailable)
    result = studio.saved_calibration_status({})
    assert result['valid'] is False and result['live_readback'] is False


@pytest.mark.parametrize('response',[None,[],True])
def test_malformed_saved_file_endpoint_response_cannot_act_as_legacy_absence(monkeypatch, response):
    monkeypatch.setattr(studio,'native_request',lambda *_:response)
    result = studio.saved_calibration_status({})
    assert result['valid'] is False and result['live_readback'] is False
