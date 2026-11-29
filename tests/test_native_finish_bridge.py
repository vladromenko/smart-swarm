"""The installed native Finish fence is exercised with a labelled software fixture."""
import threading
import pytest


def test_installed_native_finish_preserves_other_session_and_is_idempotent():
    api = pytest.importorskip('so101_lab.lab_finish')
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    row = {'dataset_id':'fixture-dataset','session_id':'fixture-session','state':'recording','active':True}
    commands = []
    def command(value):
        commands.append(value)
        row.update(state='saving')
        return dict(row)
    api.install(app,lambda:dict(row),command,threading.Lock())
    with TestClient(app) as client:
        wrong = client.post('/api/lab/record/finish',json={'dataset_id':'other','session_id':'fixture-session'})
        assert wrong.status_code==409 and commands==[]
        body = {'dataset_id':'fixture-dataset','session_id':'fixture-session'}
        assert client.post('/api/lab/record/finish',json=body).status_code==200
        assert client.post('/api/lab/record/finish',json=body).status_code==200
        assert commands==['end']
