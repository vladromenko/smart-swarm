"""Versioned operator setup keyframes from existing native observer exports only."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import time
from urllib.request import Request, ProxyHandler, build_opener
from .episode import atomic
from .platform_client import NoRedirect


def frame(config, robot):
    origin=config['explorer_origin']
    if origin!='http://127.0.0.1:8030':raise ValueError('Unexpected native observer origin')
    request=Request(origin+'/api/lab/'+robot+'/frame.jpg')
    started=time.monotonic_ns()
    with build_opener(ProxyHandler({}),NoRedirect()).open(request,timeout=3) as response:
        content=response.read(2_000_001)
        age=float(response.headers['X-Frame-Age-Ms'])+(time.monotonic_ns()-started)/1e6
        if not math.isfinite(age) or not 0<=age<=500 or len(content)>2_000_000 or not content.startswith(b'\xff\xd8'):
            raise ValueError('Native '+robot+' setup keyframe is stale or invalid')
        return content,{'robot_id':robot,'role':'front','source_age_ms':age,
            'source':'existing native '+robot+' observer export','sequence':response.headers.get('X-Frame-Sequence'),
            'native_metadata':json.loads(response.headers.get('X-Frame-Metadata','{}'))}


def capture(config, directory):
    directory=directory.resolve()
    if not directory.is_relative_to((config['data_root']/'so101-pilot/framing-previews').resolve()):
        raise ValueError('Setup keyframes must remain in the native operator framing export')
    views,missing=[],{}
    for robot in ('tank','rosmaster'):
        try:
            content,metadata=frame(config,robot)
            path=directory/(robot+'-front.jpg')
            path.write_bytes(content)
            views.append({**metadata,'file':str(path),'sha256':sha256(content).hexdigest(),
                'captured_at':datetime.now(timezone.utc).isoformat(),'policy_input':False,'purpose':'operator_setup_only'})
        except (OSError,ValueError,KeyError) as error:
            missing[robot+'/front']=str(error)
    result={'views':views,'missing_views':missing,'policy_input':False}
    atomic(directory/'mobile-setup.json',result)
    return result
