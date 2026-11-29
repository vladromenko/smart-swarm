"""The independent component pilot does not inherit mobile transport failures."""
from .attended_so101 import pilot_readiness
from .physical_story_source import story_readiness
from .contract import ProtocolError


def inspect(config):
    component = pilot_readiness(config)
    try:
        distributed = story_readiness(config)
    except (OSError, ValueError, ProtocolError) as error:
        distributed = {'scope':'read-only distributed story readiness',
                       'status':'SOFTWARE_READY_HARDWARE_UNAVAILABLE',
                       'ready_for_native_lease_check':False,'motion_requested':False,
                       'blocking_issues':[{'code':'DISTRIBUTED_UNAVAILABLE','reason':str(error)}]}
    return {'component':component,'distributed':distributed}
