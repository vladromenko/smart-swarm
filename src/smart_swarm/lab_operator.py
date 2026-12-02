"""Additive operator metadata. Scientific phases and evidence stay with Smart Swarm."""
import time
from .lab_attempts import kind, allocation_id
from .lab_domain import session_state
from .episode import load

VERSION = 'smart-swarm.operator.v1'
PHASES = ('setup','prepare','prepared','record','save','observe','review','reset','retained')
STORY_PHASES = ('setup','placement','save_placement','mobile_lead_in','relocation','settled_capture','pending_reveal','review','reset','retained')
LABELS = {'start':'Prepare attempt','start_recording':'Start recording','finish_recording':'Finish and save',
          'stop_recording':'Stop recording','observe_pilot':'Confirm outcome','review_pilot':'Validate saved attempt',
          'mark':'Confirm observed event','start_mobile':'Start mobile evidence','grant_relocation':'Begin relocation',
          'predict':'Seal decision inputs','reveal':'Confirm evaluator outcome','review':'Review saved evidence',
          'refresh':'Check saved recording','replace_attempt':'Prepare replacement attempt','close_incomplete':'Retain interrupted attempt',
          'readiness':'Check readiness','capture_station':'Capture station views','confirm_station':'Confirm station views',
          'begin_attended_check':'Begin attended check','confirm_attended_check':'Confirm attended check'}


def phase_authority(task_kind, step):
    mobile = step in ('mobile_lead_in','relocation','settled_capture')
    recorder = 'explorer' if mobile else 'studio'
    controls = step in ('prepared','record','placement','placement_recording','attended_setup')
    return {'recorder':recorder,'event_time':('native saved frame timestamps; annotation does not infer an event'
            if task_kind in ('component_pilot','motor_demonstration','technical_hardware_check') else 'native Homebrain monotonic boundary at observation'),
            'annotation_time':'separate operator submission timestamp', 'control_target':'so101' if controls else None,
            'subject_robot':('so101' if task_kind in ('component_pilot','motor_demonstration','station','technical_hardware_check') else
                             'tank' if mobile else 'rosmaster' if step in ('pending_reveal','review','complete') else 'so101'),
            'requires_writer_recording':step in ('placement','record','placement_recording'),
            'permits_observation_with_studio_idle':mobile}


def operator_input(config, task, task_kind):
    from .so101_modes import selected,requirements
    if task_kind in ('component_pilot','motor_demonstration'):
        from .lab_pilot_mode import selection
        prepared_mode=selection(config,task)
        input_mode=prepared_mode['selected']
    else:
        input_mode='manual' if task_kind=='technical_hardware_check' else selected(config)
    mode_requirements = requirements(input_mode)
    if task_kind in ('component_pilot','motor_demonstration'):mode_requirements.update(bound=prepared_mode['bound'],source=prepared_mode['source'])
    if task_kind=='technical_hardware_check':mode_requirements['supported']=['manual']
    return input_mode,mode_requirements


def workflow(config, task, card, step, actions, context=None):
    task_kind = kind(card)
    input_mode,mode_requirements = operator_input(config,task,task_kind)
    state = session_state(config,task) or {}
    authority = phase_authority(task_kind,step)
    if card.get('control_preparation_allowed') is False:
        authority['control_target'] = None
    phase = {'placement_recording':'placement','preparing':'mobile_lead_in','complete':'review',
             'incomplete':'retained','rejected':'retained','attended_setup':'setup'}.get(step,step)
    recommended = card.get('recommended_action') or next((name for name in actions if name not in ('readiness','close_incomplete','stop_recording')),None)
    required_phase = None
    if task_kind in ('development','study','paired_control') and state.get('markers') is not None and state.get('card'):
        from .physical_story_source import story_phases
        ordered = story_phases(state)
        required_phase = next((value for value in ordered if value not in state['markers']),None)
    from .lab_motor import card_views, instructions
    return {'card_views':card_views(config) if task_kind=='motor_demonstration' else [],
            'version':VERSION,'task_kind':task_kind,'task_id':task,'allocation_id':allocation_id(config,task),
            'attempt_id':task if state else None,'parent_attempt_id':card.get('parent_attempt_id'),'attempt_number':card.get('attempt_number',1),
            'ordered_phases':list(('prepare','prepared','record','save','review') if task_kind=='technical_hardware_check'
                                 else PHASES if task_kind in ('station','component_pilot','motor_demonstration') else STORY_PHASES),
            'current_phase':phase,'journal_state':step,'recommended_action':recommendation(recommended,context or {},input_mode,task_kind),
            'phase_authority':authority,'required_phase':required_phase,
            'participants':participants(task_kind,authority,availability(config),input_mode),'input_mode':mode_requirements,
            'observation_fields':observation_fields(required_phase,task_kind,card.get('family')),
            'instructions':({**{key:card[key] for key in ('placement','relocation','withheld','reset') if key in card},
                             'recording_card':instructions(config,card)} if task_kind=='motor_demonstration' else
                            {key:card[key] for key in ('placement','relocation','withheld','reset') if key in card}),
            'source':{'authority':'Smart Swarm project journal','observed_unix_s':time.time(),'freshness':'current_project_read'},
            'review':state.get('review'),'observed_outcome':state.get('outcome_observation'),
            'setup_media':card.get('setup_media',[]),'native_recording_id':state.get('native_episode_id'),
            'capture_state':{'studio':state.get('raw_save',state.get('staged_studio_recording')),
                             'explorer_capture_id':state.get('fleet_capture_id')},
            'pending_work':(context or {}).get('pending_work',[]),'next_eligible_task':following(config,card)}


def recommendation(action, context,input_mode='leader',task_kind=None):
    requirements = {'start':['Current attended native qualification','Idle writer','Verified scene setup'],
        'start_recording':['Explicit operator start','Approved native '+input_mode+' control','Current native STOP generation'],
        'observe_pilot':['Completed exact native save','Native control stopped','Scene unchanged'],
        'mark':['Observe the current phase immediately','Use the phase recorder timing authority'],
        'replace_attempt':['Retained technical invalidity','Preserved source group and split'],
        'predict':['Finalized mobile archive','No evaluator reveal in decision inputs']}
    if task_kind=='technical_hardware_check':
        requirements = {'start':['Explicit user-attended agent authorization','Idle native controller and writer','Fresh native cameras and resources'],
            'start_recording':['Explicit manual Start control','Fresh native follower calibration, bounds and lease','Technical recording only; placement qualification remains separate'],
            'finish_recording':['Finish only the exact bound technical native episode'],
            'refresh':['Finalized exact native raw episode','No human outcome or scientific admission']}
    if task_kind in ('component_pilot','motor_demonstration') and input_mode=='leader':
        requirements['start']=['Idle native writer','Fresh native devices and cameras','Raw collection; scientific qualification remains separate']
    blockers = list(context.get('blockers',[])) if action=='start' else []
    if context.get('pending_work'):
        blockers.append('Wait for operation reconciliation before another side effect')
    return {'action':action,'label':LABELS.get(action,action),'prerequisites':requirements.get(action,[]),
            'blocked_reason':'; '.join(blockers) or None}


def following(config, card):
    if kind(card)=='technical_hardware_check':
        from .lab_attempts import registry
        child = next((row for row in registry(config)['attempts'] if row['parent_attempt_id']==card['task_id']),None)
        return {'task_id':child['attempt_id'] if child else None,
                'parent_attempt_id':child['parent_attempt_id'] if child else None,
                'coverage_gap':'Technical hardware check',
                'reason':'Open the registered technical replacement; preparation and Start remain explicit' if child else 'Technical hardware checks do not consume a scientific allocation'}
    from .lab_progress import next_task
    from .lab_cards import all_cards
    from .lab_pilot import pilot_cards
    from .so101_modes import selected
    if kind(card)=='station' and not card.get('component_ready_to_prepare') and selected(config)!='leader':
        return {'task_id':None,'reason':'Complete the attended SO101 check before preparing the pilot'}
    from .lab_motor import cards as motor_cards
    cards = motor_cards(config) if kind(card)=='motor_demonstration' else pilot_cards(config) if kind(card) in ('component_pilot','station') else all_cards(config)
    return next_task(config,cards)


def participants(task_kind, authority, observed=None,input_mode='leader'):
    roles = [('so101','agent technical hardware check' if task_kind=='technical_hardware_check' else 'placement witness',
              'studio','manual_joint_jog' if input_mode=='manual' else 'leader_arm')]
    if task_kind not in ('station','component_pilot','motor_demonstration','technical_hardware_check'):
        roles += [('tank','relocation witness','explorer','keyboard_or_gamepad'),
                  ('rosmaster','memory receiver','explorer','keyboard_or_gamepad')]
    return [{'robot_id':robot,'role':role,'recorder':recorder,'preparation_control_profile':control,
             'control_permitted_in_current_phase':authority['control_target']==robot,
             'availability':(observed or {}).get(robot,{'state':'unknown','reason':'Read existing native status'}),
             'status_authority':recorder,
             'observation_streams':['wrist','top'] if robot=='so101' else ['front']} for robot,role,recorder,control in roles]


def availability(config):
    path = config['data_root']/'lab/last-readiness.json'
    if not path.exists():
        return {}
    cached, stamp = load(path),path.stat().st_mtime
    component = cached.get('component',{})
    mobile = cached.get('distributed',{}).get('mobile_rgb_and_clocks',{}).get('roles',{})
    ready = {robot:{'state':'ready' if row.get('rgb_fresh') and row.get('clock_within_limit') else 'unavailable',
                    'evidence':row} for robot,row in mobile.items()}
    ready['so101'] = {'state':component.get('status','unknown'),'evidence':component.get('blocking_issues',[])}
    for value in ready.values():
        value.update(source=str(path),observed_unix_s=stamp,age_s=max(0,time.time()-stamp),
                     freshness='cached_recent' if time.time()-stamp<=30 else 'stale_recheck_native')
    return ready


def observation_fields(required_phase, task_kind, family=None):
    if task_kind=='technical_hardware_check':
        return []
    if required_phase=='relocation_closed':
        return [{'name':'observed_change','choices':['confirmed','different','unknown'],'meaning':'Observed carrier movement'},
                {'name':'assistance','choices':['human_relocation','attended_native_motion','none','unknown']}]
    assistance = ['attended_native_motion','manual_scene_assistance','unknown'] if task_kind in ('component_pilot','motor_demonstration') else ['attended_native_motion','human_hand_assistance','none','unknown']
    fields = [{'name':'outcome','argument':'outcome' if task_kind in ('component_pilot','motor_demonstration') else 'placement_outcome',
               'choices':['placement_succeeded','placement_failed','unknown'],
               'meaning':'Observed containment after release and withdrawal'},
              {'name':'assistance','choices':assistance,'argument_values':{} if task_kind in ('component_pilot','motor_demonstration') else {'unknown':None}}]
    if task_kind=='motor_demonstration':
        fields.append({'name':'reset_group','argument':'reset_group',
            'choices':['unknown','independent_manual_reset_before_group','same_existing_group'],
            'meaning':'Перед первой попыткой группы вручную восстановлена сцена; поздние дубли используют ту же группу.'})
    if family=='F3' and required_phase=='placement_closed':
        fields.append({'name':'observed_change','choices':['confirmed','different','unknown'],'meaning':'Observed cube removal'})
    return fields
