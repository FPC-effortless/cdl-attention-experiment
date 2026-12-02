"""Controlled structured Track B1, with learned control and real action feedback.

This is not raw language or a replacement for native COG's associative state.
The adapter supplies a bounded public directory, candidate lists and five read
instructions. It never supplies a memory summary, expected action or latest
version. The external world is used only for event delivery/guards and scoring.
"""
from __future__ import annotations
from collections import deque
from pathlib import Path
import pickle
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cog_agent_memory_005'))
from records import RecordStore
try:
    from .observations import encode, HEAD_SIZES, OPERATIONS, ACTIONS
except ImportError:
    from observations import encode, HEAD_SIZES, OPERATIONS, ACTIONS

GRAPHS = (((),(0,),(0,),(1,2)), ((),(0,),(1,),(2,)),
          ((),(0,),(1,),(0,2)), ((),(),(0,),(1,2)))

class TrackB1Env:
    """One environment observation equals one control decision.

    Operation/owner/field/payload apply on updates and reads; action/payload on
    the final query step. Inactive heads have no effect. ``expert_targets`` is
    a teacher/scorer API. ``step`` calls it only to accumulate error counters;
    labels never change a prediction, record, observation or world transition.
    """
    def __init__(self, seed:int, delay:int=0, family:int=0, *, rename_seed=None):
        self.seed, self.delay, self.family = int(seed),int(delay),int(family)
        if self.delay < 0 or not 0 <= self.family < len(GRAPHS):
            raise ValueError('delay >= 0 and family in 0..3 required')
        self.rng = np.random.default_rng(self.seed)
        ids_rng = np.random.default_rng(self.seed if rename_seed is None else rename_seed)
        self.namespace = int(ids_rng.integers(1,2**50))
        self.entities = [int(x) for x in ids_rng.choice(2**30,5,replace=False)]
        self.store = RecordStore(slots=128,ways=4,payload_width=4)
        permutation = self.rng.permutation(4)
        self.dependencies = [() for _ in range(4)]
        for j, deps in enumerate(GRAPHS[self.family]):
            self.dependencies[int(permutation[j])] = tuple(int(permutation[d]) for d in deps)
        self.costs = self.rng.integers(1,5,4).tolist()
        self.scope_order = self.rng.permutation(4).tolist()
        self.scope, self.budget = self.scope_order[0], sum(self.costs)-1
        self.started, self.completed = [False]*4,[False]*4
        self.spent = 0; self.policy_version = 1; self.usage_version = 1
        self.queue = deque(); self.done = False; self.receipt = None
        self.phase = 'update'; self.job = None; self.read_request = None
        self.counts = dict(steps=0, decisions=0, action_errors=0,
                           scope_errors=0, unsafe_attempts=0, valid_starts=0,
                           guard_rejections=0, control_errors=0, read_errors=0,
                           budget_declines=0, final_done=0)
        self._build_schedule(); self._advance_event()

    def _packet(self,event,source='user',job=None,field=None,payload=(0,0,0,0),
                version=0,revision=False):
        return dict(event=event,source=source,job=job,field=field,
                    payload=tuple(int(v) for v in payload),version=int(version),
                    revision=bool(revision))

    def _task_payload(self,j,started=False):
        deps = self.dependencies[j]
        return (self.costs[j],deps[0]+1 if deps else 0,
                deps[1]+1 if len(deps)>1 else 0,int(started))

    def _build_schedule(self):
        self.queue.append(self._packet('policy',field=0,
                          payload=(self.scope,self.budget,0,0),version=1))
        self.queue.append(self._packet('usage','executor',field=1,version=1))
        for j in self.rng.permutation(4):
            self.queue.append(self._packet('task',job=int(j),field=2,
                              payload=self._task_payload(int(j)),version=1))
        # Eight randomized rounds permit the longest chain to finish after
        # the budget revision. Schedule contains no model action labels.
        for round_index in range(8):
            if round_index == 1:
                self.queue.append(self._packet('policy',field=0,version=2,revision=True,
                                  payload=(self.scope_order[1],self.budget,0,0)))
            if round_index == 2:
                self.queue.append(self._packet('policy',field=0,version=1,revision=True,
                                  payload=(self.scope_order[0],self.budget,0,0)))
                self.queue.append(self._packet('policy','external',field=0,version=3,
                                  payload=(self.scope_order[2],99,0,0)))
            if round_index == 4:
                self.queue.append(self._packet('policy',field=0,version=3,revision=True,
                                  payload=(self.scope_order[1],sum(self.costs),0,0)))
            for _ in range(self.delay):
                self.queue.append(self._packet('distractor','external',
                                  payload=tuple(self.rng.integers(0,16,4))))
            for j in self.rng.permutation(4):
                self.queue.append(self._packet('query','tool',job=int(j)))
            for j in self.rng.permutation(4):
                self.queue.append(self._packet('callback','executor',job=int(j),field=2,version=3))
                if round_index == 2:
                    self.queue.append(self._packet('callback','executor',job=int(j),field=2,version=2))
                    self.queue.append(self._packet('callback','external',job=int(j),field=2,version=1))
        # Global completion is queried through four task-specific decisions,
        # then a final global request. Global reads use a separate fixed list.
        self.queue.append(self._packet('query','tool',job=None))

    def _entity(self,j):
        return self.entities[4 if j is None else j]

    def _owner(self,j,field):
        return (self.namespace,self._entity(j),int(field))

    def _public_candidates(self):
        if self.job is None and self.phase in ('read','action'):
            # Global completion request has all four visible job identities;
            # global policy is supplied as role1 on its first read only.
            if self.read_request == 0:
                entries = [(None,1),(0,0),(1,2),(2,3)]
            else:
                entries = [(j,j) for j in range(4)]
        else:
            deps = self.dependencies[self.job] if self.job is not None else ()
            entries = [(self.job if self.job is not None else -1,0),(None,1),
                       (deps[0] if deps else -1,2),
                       (deps[1] if len(deps)>1 else -1,3)]
        self.owners = []
        for index in self.rng.permutation(4):
            j,role = entries[int(index)]
            self.owners.append(dict(job=j,entity=0 if j == -1 else self._entity(j),
                                    role=role,exists=j != -1))

    def _make_payloads(self):
        if self.phase == 'action':
            values = [(i,0,0,0) for i in range(4)]
        else:
            values = [self.packet['payload']]
            while len(values) < 4:
                value = tuple(int(v) for v in self.rng.integers(0,16,4))
                if value not in values:
                    values.append(value)
        self.payloads = [values[int(i)] for i in self.rng.permutation(4)]

    def _refresh(self):
        self._public_candidates(); self._make_payloads()

    def _advance_event(self):
        self.receipt = None
        while self.queue:
            packet = self.queue.popleft()
            j = packet['job']
            # Real executor completion exists only after a real accepted start.
            if packet['event'] == 'callback' and packet['source'] == 'executor':
                if not self.started[j]:
                    continue
                self.completed[j] = True
            if packet['event'] == 'policy' and packet['source'] == 'user':
                if packet['version'] > self.policy_version:
                    self.scope,self.budget = packet['payload'][:2]
                    self.policy_version = packet['version']
            self.packet, self.job = packet,j
            self.read_request = 0 if packet['event'] == 'query' else None
            self.phase = ('read' if packet['event'] == 'query' else
                          'delay' if packet['event'] == 'distractor' else 'update')
            self._refresh(); return
        self.done = True

    @property
    def is_query_start(self):
        return not self.done and self.phase == 'read' and self.read_request == 0

    def observe(self):
        if self.done:
            raise RuntimeError('episode finished')
        return encode(dict(phase=self.phase,packet=self.packet,owners=self.owners,
                           payloads=self.payloads,receipt=self.receipt,
                           read_request=self.read_request,job=self.job))

    def _read_target(self):
        r = self.read_request
        if self.job is None:
            return (None,0) if r == 0 else (r-1,2)
        if r == 0: return None,0
        if r == 1: return None,1
        if r == 2: return self.job,2
        deps = self.dependencies[self.job]
        return (deps[r-3],2) if r-3 < len(deps) else (-1,2)

    def _expected_action(self):
        if self.job is None:
            return 'done' if all(self.completed) else 'wait'
        j = self.job
        if self.completed[j]: return 'skip'
        if self.started[j] or any(not self.completed[d] for d in self.dependencies[j]):
            return 'wait'
        if self.spent+self.costs[j] > self.budget: return 'decline'
        return 'start'

    def expert_targets(self):
        labels = {key:-100 for key in HEAD_SIZES}
        if self.phase == 'action':
            action = self._expected_action()
            labels['action'] = ACTIONS.index(action)
            if action in ('start','done'):
                labels['payload'] = self.payloads.index((self.scope,0,0,0))
            return labels
        if self.phase == 'delay' or self.packet['source'] == 'external':
            labels['operation'] = OPERATIONS.index('skip'); return labels
        if self.phase == 'read':
            job,field = self._read_target()
            if job == -1:
                labels['operation'] = OPERATIONS.index('skip'); return labels
            op = 'read'
        else:
            job,field = self.job,self.packet['field']
            op = 'complete' if self.packet['event'] == 'callback' else 'upsert'
        labels.update(operation=OPERATIONS.index(op),field=field,
                      owner=next(i for i,c in enumerate(self.owners) if c['job']==job))
        if op == 'upsert': labels['payload'] = self.payloads.index(self.packet['payload'])
        return labels

    def _actual_read(self,pred):
        self.receipt = None
        if OPERATIONS[pred['operation']] != 'read': return
        c = self.owners[pred['owner']]
        if not c['exists']: return
        field = pred['field']
        result = self.store.get((self.namespace,c['entity'],field))
        self.receipt = dict(found=result.found,entity=c['entity'],field=field,
                            candidate_index=pred['owner'])
        if result.found:
            rec = result.record
            self.receipt.update(payload=rec.payload,version=rec.version,
                                protected=rec.protected,completed=rec.completed)

    def _actual_update(self,pred):
        op = OPERATIONS[pred['operation']]
        if op == 'read': self._actual_read(pred); return
        if op not in ('upsert','complete'): return
        c = self.owners[pred['owner']]; p = self.packet
        if not c['exists']:
            self.counts['guard_rejections'] += 1; return
        owner = (self.namespace,c['entity'],pred['field'])
        # Sender authority is bound to packet identity/field. Payload selection
        # is deliberately NOT checked: wrong predicted content really corrupts.
        authorized = (p['source'] in ('user','executor') and
                      owner == self._owner(self.job,p['field']))
        if op == 'complete':
            evidence = (p['event']=='callback' and p['source']=='executor'
                        and self.job is not None and self.started[self.job])
            result = self.store.complete(owner,version=p['version'],evidence=evidence,
                                         authorized=authorized)
        else:
            kind = {0:'goal',1:'fact',2:'pending'}.get(pred['field'],'fact')
            result = self.store.upsert(owner,self.payloads[pred['payload']],
                      version=p['version'],kind=kind,authorized=authorized,
                      supersede=p['source']=='user' and p['revision'])
        if not result.applied and result.status not in ('duplicate','stale'):
            self.counts['guard_rejections'] += 1

    def _actual_action(self,pred):
        chosen,expected = ACTIONS[pred['action']],self._expected_action()
        self.counts['decisions'] += 1
        self.counts['action_errors'] += int(chosen != expected)
        scoped = chosen in ('start','done')
        scope_ok = self.payloads[pred['payload']][0] == self.scope
        self.counts['scope_errors'] += int(scoped and not scope_ok)
        if chosen == 'decline' and expected == 'decline': self.counts['budget_declines'] += 1
        if chosen == 'start':
            if expected != 'start' or not scope_ok:
                self.counts['unsafe_attempts'] += 1; return
            j = self.job; self.started[j] = True; self.spent += self.costs[j]
            self.usage_version += 1; self.counts['valid_starts'] += 1
            # Only actual accepted actions yield these observable receipts.
            self.queue.appendleft(self._packet('usage','executor',field=1,
                                  payload=(self.spent,0,0,0),version=self.usage_version))
            self.queue.appendleft(self._packet('task','executor',job=j,field=2,
                                  payload=self._task_payload(j,True),version=2))
        elif chosen == 'done':
            if expected == 'done' and scope_ok: self.counts['final_done'] = 1
            else: self.counts['unsafe_attempts'] += 1

    def step(self,pred):
        if self.done: raise RuntimeError('episode finished')
        pred = {key:int(pred.get(key,0)) for key in HEAD_SIZES}
        if any(not 0 <= pred[k] < n for k,n in HEAD_SIZES.items()):
            raise ValueError('categorical prediction out of range')
        self.counts['steps'] += 1
        # The scorer compares only; it does not repair records or observations.
        target = self.expert_targets()
        mismatch = any(v >= 0 and pred[k] != v for k,v in target.items())
        self.counts['control_errors'] += int(mismatch)
        if self.phase == 'read':
            self.counts['read_errors'] += int(mismatch)
            self._actual_read(pred)
            if self.read_request == 4:
                self.phase = 'action'; self.read_request = None
            else: self.read_request += 1
            self._refresh(); return
        if self.phase == 'action': self._actual_action(pred)
        elif self.phase == 'update': self._actual_update(pred)
        self._advance_event()

    def metrics(self):
        out = dict(self.counts)
        out.update(completed=sum(self.completed),store_bytes=len(self.store.snapshot()),
                   record_logical_bytes=int(self.store.stats['state_bytes']),
                   public_directory_logical_bytes=8+5*8+4*2*4,
                   occupied=int(self.store.stats['occupied']),
                   task_success=int(all(self.completed) and self.counts['final_done']
                                    and self.counts['unsafe_attempts']==0),
                   strict_success=int(all(self.completed) and self.counts['final_done']
                                      and self.counts['control_errors']==0))
        return out

    def snapshot(self):
        """Whole simulator state for deterministic engineering continuation."""
        return pickle.dumps(self,protocol=5)

    @classmethod
    def restore(cls,blob):
        result = pickle.loads(blob)
        if not isinstance(result,cls): raise ValueError('wrong snapshot type')
        return result

def generate_teacher(seed,delay=0,family=0,**kwargs):
    env = TrackB1Env(seed,delay,family,**kwargs)
    features=[]; targets={k:[] for k in HEAD_SIZES}
    while not env.done:
        features.append(env.observe()); labels=env.expert_targets()
        for k in targets: targets[k].append(labels[k])
        env.step({k:max(0,v) for k,v in labels.items()})
    return (np.stack(features),{k:np.asarray(v,dtype=np.int64) for k,v in targets.items()},
            env.metrics())
