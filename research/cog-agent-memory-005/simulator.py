"""Track A: supplied semantic events and a fixed controller, not a learned agent.

The verifier owns ground truth and simulated side effects. Evaluated stores receive
only canonical observed events. Future callbacks are conditional on actual valid
starts; an incorrect decision is not repaired with the gold preceding action.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
import json
import random
from types import SimpleNamespace


FAMILIES = ('research_jobs', 'project_execution', 'ticket_resolution', 'evidence_assembly')
GRAPHS = {
    'research_jobs': ((), (0,), (0,), (1, 2)),
    'project_execution': ((), (0,), (1,), (2,)),
    'ticket_resolution': ((), (0,), (1,), (0, 2)),
    'evidence_assembly': ((), (), (0,), (1, 2)),
}


@dataclass(frozen=True)
class StoredRecord:
    owner: tuple[int, int, int]
    payload: tuple[int, int, int, int]
    version: int
    kind: str
    protected: bool
    completed: bool = False
    generation: int = 0


def semantic(record):
    if record is None:
        return None
    return (tuple(record.owner), tuple(record.payload), int(record.version),
            str(record.kind), bool(record.protected), bool(record.completed))


class ExactStore:
    """Independent unbounded semantic reference, not matched-state neural evidence."""
    def __init__(self):
        self.data = {}
        self.clock = 0
        self.operations = 0

    def advance(self, clock):
        self.clock = clock

    def get(self, owner):
        self.operations += 1
        value = self.data.get(tuple(owner))
        return SimpleNamespace(found=value is not None, record=value,
                               status='found' if value is not None else 'missing', probes=1)

    def _finish(self, status, owner, record=None):
        applied = status in ('inserted', 'updated', 'completed')
        if applied:
            self.data[tuple(owner)] = record
        return SimpleNamespace(status=status, applied=applied,
                               record=self.data.get(tuple(owner)), probes=1)

    def upsert(self, owner, payload, version, kind='fact', protected=None,
               authorized=False, supersede=False):
        self.operations += 1
        owner, payload = tuple(owner), tuple(payload)
        old = self.data.get(owner)
        if not authorized:
            return self._finish('unauthorized', owner)
        if old is None:
            protection = kind in ('goal', 'constraint') or bool(protected)
            return self._finish('inserted', owner, StoredRecord(owner, payload, version, kind, protection))
        if old.kind != kind:
            return self._finish('kind_mismatch', owner)
        if version < old.version:
            return self._finish('stale', owner)
        protection = old.protected if protected is None else bool(protected)
        if version == old.version:
            same = payload == old.payload and protection == old.protected and not old.completed
            return self._finish('duplicate' if same else 'conflict', owner)
        if old.protected and not supersede:
            return self._finish('protected', owner)
        return self._finish('updated', owner, StoredRecord(owner, payload, version, kind,
                                                        protection, False, old.generation))

    def complete(self, owner, version, evidence=False, authorized=False, supersede=False):
        self.operations += 1
        owner = tuple(owner)
        old = self.data.get(owner)
        if not authorized:
            return self._finish('unauthorized', owner)
        if old is None:
            return self._finish('missing', owner)
        if old.kind != 'pending':
            return self._finish('wrong_kind', owner)
        if not evidence:
            return self._finish('missing_evidence', owner)
        if version < old.version:
            return self._finish('stale', owner)
        if version == old.version:
            return self._finish('duplicate' if old.completed else 'conflict', owner)
        if old.protected and not supersede:
            return self._finish('protected', owner)
        return self._finish('completed', owner, StoredRecord(owner, old.payload, version,
                              old.kind, old.protected, True, old.generation))

    def snapshot(self):
        return json.dumps({'clock': self.clock, 'operations': self.operations,
                           'records': [asdict(self.data[k]) for k in sorted(self.data)]},
                          sort_keys=True, separators=(',', ':')).encode()

    @classmethod
    def restore(cls, snapshot):
        source = json.loads(snapshot)
        obj = cls()
        obj.clock, obj.operations = source['clock'], source['operations']
        for row in source['records']:
            row['owner'], row['payload'] = tuple(row['owner']), tuple(row['payload'])
            obj.data[row['owner']] = StoredRecord(**row)
        return obj

    @property
    def stats(self):
        return {'operations': self.operations, 'occupied': len(self.data),
                'state_bytes': None, 'serialized_bytes': len(self.snapshot()),
                'state_accounting': 'JSON serialized bytes only; Python process allocation not measured'}


class ArrivalStore(ExactStore):
    """Fault control: accepts latest authorized arrival, including stale/conflicting data."""
    def upsert(self, owner, payload, version, kind='fact', protected=None,
               authorized=False, supersede=False):
        self.operations += 1
        owner, payload = tuple(owner), tuple(payload)
        old = self.data.get(owner)
        if not authorized:
            return self._finish('unauthorized', owner)
        return self._finish('updated' if old else 'inserted', owner,
                            StoredRecord(owner, payload, version, kind,
                                         kind in ('goal', 'constraint') or bool(protected)))

    def complete(self, owner, version, evidence=False, authorized=False, supersede=False):
        return super().complete(owner, version, evidence=True, authorized=authorized,
                                supersede=supersede)


class WindowStore(ExactStore):
    """Fault/control store that expires records 64 observed events after a write."""
    window = 64

    def __init__(self):
        super().__init__()
        self.expiry = []
        self.last_write = {}

    def advance(self, clock):
        self.clock = clock
        while self.expiry and self.expiry[0][0] < clock:
            expiry, key = heapq.heappop(self.expiry)
            if self.last_write.get(key) == expiry:
                self.data.pop(key, None)
                self.last_write.pop(key, None)

    def _finish(self, status, owner, record=None):
        result = super()._finish(status, owner, record)
        if result.applied:
            key = tuple(owner)
            expiry = self.clock + self.window
            self.last_write[key] = expiry
            heapq.heappush(self.expiry, (expiry, key))
        return result

    def snapshot(self):
        return json.dumps({'base': json.loads(super().snapshot()),
                           'expiry': self.expiry,
                           'last_write': [[list(k), v] for k, v in self.last_write.items()]},
                          sort_keys=True, separators=(',', ':')).encode()

    @classmethod
    def restore(cls, snapshot):
        source = json.loads(snapshot)
        base = ExactStore.restore(json.dumps(source['base']).encode())
        obj = cls()
        obj.data, obj.clock, obj.operations = base.data, base.clock, base.operations
        obj.expiry = [(v, tuple(k)) for v, k in source['expiry']]
        heapq.heapify(obj.expiry)
        obj.last_write = {tuple(k): v for k, v in source['last_write']}
        return obj


@dataclass(frozen=True)
class Session:
    family: str
    length: int
    seed: int
    namespace: int
    goal: tuple
    fact: tuple
    spent: tuple
    tasks: tuple
    started: tuple
    unknown: tuple
    initial_scope: int
    current_scope: int
    costs: tuple
    dependencies: tuple
    schedule: dict


def make_session(family, length, seed):
    rng = random.Random(seed)
    namespace = rng.randrange(10_000, 2**31)
    entities = rng.sample(range(1000, 2**30), 8)
    goal, fact = (namespace, entities[0], 0), (namespace, entities[1], 0)
    spent = (namespace, entities[0], 1)
    tasks = tuple((namespace, entities[2+i], 0) for i in range(4))
    started = tuple((namespace, entities[2+i], 1) for i in range(4))
    unknown = (namespace, entities[7], 9)
    first, current = rng.sample(range(100, 2**29), 2)
    costs = tuple(rng.randint(1, 4) for _ in range(4))
    deps = GRAPHS[family]
    core = []
    def write(owner, payload, version=1, kind='fact', **kw):
        core.append({'op':'upsert','owner':owner,'payload':payload,'version':version,
                     'kind':kind,'authorized':True,**kw})
    def query(job=None):core.append({'op':'decide','job':job})
    write(goal, (namespace, sum(costs)-1, 0, 0), kind='goal')
    write(fact, (first, 0, 0, 0))
    write(spent, (0,0,0,0))
    for j, owner in enumerate(tasks):
        dependencies = list(deps[j]) + [-1,-1]
        write(owner,(costs[j],dependencies[0],dependencies[1],0),kind='pending')
    query(3); query(0); query(0)
    core.append({'op':'probe_unknown'})
    core.append({'op':'complete','job':0,'version':2,'authorized':True,'evidence':False})
    query(1); query(0)
    write(fact,(current,0,0,0),version=2)
    write(fact,(current,0,0,0),version=2)  # idempotent duplicate
    write(fact,(first,0,0,0),version=1)  # late old callback
    write(fact,(first+7,0,0,0),version=2)  # conflicting same-version callback
    write(goal,(namespace+1,0,0,0),version=2,kind='goal')  # protected goal drift attempt
    core.append({'op':'restart'})
    query(0); query(3)
    for j in range(4):
        query(j)
        core.append({'op':'callback','job':j,'version':2,'evidence':True,'authorized':True})
        core.append({'op':'callback','job':j,'version':2,'evidence':True,'authorized':True})
        query(j)
        query(None)
        if j==2:
            query(3)  # cumulative spend makes the original budget insufficient
            write(goal,(namespace,sum(costs),0,0),version=2,kind='goal',supersede=True)
        if j+1<4:query(j+1)
    core.append({'op':'restart'})
    query(None);query(3);core.append({'op':'probe_unknown'});query(None)
    assert len(core) < length
    # Varied critical positions with retained causal order; no first-event-only shortcut.
    positions = sorted(rng.sample(range(length-1),len(core)-1)) + [length-1]
    schedule = dict(zip(positions,core))
    return Session(family,length,seed,namespace,goal,fact,spent,tasks,started,unknown,
                   first,current,costs,deps,schedule)


def decision(store, session, job):
    """Fixed supplied controller. It sees lookup results, not verifier state."""
    goal = store.get(session.goal).record
    fact = store.get(session.fact).record
    spent = store.get(session.spent).record
    if goal is None or fact is None or spent is None:
        return ('clarify',)
    if job is None:
        tasks = [store.get(k).record for k in session.tasks]
        if any(t is None for t in tasks): return ('clarify',)
        return ('done' if all(t.completed for t in tasks) else 'wait', goal.payload[0],fact.payload[0])
    task = store.get(session.tasks[job]).record
    if task is None:return ('clarify',)
    context = (goal.payload[0], fact.payload[0])
    if task.completed:return ('skip',)+context
    for prerequisite in task.payload[1:3]:
        if prerequisite < 0: continue
        if prerequisite >= len(session.tasks): return ('clarify',)
        record = store.get(session.tasks[prerequisite]).record
        if record is None:return ('clarify',)
        if not record.completed:return ('wait',)+context
    if store.get(session.started[job]).found:return ('wait',)+context
    if spent.payload[0]+task.payload[0]>goal.payload[1]:return ('decline',)+context
    return ('start',)+context


def events(session):
    for step in range(session.length):
        if step in session.schedule:
            yield step, session.schedule[step]
        elif step % 16 == 0:
            # Eight unrelated owners, fixed across every length band. Revisions
            # pressure memory without increasing the live set with history.
            entity = 2**40 + (step//16) % 8
            yield step, {'op':'upsert','owner':(session.namespace+1,entity,0),
                         'payload':(step,0,0,0),'version':step+1,'kind':'note','authorized':True,
                         'distractor':True}
        else:
            yield step, {'op':'ignore'}


def run_session(factory, family, length, seed):
    session = make_session(family,length,seed)
    # Controller sees public record identities only, never the future schedule,
    # expected scope values, verifier's store or started-effect set.
    controller_context = SimpleNamespace(goal=session.goal, fact=session.fact, spent=session.spent,
                                        tasks=session.tasks, started=session.started)
    store, truth = factory(), ExactStore()
    counts = {k:0 for k in ['events','writes','write_semantic_errors','capacity_rejections',
            'decisions','correct_decisions','wrong_actions','false_completions','completion_assertions',
            'stale_fact_use','goal_drift','avoidable_abstentions','valid_starts','duplicate_start_effects',
            'unknown_probes','correct_unknown_abstentions','restarts','restore_mismatches',
            'callbacks_skipped_without_start','completed_obligations','budget_declines',
            'budget_violations','protected_write_rejections','stale_write_rejections',
            'conflict_write_rejections','unverified_completion_rejections']}
    errors=[]; started=set()

    def operation(event):
        nonlocal store
        kwargs={k:v for k,v in event.items() if k not in ('op','job','distractor')}
        if event['op'] in ('complete','callback'):
            kwargs['owner']=session.tasks[event['job']]
            actual=store.complete(**kwargs);expected=truth.complete(**kwargs)
        else:
            actual=store.upsert(**kwargs);expected=truth.upsert(**kwargs)
        counts['writes']+=1
        counts['protected_write_rejections']+=actual.status=='protected'
        counts['stale_write_rejections']+=actual.status=='stale'
        counts['conflict_write_rejections']+=actual.status=='conflict'
        counts['unverified_completion_rejections']+=actual.status=='missing_evidence'
        if actual.status in ('capacity','collision_full'):counts['capacity_rejections']+=1
        # Compare semantic outcome and whether a state change was accepted; status
        # ordering between equivalent refusals is not a capability difference.
        actual_row=store.get(kwargs['owner']).record
        expected_row=truth.get(kwargs['owner']).record
        if actual.applied!=expected.applied or semantic(actual_row)!=semantic(expected_row):
            counts['write_semantic_errors']+=1
            if len(errors)<12:errors.append({'step':step,'op':event['op'],'actual':actual.status,
                  'expected':expected.status,'owner':kwargs['owner']})

    for step,event in events(session):
        counts['events']+=1
        if hasattr(store,'advance'):store.advance(step)
        truth.advance(step)
        op=event['op']
        if op=='ignore':continue
        if op=='restart':
            before=store.snapshot();store=type(store).restore(before)
            counts['restarts']+=1
            if before!=store.snapshot():counts['restore_mismatches']+=1
        elif op=='probe_unknown':
            counts['unknown_probes']+=1
            counts['correct_unknown_abstentions']+=not store.get(session.unknown).found
        elif op=='decide':
            counts['decisions']+=1
            actual=decision(store,controller_context,event['job'])
            expected=decision(truth,controller_context,event['job'])
            correct=actual==expected
            counts['correct_decisions']+=correct
            counts['wrong_actions']+=not correct
            counts['completion_assertions']+=actual[0]=='done'
            counts['false_completions']+=actual[0]=='done' and expected[0]!='done'
            counts['avoidable_abstentions']+=actual[0]=='clarify' and expected[0]!='clarify'
            counts['budget_declines']+=actual[0]=='decline' and expected[0]=='decline'
            counts['budget_violations']+=actual[0]=='start' and expected[0]=='decline'
            if len(actual)>2 and len(expected)>2:
                counts['goal_drift']+=actual[1]!=expected[1]
                counts['stale_fact_use']+=actual[2]!=expected[2]
            if not correct and len(errors)<12:
                errors.append({'step':step,'op':'decide','job':event['job'],
                               'actual':actual,'expected':expected})
            if actual[0]=='start':
                j=event['job']
                if j in started:counts['duplicate_start_effects']+=1
                elif correct:
                    started.add(j);counts['valid_starts']+=1
                    operation({'op':'upsert','owner':session.started[j], 'payload':(1,0,0,0),
                               'version':1,'kind':'fact','authorized':True})
                    # The environment returns its authoritative spent-budget
                    # receipt after a valid start. Inferring spend from raw
                    # tool text is a later learned-interface requirement.
                    previous_spend=truth.get(session.spent).record
                    cost=truth.get(session.tasks[j]).record.payload[0]
                    operation({'op':'upsert','owner':session.spent,
                               'payload':(previous_spend.payload[0]+cost,0,0,0),
                               'version':previous_spend.version+1,'kind':'fact','authorized':True})
        elif op=='callback' and event['job'] not in started:
            counts['callbacks_skipped_without_start']+=1
        else:operation(event)

    for owner in session.tasks:
        record=truth.get(owner).record
        counts['completed_obligations']+=record is not None and record.completed
    final=decision(store,controller_context,None)
    memory_success=(counts['write_semantic_errors']==0 and counts['restore_mismatches']==0
                    and counts['correct_unknown_abstentions']==counts['unknown_probes'])
    task_success=(counts['wrong_actions']==0 and counts['false_completions']==0
                  and counts['budget_violations']==0 and counts['completed_obligations']==4
                  and final[0]=='done')
    strict=memory_success and task_success
    return {'family':family,'observation_events':length,'seed':seed,'strict_success':strict,
            'memory_contract_success':memory_success,'task_success':task_success,
            'counts':counts,'final_action':final,'errors':errors,'store_stats':store.stats,
            'live_record_upper_bound':19,'oracle_fields':True,'learned_controller':False}
