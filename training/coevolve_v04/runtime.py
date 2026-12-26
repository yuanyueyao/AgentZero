"""Generic v0.4 host: no task-specific transition model or seed environment."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import re
from training.coevolve_v04.interpreter import Interpreter, parse_code


def strict_json(text):
    def pairs(xs):
        out = {}
        for k, v in xs:
            if k in out: raise ValueError('duplicate JSON key')
            out[k] = v
        return out
    value = json.loads(text, object_pairs_hook=pairs)
    demand_utf8_json(value, 'JSON strings must be valid UTF-8 text')
    return value


def demand_utf8_json(value, message):
    # json.loads accepts escaped, unpaired surrogates. Rust tokenizers cannot
    # encode them, and UTF-8 trajectory logs cannot write them either. Validate
    # this generic wire contract before echoing model-controlled text; never
    # replace characters in an environment observation or an action.
    try:
        json.dumps(value, ensure_ascii=False).encode('utf-8')
    except UnicodeEncodeError as error:
        raise ValueError(message) from error


def demand(value, message):
    if not value: raise ValueError(message)


def template(path):
    blocks = re.findall(r'```text\n(.*?)\n```', Path(path).read_text(), re.S)
    if len(blocks) == 2: return 'System:\n'+blocks[0]+'\n\nUser:\n'+blocks[1]+'\n\nAssistant:\n'
    return blocks[0]


def parse_environment(raw, progress=None, require_think=False):
    progress = progress or (lambda stage: None)
    demand(len(raw) <= 100000, 'output size')
    if require_think:
        # The current co-evolution protocol treats the reasoning block as a
        # required, closed output section.  Keep the default backward
        # compatible so historical pools and audits remain reproducible.
        demand(raw.count('<think>') == raw.count('</think>') == 1,
               'required think tags')
        think = re.match(r'\s*<think>(.*?)</think>\s*', raw, re.S)
        demand(think is not None, 'required think block')
        demand(think.group(1).strip(), 'empty think block')
        progress('think')
        envelope = (r'\s*<think>.*?</think>\s*'
                    r'<environment_spec>(.*?)</environment_spec>\s*'
                    r'<environment_code>(.*?)</environment_code>\s*')
    else:
        envelope = (r'\s*(?:<think>.*?</think>\s*)?'
                    r'<environment_spec>(.*?)</environment_spec>\s*'
                    r'<environment_code>(.*?)</environment_code>\s*')
    m = re.fullmatch(envelope, raw, re.S)
    demand(m is not None, 'environment envelope')
    for tag in ('environment_spec','environment_code'):
        demand(raw.count('<'+tag+'>') == raw.count('</'+tag+'>') == 1, 'duplicate tags')
    demand(raw.count('<think>') == raw.count('</think>') <= 1,'think tags')
    progress('envelope')
    spec, code = strict_json(m[1]), m[2].strip()
    progress('json')
    demand(type(spec) is dict and set(spec)=={'spec_version','env_id','task','tools','max_steps'}, 'spec fields')
    demand(spec['spec_version'] in ('0.4', 'gym-style-v1') and type(spec['max_steps']) is int and 4 <= spec['max_steps'] <= 16,'version or step budget')
    demand(type(spec['env_id']) is str and 0<len(spec['env_id'])<=64, 'env_id')
    demand(type(spec['task']) is str and 0<len(spec['task'].strip())<=4096,'task')
    demand(type(spec['tools']) is list and 1<=len(spec['tools'])<=6,'tools')
    names=[]
    for t in spec['tools']:
        demand(type(t) is dict and set(t)=={'name','description','parameters'},'tool fields')
        demand(type(t['name']) is str and 0<len(t['name'])<=64,'tool name')
        demand(type(t['description']) is str and 0<len(t['description'])<=4096,'tool description')
        names.append(t['name']);p=t['parameters']
        demand(type(p) is dict and set(p)=={'type','properties','required','additionalProperties'},'parameter schema')
        demand(p['type']=='object' and p['additionalProperties'] is False,'parameter object')
        demand(type(p['properties']) is dict and len(p['properties'])<=8,'properties')
        demand(type(p['required']) is list and all(type(k) is str for k in p['required']) and len(set(p['required']))==len(p['required']) and set(p['required'])<=set(p['properties']),'required')
        for prop in p['properties'].values():
            demand(type(prop) is dict and 'type' in prop and set(prop)<={'type','description','enum'},'property')
            demand(prop['type'] in ('string','integer','boolean'),'property type')
            if 'enum' in prop:
                ty={'string':str,'integer':int,'boolean':bool}[prop['type']]
                demand(type(prop['enum']) is list and 0<len(prop['enum'])<=128 and all(type(x) is ty for x in prop['enum']),'enum')
    demand(len(set(names))==len(names),'duplicate tool names')
    progress('schema')
    # Distinguish real Python syntax errors from code that is valid Python but
    # uses a construct outside the restricted subset (for example import).
    try:
        ast.parse(code)
    except SyntaxError:
        pass
    else:
        progress('python_parse')
    if spec['spec_version'] == 'gym-style-v1':
        from training.gym_style.compiler import lower_class
        lower_class(code)
    else:
        tree=parse_code(code)
        fns={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        demand('is_success' in fns and [a.arg for a in fns['is_success'].args.args]==['state'],'is_success signature')
    progress('syntax')
    return spec,code


def parse_action_optional_think(raw):
    m=re.fullmatch(r'\s*(?:<think>.*?</think>\s*)?<tool_call>(.*?)</tool_call>\s*',raw,re.S)
    demand(m is not None,'expected optional think and one tool_call')
    demand(raw.count('<tool_call>')==raw.count('</tool_call>')==1,'tool_call tags')
    demand(raw.count('<think>')==raw.count('</think>')<=1,'think tags')
    a=strict_json(m[1]);demand(type(a) is dict and set(a)=={'name','arguments'},'action fields')
    demand(type(a['name']) is str and type(a['arguments']) is dict,'action types')
    return a


def agent_format_diagnostics(raw):
    """Compare to the original fullmatch contracts without changing actions."""
    try:
        parse_action_optional_think(raw)
        optional = True
    except (ValueError, TypeError):
        optional = False
    thought = re.fullmatch(r'\s*<think>(.*?)</think>\s*<tool_call>.*?</tool_call>\s*', raw, re.S)
    required = optional and thought is not None and bool(thought[1].strip())
    return dict(legacy_exact_format=required, legacy_optional_exact_format=optional)


def parse_action(raw):
    """Required closed thought and one action; surrounding text is allowed."""
    demand(raw.count('<think>') == raw.count('</think>') == 1, 'required one closed think block')
    demand(raw.count('<tool_call>') == raw.count('</tool_call>') == 1, 'one closed tool_call block')
    thought = re.search(r'<think>(.*?)</think>', raw, re.S)
    call = re.search(r'<tool_call>(.*?)</tool_call>', raw, re.S)
    demand(thought is not None and bool(thought[1].strip()), 'required nonempty agent think block')
    demand(call is not None and thought.end() <= call.start(), 'think must close before tool_call')
    # Reuse the identical original JSON field/type/duplicate-key rules.
    return parse_action_optional_think(call.group(0))


def action_parser_protocol():
    return dict(version='first-parseable-tool-block-required-think-text-tolerant-v3', strict_format='one nonempty closed think followed by one closed tool_call; surrounding text and fences allowed',
                execution='strict first; otherwise first complete block passing original JSON/action fields',
                multiple_blocks='first structurally parseable; do not skip schema-rejected actions',
                wrappers_allowed=True, repair_incomplete_tags=False, repair_json=False,
                tool_schema_validation_unchanged=True, format_reward_uses_strict_only=True,
                rejected_turns_consume_budget=True, extra_retries=False)


def parse_action_for_execution(raw):
    """Keep strict scoring separate from recovering a single execution action."""
    diagnostics = agent_format_diagnostics(raw)
    try:
        action = parse_action(raw)
        return action, dict(**diagnostics, text_tolerant_format_rescue=not diagnostics["legacy_exact_format"],
                            strict_format=True, execution_parse_valid=True,
                            recovered=False, parse_mode='strict')
    except (ValueError, TypeError) as error:
        original_error = str(error)
    matches = list(re.finditer(r'<tool_call>(.*?)</tool_call>', raw, re.S))
    for index, match in enumerate(matches):
        try:
            action = parse_action_optional_think(match.group(0))
        except (ValueError, TypeError):
            continue
        return action, dict(**diagnostics, text_tolerant_format_rescue=False,
                            strict_format=False, execution_parse_valid=True, recovered=True,
                            parse_mode='first_parseable_tool_block', selected_tool_call=index,
                            tool_call_span=list(match.span()), complete_tool_call_blocks=len(matches),
                            strict_format_error=original_error)
    raise ValueError(original_error)


PROPERTY_TYPES={'string':str,'integer':int,'boolean':bool}


def action_schema_error(action,tools):
    """Check one parsed action against the environment's own declared tool schema.

    Generic by construction: the host has no transition model and no task
    knowledge, it only enforces the contract the environment itself published.
    Generated step() code cannot be trusted to reject unknown or mistyped
    arguments, and an agent that trains against a permissive host learns tool
    calls that real benchmarks reject.
    """
    by_name={tool['name']:tool for tool in tools}
    if action['name'] not in by_name:return 'unknown tool: '+action['name']
    parameters=by_name[action['name']]['parameters'];properties=parameters['properties']
    arguments=action['arguments']
    for key in arguments:
        if key not in properties:return 'unexpected argument: '+key
    for key in parameters['required']:
        if key not in arguments:return 'missing required argument: '+key
    for key,value in arguments.items():
        spec=properties[key];expected=PROPERTY_TYPES[spec['type']]
        if type(value) is not expected:return 'argument type mismatch: '+key
        if 'enum' in spec and value not in spec['enum']:return 'argument outside enum: '+key
    return None


class Episode:
    def __new__(cls, raw, seed=0):
        # Version dispatch only. Existing 0.4 worlds keep their original path;
        # all frozen runs carry their own unmodified implementation.
        if cls is Episode:
            match = re.search(r'<environment_spec>(.*?)</environment_spec>', raw, re.S)
            if match:
                try:
                    spec = strict_json(match.group(1))
                except (ValueError, TypeError):
                    spec = None
                if type(spec) is dict and spec.get('spec_version') == 'gym-style-v1':
                    from training.gym_style.runtime import GymEpisode
                    return GymEpisode(raw, seed)
        return super().__new__(cls)

    def __init__(self,raw,seed=0):
        self.spec,self.code=parse_environment(raw)
        self.runtime=Interpreter(self.code)
        self.trace=[];self.finished=False;self.error=None;self.success=False
        self.parsed=0;self.valid=0
        self.result=self.output('reset',seed)
        demand(not self.check_success(),'already successful at reset')

    def output(self,name,value):
        self.runtime.fuel=50000
        r=self.runtime.invoke(name,value)
        expected={'state','observation'}|({'action_valid'} if name=='step' else set())
        demand(type(r) is dict and set(r)==expected,'runtime return fields')
        demand(type(r['state']) is dict and type(r['observation']) is str and 0<len(r['observation'])<=8192,'state or observation type')
        if name=='step':demand(type(r['action_valid']) is bool,'action_valid type')
        # Type/size bound only: no task-specific interpretation of state.
        demand(len(json.dumps(r))<=65536,'runtime result size')
        demand_utf8_json(r, 'runtime result strings must be valid UTF-8 text')
        return r

    def check_success(self):
        self.runtime.fuel=50000
        state=copy.deepcopy(self.result['state']);before=copy.deepcopy(self.runtime.globals)
        success=self.runtime.call('is_success',[state])
        demand(type(success) is bool,'is_success must return bool')
        demand(state==self.result['state'] and before==self.runtime.globals,'is_success mutated state')
        return success

    def advance(self,raw):
        rec={'raw_output':raw,'before':copy.deepcopy(self.result['state'])}
        try:a,metadata=parse_action_for_execution(raw)
        except (ValueError,TypeError) as e:
            rec.update(format_valid=False,strict_format=False,execution_parse_valid=False,
                       recovered=False,error=str(e));self.trace.append(rec)
            return 'Action format error. Return exactly one valid tool_call JSON block.\nObservation: '+self.result['observation']
        self.parsed+=int(metadata['strict_format'])
        rec.update(metadata,format_valid=metadata['strict_format'],action=a)
        schema_error=action_schema_error(a,self.spec['tools'])
        if schema_error:
            rec.update(schema_valid=False,error=schema_error);self.trace.append(rec)
            return ('Action rejected: '+schema_error+'. Use exactly one available tool and only the arguments its '
                    'parameters declare.\nObservation: '+self.result['observation'])
        rec.update(schema_valid=True)
        try:
            self.result=self.output('step',a);self.success=self.check_success()
            rec.update(actual=copy.deepcopy(self.result),success=self.success)
            self.valid+=int(self.result['action_valid'])
            self.finished=self.success
        except Exception as e:
            self.error=type(e).__name__+': '+str(e);self.finished=True;rec['runtime_error']=self.error
        self.trace.append(rec)
        return 'Observation: '+self.result['observation']+'\nAction accepted: '+str(self.result.get('action_valid',False))

    def summary(self, reward_weights=None, loop_penalty=0.0):
        """Episode outcome plus the scalar the trainer optimises.

        The default split (0.1 format / 0.1 accepted action / 0.8 terminal
        success) is the graded objective.  ``reward_weights`` lets a cold start
        put more mass on the dense terms while an untrained policy almost never
        reaches the terminal goal, which is the same ordering the environment
        side uses (shell before executable).
        """
        if type(loop_penalty) not in (int, float) or loop_penalty < 0:
            raise ValueError('loop_penalty must be nonnegative')
        format_weight, accepted_weight, success_weight = reward_weights or (0.1, 0.1, 0.8)
        n=max(1,len(self.trace))
        base_reward=0.0 if self.error else (format_weight*self.parsed/n
                                            +accepted_weight*self.valid/n
                                            +success_weight*int(self.success))
        loop_fraction = repeated_action_excess_fraction(self.trace)
        applied_penalty = 0.0 if self.error else min(base_reward, loop_penalty*loop_fraction)
        reward=max(0.0, base_reward-applied_penalty)
        return dict(success=self.success,runtime_error=self.error,turns=len(self.trace),
                    parsed_actions=self.parsed,accepted_actions=self.valid,
                    strict_format_actions=self.parsed,
                    execution_parse_actions=sum(t.get('execution_parse_valid',t.get('format_valid')) is True for t in self.trace),
                    recovered_actions=sum(t.get('recovered') is True for t in self.trace),
                    base_reward=base_reward,repeated_action_excess_fraction=loop_fraction,
                    loop_penalty=applied_penalty,reward=reward,trace=self.trace)


def repeated_action_excess_fraction(trace, warmup_run=2):
    """Measure generic consecutive action loops without task-specific labels.

    Only schema-valid parsed actions participate.  A run of two identical
    actions is allowed; each additional identical action contributes one unit
    to the numerator.  The metric is a trajectory diagnostic and an optional
    reward term, never a semantic success judge.
    """
    if type(warmup_run) is not int or warmup_run < 1:
        raise ValueError('warmup_run must be a positive integer')
    n=max(1,len(trace)); excess=0; previous=None; run=0
    for record in trace:
        action=record.get('action') if isinstance(record,dict) and record.get('schema_valid',False) else None
        if not isinstance(action,dict):
            previous=None; run=0; continue
        key=json.dumps(action,ensure_ascii=False,sort_keys=True,separators=(',',':'))
        if key == previous:
            run += 1
        else:
            previous=key; run=1
        excess += int(run > warmup_run)
    return excess/n


def initial_prompt(episode,system):
    return 'System:\n'+system+'\n\nUser:\nTask: '+episode.spec['task']+'\nTools: '+json.dumps(episode.spec['tools'],ensure_ascii=False)+'\nObservation: '+episode.result['observation']+'\nStep: 0 / '+str(episode.spec['max_steps'])+'\n\nAssistant:\n'


def source_hash(raw):return hashlib.sha256(raw.encode()).hexdigest()
