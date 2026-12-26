"""Small Gym IO admission probe, independent of Agent trajectories.

One schema-derived action per tool, each after a fresh reset. This checks the
existing runtime's return contract, not task correctness or all state branches.
"""
from training.coevolve_v05.pool_health import _value
from training.gym_style.runtime import GymStyleEnv


ERRORS = (ValueError, TypeError, KeyError, IndexError, RecursionError,
          ZeroDivisionError, OverflowError)


def probe(episode, seed):
    report = dict(applicable=episode.spec['spec_version'] == 'gym-style-v1',
                  passed=True, probes=[], scope='one schema-derived initial-state step per tool; no Agent calls')
    if not report['applicable']:
        return report
    for tool in episode.spec['tools']:
        action = dict(name=tool['name'], arguments={
            key: _value(prop) for key, prop in tool['parameters']['properties'].items()})
        record = dict(action=action, passed=False)
        try:
            fresh = GymStyleEnv(episode.code)
            fresh.reset(seed=seed)
            # GymStyleEnv.step enforces tuple arity, observation/info, numeric
            # reward, boolean flags and reward/success/termination agreement.
            fresh.step(action)
            record['passed'] = True
        except ERRORS as error:
            record['error'] = type(error).__name__ + ': ' + str(error)
            report['passed'] = False
        report['probes'].append(record)
    return report
