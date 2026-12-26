"""Recent original mixed outcomes gate only one extra visit per program/version.

All original scores/rows, ordinary admission and balanced fallback remain.
No natural-language verifier or per-task test is introduced.
"""
import copy

from training.self_play.blind_priority_pool_v1 import BlindPriorityPoolState
from training.self_play.order_priority_pool_v3 import payload_key, encoded, digest_text
from training.self_play.persistent_pool import PoolState
from training.self_play.pool_actor_scale import ActorScalePoolCollector


def recent_group_evidence(entry, group, version, seed):
    if len(group.rows) < 2 or len({row.row_id for row in group.rows}) != len(group.rows):
        raise RuntimeError("Recent gate requires a complete original group")
    if any(row.policy_version != version or row.outcome["environment_seed"] != seed
           or row.environment_sha256 != entry["sha256"] for row in group.rows):
        raise RuntimeError("Recent gate source version, seed or program differs")
    wins = sum(row.outcome["success"] is True for row in group.rows)
    clean = all(row.outcome["runtime_error"] is None for row in group.rows)
    return dict(policy_version=version, group_id=group.group_id,
        program_seed_key=payload_key(entry,seed), code_sha256=entry["code_sha256"],
        environment_sha256=entry["sha256"], actual_world_seed=seed,
        episode_ids=[row.row_id for row in group.rows],
        source_token_sha256={row.row_id:row.token_sha256() for row in group.rows},
        source_trace_sha256={row.row_id:digest_text(encoded(row.outcome["trace"])) for row in group.rows},
        original_group_size=len(group.rows), original_successes=wins,
        all_original_rows_runtime_clean=clean, recent_mixed_group=clean and 0<wins<len(group.rows),
        format_failures_not_filtered=True, all_original_rows_retained=True,
        model_calls=0, optimizer_rows=0, natural_language_semantics_verified=False)


class RecentMixedBlindPoolState(BlindPriorityPoolState):
    def __init__(self, provenance, record, agent_system, world_seed):
        super().__init__(provenance,record,agent_system,world_seed)
        self.latest_groups = {}

    def consider(self,item,entry,group,version):
        super().consider(item,entry,group,version)
        evidence = recent_group_evidence(entry,group,version,self.world_seed)
        self.latest_groups[evidence["program_seed_key"]] = copy.deepcopy(evidence)
        item["recent_mixed_group_evidence"] = copy.deepcopy(evidence)
        self.record("action_recent_group_evidence",evidence)

    def recent_ready(self,item):
        key = payload_key(item["entry"],self.world_seed)
        observed = self.latest_groups.get(key)
        return bool(key in self.witnesses and self.blind_results.get(key,{}).get("passed") is True
            and observed and observed["recent_mixed_group"]
            and 0 <= self.current_version-observed["policy_version"] <= 1)

    def choose(self):
        if self.current_version is None:
            raise RuntimeError("Recent gate version has not begun")
        available = self.active()
        if not available:
            return None
        priority = [item for item in available if item["code_sha256"] not in self.priority_used and self.recent_ready(item)]
        if priority:
            item = min(priority,key=lambda v:(v["group_visits"],self.family_visits[v["tool_signature"]],v["code_sha256"]))
            tier = "one_priority_visit_per_witnessed_program_per_version"
            self.priority_used.add(item["code_sha256"])
        else:
            item,tier = PoolState.choose(self),"original_balanced_fallback"
        self.selection_counts[tier] += 1
        self.record("action_pool_selected",dict(policy_version=self.current_version,
            selected_code_sha256=item["code_sha256"],tier=tier,
            priority_candidate_codes=sorted(v["code_sha256"] for v in priority),
            selected_group_visit_before=item["group_visits"],actual_world_seed=self.world_seed,
            no_rewards_or_admission_modified=True))
        return item

    def action_summary(self):
        result = super().action_summary()
        result.update(registered_scheme="recent_mixed_blind_priority_v1",
            active_recent_runtime_clean_mixed_programs=sum(self.recent_ready(item) for item in self.active()),
            latest_original_group_pairs=len(self.latest_groups),max_original_group_age_policy_versions=1,
            recent_gate_requires_all_original_runtime_clean=True,recent_gate_requires_0_lt_successes_lt_group=True,
            recent_gate_does_not_require_clean_format_or_multi_action_failure=True,
            original_rows_and_rewards_retained=True)
        return result


class RecentMixedActorScalePoolCollector(ActorScalePoolCollector):
    def __init__(self,cfg,updater,factory,budget,record,provenance):
        super().__init__(cfg,updater,factory,budget,record,provenance)
        if self.pool.items:
            raise RuntimeError("Recent gate must start at Base with an empty pool")
        self.pool = RecentMixedBlindPoolState(provenance,record,factory(cfg,record).agent_system,cfg.world_seed)

    def collect(self,version,history):
        self.pool.begin_version(version)
        batch = super().collect(version,history)
        summary = self.pool.action_summary()
        batch.summary["pool"]["action_priority"] = summary
        self.record("action_priority_round_summary",summary)
        return batch
