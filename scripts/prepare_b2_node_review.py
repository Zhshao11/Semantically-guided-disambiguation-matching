"""Write execution-disabled B2 node review configs from existing frozen metadata."""
import copy
import json
from pathlib import Path

from sdgm.module_protocol import ProtocolBundle,canonical,digest
from sdgm.b2_node_interventions import validate_config


def main():
    root=Path('artifacts/b2_node_interventions_review_20261206');root.mkdir(exist_ok=True)
    bundle=ProtocolBundle('artifacts/candidate_module_v3_20261204/frozen')
    selection=json.loads(Path('artifacts/module_test_e4_eight_metrics_20261205/checkpoint_index.json').read_text())
    b2=next(x for x in selection if x['method']=='B2')
    config_path=Path('artifacts/no_teacher_four_group_20261205/B2.json')
    base=dict(schema='b2_node_review_config.v1',base_commit='d495c20a8484d6d7e96e375c15d4f36973dea227',
        checkpoint_source=b2,inherited_config=dict(path=str(config_path),sha256=digest(config_path)),
        original_model_weights_unchanged=True,original_loss_labels_thresholds_unchanged=True,
        data=dict(counts=bundle.counts,full_frozen_package='artifacts/candidate_module_v3_20261204/frozen',
            package_index_sha256=digest(bundle.root/'files.sha256.json'),membership_sha256=digest(bundle.root/'subsets/membership.json'),
            evaluation_instances_sha256=digest(bundle.root/'subsets/evaluation_instances.json'),
            groups_sha256=digest(bundle.root/'subsets/groups.json'),test_already_consumed=True),
        evaluation=dict(metric_core='artifacts/k4h1_independent_metrics_20261205/provided_toolkit/registration_metrics.py',
            metric_core_sha256=digest('artifacts/k4h1_independent_metrics_20261205/provided_toolkit/registration_metrics.py'),
            SR='RMSE strict<5px',matching_correctness='strict<3px',candidate_diagnostic='existing<=2px offline only',
            public_backend='same frozen full-affine RANSAC',queries='same original budget; no approved extra pass'),
        permissions=dict(optimizer=False,training=False,real_forward=False,module_train=False,engineering_zero=False,
            module_val=False,module_test=False,timing=False,weight_transfer=False,automatic_next_stage=False),
        feedback_enabled=False,support_enabled=False,refine_enabled=False,feedback_scale=1.,
        new_learned_parameters=0,training_policy='none; if new training later needed, public start and equal added-budget B2 reference require separate approval')
    status={
        'b2_reference':dict(implementation='original_B2_generator_and_export_reused',synthetic_ready=True,real_validation=False,blocking_choices=[]),
        'b2_feedback_scale':dict(implementation='actual_additive_candidate_and_null_update_scaled_together',synthetic_ready=True,real_validation=False,
            synthetic_strengths_tested=[0,1],configured_strength=1.,nontrivial_future_strength_selected=False,
            scope='full learned feedback residual including node/state/geometry, not geometry-only feature ablation',blocking_choices=[]),
        'b2_support_accept':dict(implementation='support_observation_and_acceptance_node_interfaces_only',synthetic_ready=True,real_validation=False,
            learned_support_formula='reuse existing joint_support',observed_weight_source='explicit B2 existing last relation, not auto B1 weights',
            support_to_acceptance_mapping=None,newly_accepted_source_endpoint_and_weight_policy=None,
            blocking_choices=['B2 learned compatibility vs separately approved B1 learned weights',
                'support-to-acceptance logit mapping/scale not specified',
                'late rejection node, hard-fit mask and native-localizer coverage for newly accepted source must be defined; no automatic rerun/refit']),
        'b2_postselect_refine':dict(implementation='selected_coordinate_operator_and_fallback_interface_only',synthetic_ready=True,real_validation=False,
            weight_source='B2 own current locator is available; no B3 weight transfer',coordinate_origin=None,
            downstream_quality_policy='node interface retains original quality; full placement not approved',
            blocking_choices=['original B2 already localizes selected sources from A*x, so raw-candidate replacement changes query center and quality',
                'an additional selected endpoint pass exceeds existing selected-query budget',
                'choose placement/anchor and quality/budget contract before real assembly'])}
    for path in status:
        c=copy.deepcopy(base);c['path']=path;c.update(status=status[path])
        if path=='b2_feedback_scale':c['feedback_enabled']=True
        if path=='b2_support_accept':c['support_enabled']=True
        if path=='b2_postselect_refine':c['refine_enabled']=True
        validate_config(c)
        (root/f'{path}.json').write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n')
    (root/'protocol_binding.json').write_text(json.dumps(dict(base_checkpoint=b2,base_code_commit=base['base_commit'],
        existing_test_consumed=True,roles=bundle.counts,frozen_hashes=bundle.hashes,
        initial_exposure_reaudit=False,all_real_execution_permissions_closed=True,paths=status,
        shared_code_delta='default-identity feedback scale and opt-in diagnostic capture only; no state keys'),ensure_ascii=False,indent=2)+'\n')
    print('Four configs written; all real permissions false; support/refine assembled entries blocked')


if __name__=='__main__':main()
