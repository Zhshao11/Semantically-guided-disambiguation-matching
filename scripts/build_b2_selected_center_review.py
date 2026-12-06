"""Configuration-only review package. Verify frozen metadata, no images or model."""
import hashlib
import json
from pathlib import Path

from sdgm.b2_node_interventions import validate_config

BASE='53b8d562dd3dc12cefd8c59766ba169b76afed3a'
DEST=Path('artifacts/b2_selected_center_review_20261206')
OLD=Path('artifacts/b2_node_interventions_review_20261206')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')


def main():
    DEST.mkdir(exist_ok=True,parents=True);binding=read(OLD/'protocol_binding.json')
    root=Path('artifacts/candidate_module_v3_20261204/frozen')
    for path,expected in binding['frozen_hashes'].items():assert sha(root/path)==expected,path
    template=read(OLD/'b2_reference.json')
    assert sha(template['evaluation']['metric_core'])==template['evaluation']['metric_core_sha256']
    assert sha(template['inherited_config']['path'])==template['inherited_config']['sha256']
    paths=['b2_reference','b2_feedback_scale','b2_support_accept','b2_selected_center_localize']
    statuses={}
    for path in paths:
        c=read(OLD/(path+'.json')) if path!='b2_selected_center_localize' else read(OLD/'b2_reference.json')
        c.update(schema='b2_node_review_config.v2',review_base_commit=BASE,path=path,selected_center_enabled=path=='b2_selected_center_localize')
        c['refine_enabled']=False
        if path=='b2_selected_center_localize':
            c['localization_center']=dict(policy='selected_original_candidate',reference_center='internal_hard_affine_Ax',query_eligibility='original_selected_valid_and_source_valid_and_finite_source_and_finite_Ax',
                query_budget='same single two-stage localization pass and original chunking',weight_source='same B2 own locator and own projected features',quality_valid_source='this pass only',fallback='none; original invalid/native rules',upstream_changed=False)
            c['status']=dict(implementation='original_B2_with_equal_budget_center_replacement',synthetic_ready=True,real_validation=False,blocking_choices=[])
        if path=='b2_support_accept':
            c['status'].update(implementation='blocked; original observation and synthetic late gate interfaces only',
                parameter_training_evidence='support_parameter_training_evidence.json',support_to_acceptance_mapping=None,
                blocking_choices=['Review support mapping design and its separate train-only fitting protocol','Approve and implement pre-hard-fit probability/weight/soft-hard fit reassembly before any execution'])
        if path=='b2_feedback_scale':c['status']['scope']='entire learned feedback residual, candidate and null together; not geometry-only ablation'
        validate_config(c);assert not any(c['permissions'].values());write(DEST/(path+'.json'),c);statuses[path]=c['status']
    binding.update(review_base_commit=BASE,paths=statuses,shared_code_delta='opt-in B2 localization center and opt-in trace; affine default exact; no new parameters',
        metadata_hashes_verified=True,real_image_validation=False,legacy_postselect_refine='retired and runtime-blocked; no extra pass configuration',initial_exposure_reaudit=False)
    write(DEST/'protocol_binding.json',binding)
    print(json.dumps(dict(passed=True,frozen_files_verified=len(binding['frozen_hashes']),configs=paths,all_real_permissions=False),ensure_ascii=False))


if __name__=='__main__':main()
