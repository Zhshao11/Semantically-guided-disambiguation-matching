"""Synthetic forward/backward evidence ONLY. No datasets or optimizer updates.

Run from repository root with --disable-semantics, explicitly identifying this
receipt as an ablation. Full provider/teacher freezing is checked in unit tests
with an explicitly synthetic teacher; never replace DINO with that fixture.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F

from sdgm.four_branch_affine import FourBranchAffine
from sdgm.four_branch_evaluation import branch_gradient_norms, evaluate_four_branches, four_branch_diagnostics
from sdgm.four_branch_geometry import control_grid
from sdgm.four_branch_loss import four_branch_loss


def digest(state):
    result = hashlib.sha256()
    for key, value in sorted(state.items()):
        result.update(key.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/four_branch_affine.json')
    parser.add_argument('--disable-semantics', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not args.disable_semantics:
        parser.error('This synthetic receipt requires explicit --disable-semantics; not full semantic validation')
    config = json.loads(Path(args.config).read_text())
    if config['training_authorized']:
        raise RuntimeError('Review script only accepts a training-disabled configuration')
    config = copy.deepcopy(config)
    config['semantics']['enabled'] = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261203)
    torch.set_num_threads(1)
    optimizer_attempts = []
    original_init = torch.optim.Optimizer.__init__
    def forbidden_optimizer(*a, **kw):
        optimizer_attempts.append(True)
        raise RuntimeError('Optimizer construction forbidden in synthetic review')
    torch.optim.Optimizer.__init__ = forbidden_optimizer
    try:
        axis = torch.linspace(40, 190, 4)
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        source = torch.stack([x, y], -1).reshape(1,16,2).expand(2,-1,-1).clone()
        candidates = source[:,:,None].expand(-1,-1,4,-1).clone()
        candidates += candidates.new_tensor([[25.,0.],[0.,25.],[-20.,-10.],[8.,-7.]])
        feature = F.normalize(torch.randn(2,16,128),dim=-1)
        target_feature = -feature[:,:,None].expand(-1,-1,4,-1).clone()
        correct = (torch.arange(16)*3+1)%4
        retrieval = torch.full((2,16,4),-8.)
        for i in range(16):
            candidates[:,i,correct[i]] = source[:,i]+source.new_tensor([8.,-7.])
            target_feature[:,i,correct[i]] = feature[:,i]
            retrieval[:,i,correct[i]] = 8.
        inputs = dict(source_xy=source, candidate_xy=candidates, candidate_logits=retrieval,
                      source_features=feature, candidate_features=target_feature,
                      source_valid=torch.ones(2,16,dtype=torch.bool),candidate_valid=torch.ones(2,16,4,dtype=torch.bool),
                      source_image_hw=(256,256),target_image_hw=(256,256))
        gt = torch.tensor([[1.,0.,8.],[0.,1.,-7.]])[None].expand(2,-1,-1)
        model = FourBranchAffine(config)
        before = {k:v.clone() for k,v in model.state_dict().items()}
        result = model(**inputs)
        controls = control_grid((256,256),source,config['module']['control_grid'])
        control_valid = torch.ones(controls.shape[:2],dtype=torch.bool)
        loss, detail = four_branch_loss(result,inputs,gt,inputs['source_valid'],controls,control_valid,config['loss'])
        gradient_log = branch_gradient_norms(loss,result,model)
        loss.backward()
        after = model.state_dict()
        assert all(torch.equal(before[k],after[k]) for k in before)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        report = evaluate_four_branches(result,inputs,gt,controls,control_valid,inputs['source_valid'],config['evaluation'])
        logs = four_branch_diagnostics(result,detail,gradient_log)
        receipt = dict(mode='SYNTHETIC SEMANTICS-DISABLED ABLATION; random untrained new module',
            git_revision_at_execution=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            implementation_source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                [*sorted(Path('sdgm').glob('four_branch_*.py')),Path(args.config),Path(__file__),Path('tests/test_four_branch_affine.py')]},
            torch_version=torch.__version__, seed=20261203,
            optimizer_construction_attempts=len(optimizer_attempts), optimizer_updates=0,
            real_training=False, validation_access=False,
            state_sha256_before=digest(before),state_sha256_after=digest(after), state_unchanged=True,
            total_loss=float(loss.detach()), losses={k:float(detail[k].detach()) for k in
                ['distillation','auxiliary','initial_selection','final_selection','geometry']},
            output_shapes={k:list(result[k].shape) for k in ['edge_features','explicit_evidence','semantic_available',
                'initial_logits','final_logits','final_prob','selected_candidate','selected_valid','selected_weight',
                'affine_soft','affine_hard','soft_valid','hard_valid']},
            diagnostics=logs, warning='Synthetic table verifies format only; not measured real-data performance')
        for name,value in [('synthetic_receipt.json',receipt),('four_branch_evaluation.json',report),('effective_config.json',config)]:
            (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        columns = ['分支','同批分母','有效率','匹配成功率','配准成功率','有效时配准成功率','RMSE均值(px)','接受源点均值','覆盖均值','软硬差均值(px)']
        lines = ['# 合成数据四分支表（格式演示，语义关闭、未训练）','',
                 '此表不代表真实配准性能。无效输出计失败，保留全部四槽。','',
                 '| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
        for row in report['branches']:
            values = [row['branch'],row['pairs'],row['validity_rate'],row['matching_success_rate'],
                row['registration_success_rate'],row['success_given_valid'],row['affine_rmse_px']['mean'],
                row['accepted_sources']['mean'],row['source_coverage']['mean'],row['soft_hard_rmse_px']['mean']]
            lines.append('| '+' | '.join('—' if v is None else str(v) for v in values)+' |')
        lines.extend(['', '完整分布及逐对有效掩码见 four_branch_evaluation.json；集合任一成功率仅作上界。'])
        (output/'synthetic_evaluation_table.md').write_text('\n'.join(lines)+'\n')
        print(json.dumps(dict(output=str(output),state_unchanged=True,optimizer_updates=0,total_loss=receipt['total_loss'],
                              mode=receipt['mode']),ensure_ascii=False))
    finally:
        torch.optim.Optimizer.__init__ = original_init


if __name__ == '__main__':
    main()
