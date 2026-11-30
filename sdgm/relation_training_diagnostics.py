"""Explicit update accounting and GT-only diagnostics; never used in inference."""
from dataclasses import asdict, dataclass

import torch


@dataclass
class UpdateProgress:
    iterations: int = 0
    optimizer_updates: int = 0
    skipped_updates: int = 0

    def advance(self, skipped):
        self.iterations += 1
        if skipped:
            self.skipped_updates += 1
        else:
            self.optimizer_updates += 1
        self.validate()

    def validate(self):
        if min(self.iterations, self.optimizer_updates, self.skipped_updates) < 0 or self.optimizer_updates+self.skipped_updates != self.iterations:
            raise ValueError('iterations must equal optimizer_updates + skipped_updates')

    def state_dict(self):
        self.validate()
        return asdict(self)

    @classmethod
    def from_checkpoint(cls, saved):
        # Never infer actual updates from the historical ambiguous step field.
        result = cls(**{k: int(saved[k]) for k in ['iterations','optimizer_updates','skipped_updates']})
        result.validate()
        return result


def validate_budget(budget):
    if budget['unit'] not in ['iterations','optimizer_updates']:
        raise ValueError('Budget unit must be iterations or optimizer_updates')
    if budget['target'] < 1 or budget['max_iterations'] < budget['target']:
        raise ValueError('Invalid fixed budget or iteration safety limit')


def budget_reached(progress, budget):
    validate_budget(budget)
    return getattr(progress, budget['unit']) >= budget['target']


def next_context(phase, epoch, progress):
    return dict(phase=phase, epoch=epoch, iteration=progress.iterations+1,
                optimizer_updates_before=progress.optimizer_updates,
                skipped_updates_before=progress.skipped_updates)


def _ratio(numerator, denominator):
    return numerator/denominator if denominator else None


@torch.no_grad()
def training_diagnostics(output, detail, quality_probability_threshold):
    hv = output['hypothesis_valid']
    batch = len(hv)
    has_hypothesis = hv.any(-1)
    quality_pass = hv & (torch.sigmoid(output['hypothesis_quality_logits']) >= quality_probability_threshold)
    no_hypothesis = ~has_hypothesis
    all_quality_failed = has_hypothesis & ~quality_pass.any(-1)
    control_supervised = detail['control_supervised_samples']
    good = detail['geometric_supervision'] & detail['hypothesis_quality_target'].bool()
    good_sample = good.any(-1)
    sv = output['diagnostics']['source_valid']
    cv = output['diagnostics']['candidate_valid']
    has_selected = output['selected_hypothesis'] >= 0
    if batch:
        chosen = output['conditional_logits'][torch.arange(batch,device=hv.device), :, output['selected_hypothesis'].clamp_min(0)]
        null = chosen.argmax(-1) == 4
    else:
        null = torch.zeros_like(sv)
    null_eligible = sv & has_selected[:,None]
    point_null = null & null_eligible
    query_keep = detail['query_supervised']
    has_positive = (detail['positive'].any(-1) & query_keep).any(-1)
    control_samples = int(control_supervised.sum())
    count_no_hypothesis = int(no_hypothesis.sum())
    count_quality_failed = int(all_quality_failed.sum())
    count_null = int(point_null.sum())
    eligible_queries = int(null_eligible.sum())
    return dict(
        loss_components={k:float(detail[k]) for k in ['initial','conditional','rank','quality']},
        batch_samples=batch,supervised_queries=detail['supervised_queries'],
        initial_supervised_samples=detail['initial_samples'],
        conditional_supervised_samples=detail['conditional_samples'],
        conditional_supervised_hypotheses=detail['conditional_hypotheses'],
        rank_supervised_samples=detail['rank_samples'],quality_supervised_samples=detail['quality_samples'],
        valid_hypotheses_per_sample=hv.sum(-1).tolist(),valid_hypotheses_total=int(hv.sum()),
        valid_hypotheses_mean=float(hv.sum(-1).float().mean()) if batch else None,
        no_hypothesis_samples=count_no_hypothesis,no_hypothesis_fraction=_ratio(count_no_hypothesis,batch),
        gt_control_supervised_samples=control_samples,
        pool_has_le3px_samples=int(good_sample.sum()),
        pool_has_le3px_fraction_all_samples=_ratio(int(good_sample.sum()),batch),
        pool_has_le3px_fraction_gt_supervised=_ratio(int(good_sample.sum()),control_samples),
        quality_target_positive_hypotheses=int(good.sum()),
        quality_target_negative_hypotheses=int((detail['geometric_supervision'] & ~good).sum()),
        good_pool_but_all_good_quality_failed_samples=int((good_sample & ~(good & quality_pass).any(-1)).sum()),
        positive8_but_no_le3px_pool_samples=int((has_positive & control_supervised & ~good_sample).sum()),
        rejection=dict(
            no_valid_hypothesis_samples=count_no_hypothesis,
            all_quality_failed_samples=count_quality_failed,
            all_quality_failed_fraction_all_samples=_ratio(count_quality_failed,batch),
            all_quality_failed_fraction_with_hypothesis=_ratio(count_quality_failed,int(has_hypothesis.sum())),
            point_null_queries_with_selected_hypothesis=count_null,
            point_null_eligible_queries=eligible_queries,
            point_null_fraction_with_selected_hypothesis=_ratio(count_null,eligible_queries),
            source_invalid_queries=int((~sv).sum()),
            source_valid_without_candidate_queries=int((sv & ~cv.any(-1)).sum()),
            selected_queries=int(output['selected_valid'].sum()),
            reason_per_sample=list(output['rejection_reason'])),
        threshold_contract=dict(candidate_positive_px=detail['positive_radius_px'],pool_quality_rmse_px=detail['quality_rmse_px'],
                                quality_probability_threshold=quality_probability_threshold,
                                interpretation='3px is pre-localization hypothesis quality,not final backend success; potential8px/3px mismatch observed only,thresholds unchanged'))


def gradient_diagnostics(module, detail):
    expected = dict(
        initial=detail['supervised_queries'] > 0,
        conditional=detail['conditional_hypotheses'] > 0,
        rank=detail['rank_samples'] > 0,
        quality=detail['quality_samples'] > 0)
    groups = ['source_projection','target_projection','node_encoder','graph','initial_candidate','initial_null',
              'condition_encoder','condition_candidate','condition_null','hypothesis_encoder','hypothesis_rank','hypothesis_quality']
    result = {}
    for name in groups:
        parameters = list(getattr(module,name).parameters())
        gradients = [p.grad for p in parameters if p.grad is not None]
        if any(not torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError('Nonfinite module2 gradient: '+name)
        norm = float(torch.sqrt(sum(g.detach().double().square().sum() for g in gradients))) if gradients else 0.
        kind = ('conditional' if name.startswith('condition') else 'rank' if name=='hypothesis_rank' else
                'quality' if name=='hypothesis_quality' else 'rank_or_quality' if name=='hypothesis_encoder' else 'initial')
        supervised = (expected['rank'] or expected['quality']) if kind=='rank_or_quality' else expected[kind]
        result[name] = dict(norm=norm,finite=True,parameters_with_gradient=len(gradients),parameters_total=len(parameters),
                            corresponding_supervision_available=supervised)
    return result


def optimization_step(module, optimizer, output, detail, loss, progress, gradient_clip,
                      quality_probability_threshold):
    """Caller zeroes gradients and calls forward/loss; this owns step accounting."""
    skipped = bool(detail['skip_update'])
    if not skipped:
        loss.backward()
    gradients = gradient_diagnostics(module, detail)
    norm = None
    if not skipped:
        norm = float(torch.nn.utils.clip_grad_norm_(module.parameters(),gradient_clip,error_if_nonfinite=True))
        optimizer.step()
    # Advance only after the real optimizer step (or an explicit skip).
    progress.advance(skipped)
    return dict(step=progress.iterations,**progress.state_dict(),loss=float(loss.detach()),skip_update=skipped,
                gradient_norm_before_clip=norm,gradients=gradients,
                **training_diagnostics(output,detail,quality_probability_threshold))
