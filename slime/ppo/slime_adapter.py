"""Group filter used by GRPO."""

def _samples(items):
    for item in items:
        if isinstance(item, (list, tuple)):
            yield from _samples(item)
        else:
            yield item


def check_no_aborted(args, samples, **kwargs):
    """Keep the reference Miles filter policy without requiring Miles imports."""
    from slime.rollout.filter_hub.base_types import DynamicFilterOutput
    from slime.utils.types import Sample

    keep = all(sample.status != Sample.Status.ABORTED for sample in _samples(samples))
    return DynamicFilterOutput(keep=keep, reason=None if keep else "group_has_aborted")
